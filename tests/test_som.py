"""Checks for the SOM experiments (steps 17-21): no look-ahead, correct map, correct clock.

    pytest tests/test_som*.py        (a few minutes; needs data/VX_statistics for most tests)

The look-ahead test runs each experiment's main() twice with 2 seeds: once as is, once with every number after
a cutoff date replaced by noise (inputs, closing activity, execution prices and the 5-minute history).
Every score up to the cutoff must be identical. Nothing is written to results/.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
import hhr  # noqa: E402
import benchmarks as bm  # noqa: E402
import evaluation as ev  # noqa: E402
import experiment_som as som  # noqa: E402
import experiment_som_more as more  # noqa: E402
import experiment_som_averaged as averaged  # noqa: E402

HISTORY = more.HISTORY
needs_raw = pytest.mark.skipif(not HISTORY.exists(), reason="raw 5-minute history not available")
CUT = "2023-07-14"
EXPERIMENTS = {"step17": som, "steps18_20": more, "step21": averaged}


def scramble(df, mask, seed):
    out = df.copy()
    cols = out.select_dtypes("number").columns
    out[cols] = out[cols].astype(float)
    out.loc[mask, cols] = out.loc[mask, cols] * np.random.default_rng(seed).uniform(0.5, 2, (mask.sum(), len(cols)))
    return out


def history():
    """The raw file with a New York date and minute-of-day per row."""
    h = pd.read_csv(HISTORY).dropna(subset=["Date"]).reset_index(drop=True)
    t = pd.to_datetime(h.Date, format="%m/%d/%Y %H:%M").dt.tz_localize("Europe/Berlin").dt.tz_convert("America/New_York")
    return h, t.dt.strftime("%Y-%m-%d"), t.dt.hour * 60 + t.dt.minute


def record(module, monkeypatch, data=None, history_file=None):
    """Run module.main() and return every walk_forward score it produced, in order."""
    scores, walk = [], hhr.walk_forward

    def spy(*a, **k):
        scores.append(walk(*a, **k))
        return scores[-1]

    with monkeypatch.context() as m:
        m.setattr(hhr, "walk_forward", spy)
        for mod in (som, more, averaged):
            m.setattr(mod, "SEEDS", range(2))
        m.setattr(pd.DataFrame, "to_csv", lambda *a, **k: None)
        m.setattr(ev, "block_bootstrap", lambda *a, **k: (0.0, 0.0, 0.0, 0.0))
        if data is not None:
            m.setattr(bm, "load", lambda: data)
        if history_file is not None:
            m.setattr(more, "HISTORY", history_file)
        module.main()
    return scores


@needs_raw
@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_later_data_does_not_change_earlier_scores(name, monkeypatch, tmp_path):
    module = EXPERIMENTS[name]
    base = record(module, monkeypatch)
    d = bm.load()
    d.x = scramble(d.x, d.x.index > CUT, 1)
    d.flow = scramble(d.flow, d.flow.index > CUT, 2)
    d.e = scramble(d.e, d.e.index > CUT, 3)
    d.gate = (d.x.SPX_pm.diff().reindex(d.dates) < 0) & hhr.volatility_gate(d.x, d.dates) & d.ok
    h, day, _ = history()
    noisy = tmp_path / "history.csv"
    scramble(h, day > CUT, 4).to_csv(noisy, index=False)
    changed = record(module, monkeypatch, d, noisy)
    assert len(base) == len(changed) > 0
    for i, (a, b) in enumerate(zip(base, changed)):
        pd.testing.assert_series_equal(a[a.index <= CUT], b[b.index <= CUT], obj=f"{name} score #{i}")
    # control: the scrambling really reaches the models
    assert any(not a[a.index > CUT].equals(b[b.index > CUT]) for a, b in zip(base, changed))


@needs_raw
def test_history_clock_and_bar_stamp():
    """Read as Central European time, the file reproduces model_inputs.csv exactly, DST mismatch weeks included."""
    x = pd.read_csv(ROOT / "data/model_inputs.csv", index_col="date")
    h, day, minute = history()
    h = h.assign(day=day, m=minute).drop_duplicates(["day", "m"]).set_index(["day", "m"])
    half = h.SPX.dropna().reset_index().groupby("day").m.max() < 900
    for col, at in (("SPX_pm", 950), ("VIX_pm", 950), ("VIX9D_pm", 950), ("VIX", 595)):
        stamp = [(day_, 770 if at == 950 and half.get(day_, False) else at) for day_ in x.index]
        got = pd.Series(h[col.replace("_pm", "")].reindex(stamp).values, x.index)
        both = got.notna() & x[col].notna()
        assert both.sum() > 1400
        np.testing.assert_allclose(got[both], x[col][both])
    for week in ("2024-03-11", "2024-10-28", "2025-03-14"):        # US and Europe on different clocks
        assert week in x.index and (week, 950) in h.index


@needs_raw
def test_day_shape_ignores_bars_after_its_window(monkeypatch, tmp_path):
    """A full day's shape ends at the bar stamped 15:50 (price at 15:55), a half day's at 12:50."""
    h, day, minute = history()
    base = more.day_shapes()

    def rebuilt(mask):
        changed = h.copy()
        changed.loc[mask, ["SPX", "VIX"]] *= 1.05
        changed.to_csv(tmp_path / "h.csv", index=False)
        monkeypatch.setattr(more, "HISTORY", tmp_path / "h.csv")
        return more.day_shapes()

    for date, end in (("2024-03-11", 950), ("2024-07-03", 770)):
        later = rebuilt((day == date) & (minute > end))
        pd.testing.assert_series_equal(base.loc[date], later.loc[date])
        last = rebuilt((day == date) & (minute == end))
        assert not np.allclose(base.loc[date], last.loc[date])


def slow_som(X, seed):
    """Plain loop version of batch SOM training, written independently of train_som."""
    n = som.SIDE ** 2
    W = X[np.random.default_rng(seed).choice(len(X), n, replace=len(X) < n)].copy()
    for p in range(som.PASSES):
        width = 2.0 * (0.5 / 2.0) ** (p / (som.PASSES - 1))
        best = [int(np.argmin([((row - w) ** 2).sum() for w in W])) for row in X]
        new = np.zeros_like(W)
        for k in range(n):
            weight = np.array([np.exp(-((k // 4 - b // 4) ** 2 + (k % 4 - b % 4) ** 2) / (2 * width ** 2)) for b in best])
            new[k] = (weight[:, None] * X).sum(0) / weight.sum()
        W = new
    return W


def test_som_matches_plain_implementation():
    X = np.random.default_rng(5).normal(size=(80, 6))
    np.testing.assert_allclose(som.train_som(X, 3), slow_som(X, 3), rtol=1e-10)


def test_node_value_is_shrunk_mean():
    node, y = np.array([0, 0, 3]), np.array([1.0, 3.0, 5.0])
    v = more.node_values(node, y)
    assert v[0] == pytest.approx(4 / 12) and v[3] == pytest.approx(5 / 11) and v[1] == 0
