"""Patterns, step 5 (gate 2): do motifs that passed gate 1 say anything about the overnight return that R1 does not?   python tested/patterns_5_returns.py

First script that joins patterns with returns. Pass marks: notes/step-16-patterns.md. Writes results/patterns/motif_performance.csv and gate2.csv
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from patterns_4_gate1 import KEY, mp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import false_discovery_control  # noqa: E402

BLOCK, DRAWS, MIN_NIGHTS = 10, 4000, 20


def unexplained(o):
    """Net return minus the straight-line part of R1's score, the 30-minute return and log realised volatility."""
    A = np.column_stack([np.ones(len(o)), o.score_r1, o.ret30, np.log(o.rv30)])
    A[:, 1:] = (A[:, 1:] - A[:, 1:].mean(0)) / A[:, 1:].std(0)
    return o.net_bp - A @ np.linalg.lstsq(A, o.net_bp, rcond=None)[0]


def effect(f, r):
    """f = in the motif or not: difference of means. f = numbers: slope per standard deviation. r may hold one shuffled copy per row."""
    r = np.asarray(r, float)
    if f.dtype == bool:
        return r[..., f].mean(-1) - r[..., ~f].mean(-1)
    return r @ ((f - f.mean()) / f.std()) / len(f)


def block_orders(n, rng):
    """Orders of n nights: blocks of 10 in random order, random starting point."""
    blocks = np.array_split(np.arange(n), n // BLOCK)
    return np.array([np.roll(np.concatenate([blocks[i] for i in rng.permutation(len(blocks))]), rng.integers(n)) for _ in range(DRAWS)])


def interval(f, r, rng):
    """5% and 95% of the effect when blocks of nights are drawn again."""
    n = len(r)
    idx = (rng.integers(0, n - BLOCK + 1, (DRAWS, -(-n // BLOCK)))[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :n]
    return np.percentile([effect(f[i], r[i]) for i in idx if f.dtype != bool or 0 < f[i].sum() < n], [5, 95])


def test(name, f, r, year, orders, rng):
    f, r = np.asarray(f), np.asarray(r)
    e = effect(f, r)
    rank = np.argsort(np.where(f, r, np.nan) if f.dtype == bool else r)[:f.sum() if f.dtype == bool else None]
    keep = np.setdiff1d(np.arange(len(r)), np.r_[rank[:2], rank[-2:]])
    yearly = [effect(f[year == y], r[year == y]) for y in np.unique(year) if f.dtype != bool or 0 < f[year == y].sum() < (year == y).sum()]
    lo, hi = interval(f, r, rng)
    return dict(test=name, nights=int(f.sum()) if f.dtype == bool else len(f), effect_bp=e, ci5=lo, ci95=hi, p=(1 + (np.abs(effect(f, r[orders])) >= abs(e)).sum()) / (1 + DRAWS),
                years_same_sign=int((np.sign(yearly) == np.sign(e)).sum()), without_extremes=effect(f[keep], r[keep]))


def performance(g):
    v, r1 = g.net_bp, g.trade_r1
    return pd.Series(dict(nights=len(g), mean_bp=v.mean(), median=v.median(), win=(v > 0).mean(), p5=v.quantile(.05), p10=v.quantile(.10), total=v.sum(),
                          r1_score=g.score_r1.mean(), r1_trades=r1.sum(), r1_mean=v[r1].mean(), rejected=(~r1).sum(), rejected_mean=v[~r1].mean()))


if __name__ == "__main__":
    gate1 = pd.read_csv(mp.OUT / "gate1.csv")
    good = gate1[gate1.passes][KEY]
    if good.empty:
        sys.exit("No configuration passed gate 1: nothing to test.")
    flow = pd.read_csv(mp.OUT.parent.parent / "data/closing_activity.csv", index_col="date")
    a = pd.read_parquet(mp.OUT / "assignments.parquet").merge(good, on=KEY)
    o = pd.read_parquet(mp.OUT / "outcomes.parquet").join(flow[["ret30", "rv30"]])
    o = o[o.gate & o.index.isin(a.date)]
    r, year, rng = unexplained(o), o.index.str[:4].values, np.random.default_rng(0)
    orders = block_orders(len(o), rng)
    perf, tests = [], []
    for key, g in a.groupby(KEY):
        g = g.set_index("date").loc[o.index]
        label = f"{key[0]} {key[1]} {key[2]}"
        perf.append(o.groupby(g.motif)[o.columns.tolist()].apply(performance).assign(config=label).reset_index())
        for m, n in g.motif.value_counts().sort_index().items():
            if n >= MIN_NIGHTS:
                tests.append(test(f"{label} {m}", (g.motif == m).values, r, year, orders, rng))
        tests.append(test(f"{label} novelty", g.novelty.values, r, year, orders, rng))
    perf, t = pd.concat(perf).set_index(["config", "motif"]), pd.DataFrame(tests)
    t["p_fdr"] = false_discovery_control(t.p)
    t["passes"] = (t.p_fdr <= 0.10) & (t.years_same_sign >= 4) & (np.sign(t.without_extremes) == np.sign(t.effect_bp))
    perf.to_csv(mp.OUT / "motif_performance.csv")
    t.to_csv(mp.OUT / "gate2.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"{len(o)} gated sessions {o.index[0]} to {o.index[-1]}, {o.trade_r1.sum()} of them R1 trades. Net bp after costs\n")
    print(perf.astype(float).round(2).to_string())
    print("\nWhat is left after R1's score, 30-minute return and volatility (bp; motif minus other nights, or per standard deviation of novelty)")
    print(t.round(3).to_string(index=False))
    print(f"\nGATE 2: {t.passes.sum()} of {len(t)} tests pass", t.test[t.passes].tolist())
