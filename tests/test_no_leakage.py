"""No-peeking test: a score on day t must not change when data after t changes.

    python tests/test_no_leakage.py        (or: pytest tests)

Real data from data/. For each cutoff date D, every number in model_inputs.csv and closing_activity.csv
after D is replaced by itself times a random factor between 0.5 and 2. Scores and the volatility gate
for sessions up to D must stay exactly the same. A control run changes data BEFORE D and must change
the scores, so the test cannot pass just because it checks nothing.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
import hhr  # noqa: E402

CUTOFFS = ["2022-03-31", "2023-07-14", "2025-02-20"]   # month end, mid-month, mid-month
SETTINGS = {"averaged": (hhr.AVERAGED, 0), "original": (hhr.ORIGINAL, 4)}


def load():
    x = pd.read_csv(ROOT / "data/model_inputs.csv", index_col="date")
    flow = pd.read_csv(ROOT / "data/closing_activity.csv", index_col="date")
    dates = pd.read_csv(ROOT / "data/execution.csv", index_col="date").index
    return x, flow, dates


def scramble(df, mask, seed):
    """Copy of df with every number in the rows chosen by mask multiplied by a random factor."""
    out = df.copy()
    cols = out.select_dtypes("number").columns
    out.loc[mask, cols] = out.loc[mask, cols] * np.random.default_rng(seed).uniform(0.5, 2, (mask.sum(), len(cols)))
    return out


def scores(x, flow, dates):
    res = {name: hhr.walk_forward(x, flow, dates, s, skip) for name, (s, skip) in SETTINGS.items()}
    res["gate"] = hhr.volatility_gate(x, dates).astype(float)
    return res


def test_future_data_does_not_change_past_scores():
    x, flow, all_dates = load()
    for cut in CUTOFFS:
        dates = all_dates[all_dates <= cut]
        base = scores(x, flow, dates)
        changed = scores(scramble(x, x.index > cut, 1), scramble(flow, flow.index > cut, 2), dates)
        for name in base:
            assert base[name].equals(changed[name]), f"{name} score on or before {cut} depends on later data"


def test_control_changing_past_data_does_change_scores():
    x, flow, all_dates = load()
    cut = CUTOFFS[1]
    dates = all_dates[all_dates <= cut]
    base = scores(x, flow, dates)
    changed = scores(scramble(x, x.index < "2023-06-01", 3), flow, dates)   # data before the last month
    assert not base["averaged"].equals(changed["averaged"]), "control failed: test cannot detect changes"


def test_todays_outcome_columns_do_not_enter_todays_score():
    """pm1 and exit1 are the trade price and the next-day price: unknown when the score is made."""
    x, flow, all_dates = load()
    month = "2024-06"
    dates = all_dates[(all_dates >= month + "-01") & (all_dates <= month + "-30")]
    base = scores(x, flow, all_dates[all_dates <= month + "-30"])["averaged"].reindex(dates)
    y = x.copy()
    y.loc[y.index >= month + "-01", ["pm1", "exit1"]] *= 1.3
    changed = scores(y, flow, all_dates[all_dates <= month + "-30"])["averaged"].reindex(dates)
    assert base.equals(changed), "a score uses pm1 or exit1 of its own month"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
