"""The benchmark models B0..B3, one function each, all judged by the same code on the same dates.

    python benchmarks.py

Every model is a function data -> boolean Series (True = trade this session). Built so far: B0, B1, B2.
"""
import pandas as pd
import hhr
from targets import execution_targets

# (label, first session, last session). The common window starts when the execution label has enough training (see notes/step-4.md).
WINDOWS = [("README window", "2022-01-03", hhr.SPLIT), ("common window", "2022-04-01", hhr.SPLIT), ("after split", "2026-11-12", "9999")]


def load():
    d = type("Data", (), {})()
    d.x = pd.read_csv(hhr.ROOT / "data/model_inputs.csv", index_col="date")
    d.flow = pd.read_csv(hhr.ROOT / "data/closing_activity.csv", index_col="date")
    d.e = pd.read_csv(hhr.ROOT / "data/execution.csv", index_col="date")
    d.t = execution_targets(d.e, d.x)
    d.dates = d.e.index
    d.net = d.t.net_bp
    d.ok = d.t.excluded == ""
    d.gate = (d.x.SPX_pm.diff().reindex(d.dates) < 0) & hhr.volatility_gate(d.x, d.dates) & d.ok
    return d


def b0(d):
    """B0: rules 1 and 2 only (S&P down since yesterday 15:50, VIX9D at or above its 40th percentile). No model."""
    return d.gate


def b1(d):
    """B1: original HHR. One setting (126-day standardisation, 5-day COR3M change), the 4 newest finished nights left out
    of each monthly fit, the original 10:01 label, trade when B0 holds and the score is above zero."""
    return d.gate & (hhr.walk_forward(d.x, d.flow, d.dates, hhr.ORIGINAL, 4) > 0)


def b2(d):
    """B2: averaged HHR. The mean score of nine ridge settings (standardisation over 63, 126 or 252 days x COR3M change over
    3, 5 or 10 days), no nights left out of the fit, the original 10:01 label, trade when B0 holds and the score is above zero."""
    return d.gate & (hhr.walk_forward(d.x, d.flow, d.dates, hhr.AVERAGED, 0) > 0)


def evaluate(d, trades):
    rows = []
    for label, a, b in WINDOWS:
        sel = (d.dates >= a) & (d.dates <= b) & d.ok
        for name, t in trades.items():
            rows.append(dict(window=label, model=name, **hhr.summary(name, d.net, t, sel)))
    return pd.DataFrame(rows).drop(columns="strategy")


if __name__ == "__main__":
    d = load()
    res = evaluate(d, {"B0": b0(d), "B1": b1(d), "B2": b2(d)})
    for w, g in res.groupby("window", sort=False):
        print(f"\n{w}\n" + g.drop(columns="window").round(3).to_string(index=False))
