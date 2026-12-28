"""The Ridge benchmark models R0..R3, one function each, all judged by the same code on the same dates.

    python working/benchmarks.py

Naming (plan v2): R = the Ridge benchmarks below; B1..B4 are reserved for the component models
(Ridge, CatBoost, XGBoost, HMM) that come later.

Every model is a function data -> boolean Series (True = trade this session). Built so far: R0, R1, R2, R3a, R3b.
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


def r0(d):
    """R0: rules 1 and 2 only (S&P down since yesterday 15:50, VIX9D at or above its 40th percentile). No model."""
    return d.gate


def r1(d):
    """R1: original HHR. One setting (126-day standardisation, 5-day COR3M change), the 4 newest finished nights left out
    of each monthly fit, the original 10:01 label, trade when R0 holds and the score is above zero."""
    return d.gate & (score_r1(d) > 0)


def r2(d):
    """R2: averaged HHR. The mean score of nine ridge settings (standardisation over 63, 126 or 252 days x COR3M change over
    3, 5 or 10 days), no nights left out of the fit, the original 10:01 label, trade when R0 holds and the score is above zero."""
    return d.gate & (score_r2(d) > 0)


def exec_label(d):
    """The exact trade: half out at 00:00, half at 08:26, after costs, from the real entry, scaled."""
    return hhr.scaled(d.net)


def score_r1(d):
    return hhr.walk_forward(d.x, d.flow, d.dates, hhr.ORIGINAL, 4)


def score_r2(d):
    return hhr.walk_forward(d.x, d.flow, d.dates, hhr.AVERAGED, 0)


def score_r3a(d):
    return hhr.walk_forward(d.x, d.flow, d.dates, hhr.ORIGINAL, 4, y=exec_label(d))


def score_r3b(d):
    return hhr.walk_forward(d.x, d.flow, d.dates, hhr.AVERAGED, 0, y=exec_label(d))


def r3a(d):
    """R3a: R1 (one setting, 4 newest nights left out) trained on the execution label instead of 15:56 -> 10:01.
    The first score is in April 2022: the label needs 21 past values and the fit 20 finished nights."""
    return d.gate & (score_r3a(d) > 0)


def r3b(d):
    """R3b: R2 (nine settings averaged, no nights left out) trained on the execution label."""
    return d.gate & (score_r3b(d) > 0)


def evaluate(d, trades):
    rows = []
    for label, a, b in WINDOWS:
        sel = (d.dates >= a) & (d.dates <= b) & d.ok
        for name, t in trades.items():
            rows.append(dict(window=label, model=name, **hhr.summary(name, d.net, t, sel)))
    return pd.DataFrame(rows).drop(columns="strategy")


if __name__ == "__main__":
    d = load()
    res = evaluate(d, {"R0": r0(d), "R1": r1(d), "R2": r2(d), "R3a": r3a(d), "R3b": r3b(d)})
    for w, g in res.groupby("window", sort=False):
        print(f"\n{w}\n" + g.drop(columns="window").round(3).to_string(index=False))
