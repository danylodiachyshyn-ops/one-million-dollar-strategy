"""Benchmark models give the frozen numbers.

    python tests/test_benchmarks.py        (or: pytest tests)
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
import benchmarks as bm  # noqa: E402

d = bm.load()
frozen = pd.read_csv(ROOT / "expected/summary.csv")
sessions = pd.read_csv(ROOT / "expected/sessions.csv", index_col="date")


def row(name_in_summary, period_start):
    return frozen[(frozen.strategy == name_in_summary) & frozen.period.str.startswith(period_start)].iloc[0]


def check(model, name_in_summary, trade):
    res = bm.evaluate(d, {model: trade}).set_index("window")
    for window, start in (("README window", "2022-01-03"), ("after split", "after")):
        want, got = row(name_in_summary, start), res.loc[window]
        assert got.trades == want.trades, (model, window)
        for c in ("mean_bp", "win_rate", "total_return", "sharpe", "max_drawdown"):
            assert abs(got[c] - want[c]) < 1e-9, (model, window, c)


def test_b0_matches_frozen_summary_and_gate():
    check("R0", "no model (rule 1+2)", bm.r0(d))
    assert (bm.r0(d) == sessions.gate).all()


def test_b1_matches_frozen_summary_and_trades():
    check("R1", "original HHR", bm.r1(d))
    assert (bm.r1(d) == sessions.trade_orig).all()


def test_b2_matches_frozen_summary_and_trades():
    check("R2", "averaged HHR (use this)", bm.r2(d))
    assert (bm.r2(d) == sessions.trade_avg).all()


def test_b3_trades_only_inside_the_gate_and_not_before_april_2022():
    for trade in (bm.r3a(d), bm.r3b(d)):
        assert not (trade & ~bm.r0(d)).any()
        assert not trade[:"2022-03-31"].any() and trade.sum() > 150


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
