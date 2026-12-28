"""Evaluation harness: bootstrap, cost stress and metrics behave as defined.

    python tests/test_evaluation.py        (or: pytest tests)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
import benchmarks as bm  # noqa: E402
import evaluation as ev  # noqa: E402
import hhr  # noqa: E402

rng = np.random.default_rng(5)
A = pd.Series(rng.normal(3, 40, 1200))


def test_identical_series_have_zero_difference():
    est, lo, hi, p = ev.block_bootstrap(A, A.copy(), lambda r: r.mean())
    assert est == 0 and lo == 0 and hi == 0 and p == 0


def test_constant_shift_is_recovered_exactly():
    est, lo, hi, _ = ev.block_bootstrap(A + 5, A, lambda r: r.mean())
    assert abs(est - 5) < 1e-9 and abs(lo - 5) < 1e-9 and abs(hi - 5) < 1e-9


def test_interval_is_wide_for_noise_and_contains_zero():
    other = pd.Series(rng.normal(3, 40, 1200))
    est, lo, hi, _ = ev.block_bootstrap(A, other, lambda r: r.mean())
    assert lo < 0 < hi and hi - lo > 3     # 1200 sessions at 40 bp: standard error 1.6 bp per series


def test_bootstrap_is_repeatable():
    assert ev.block_bootstrap(A, A + 1, ev.sharpe) == ev.block_bootstrap(A, A + 1, ev.sharpe)


def test_sharpe_and_drawdown_match_the_benchmark_summary():
    d = bm.load()
    t = bm.r1(d)
    r = ev.session_returns(d, t, start="2022-01-03")
    want = hhr.summary("x", d.net, t, (d.dates >= "2022-01-03") & (d.dates <= hhr.SPLIT) & d.ok)
    assert abs(ev.sharpe(r) - want["sharpe"]) < 1e-9 and abs(ev.max_drawdown(r) - want["max_drawdown"]) < 1e-9


def test_cost_multiplier_changes_only_costs():
    d = bm.load()
    t = bm.r0(d)
    base, same, double = (ev.session_returns(d, t, k) for k in (1.0, 1.0, 2.0))
    assert base.equals(same)
    cost = (d.t.gross_bp - d.net)[base.index]
    assert np.allclose((base - double)[t[base.index]], cost[t[base.index]])      # one more unit of cost per trade
    assert (base - double)[~t[base.index]].abs().max() == 0                      # no trade, no cost


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
