"""Forecast ledger: rules hold and trades rebuilt from it equal the benchmark trades.

    python tests/test_ledger.py        (or: pytest tests)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
import benchmarks as bm  # noqa: E402
import hhr  # noqa: E402
import ledger  # noqa: E402

d = bm.load()
L = ledger.build(d)


def test_trades_from_ledger_equal_benchmark_trades():
    for model, fn in (("R1", bm.r1), ("R2", bm.r2), ("R3a", bm.r3a), ("R3b", bm.r3b)):
        assert ledger.trades(L, model, d.gate).equals(fn(d)), model


def test_expected_bp_is_score_times_past_scale():
    ex = L[L.label == "exec_net"]
    assert np.allclose(ex.expected_bp, ex.score * ex.scale)
    # the scale on a date uses only returns up to 2 sessions earlier: changing today's and later returns must not move it
    net2 = d.net.copy()
    net2[d.dates >= "2024-01-02"] *= 3
    new, old = (hhr.past_spread(v).fillna(-1) for v in (net2, d.net))
    assert (new == old)[d.dates < "2024-01-04"].all() and not (new == old)[d.dates > "2024-03-01"].all()


def test_check_rejects_broken_ledgers():
    dup = pd.concat([L, L.iloc[:1]], ignore_index=True)
    late = L.copy()
    late.loc[0, "train_cutoff"] = "2099-01-01"
    for bad in (dup, late, L.drop(columns="scale")):
        try:
            ledger.check(bad)
        except AssertionError:
            continue
        raise AssertionError("check accepted a broken ledger")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
