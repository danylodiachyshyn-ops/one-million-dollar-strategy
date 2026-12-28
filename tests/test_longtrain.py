"""Long-history model: nothing after 2020 reaches the fit, nothing after the signal reaches a score.   python tests/test_longtrain.py   (needs data/history/)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
import experiment_history as eh  # noqa: E402
import experiment_longtrain as lt  # noqa: E402

READY = (eh.H / "spx_1m.parquet").exists()


def test_no_future_data():
    if not READY:
        return
    bars, vix, vix3m = lt.load()
    _, _, fit, base = lt.scores(bars, vix, vix3m)
    assert fit[-1] < "2021" and "2020-03-11" in fit
    cut = pd.Timestamp("2022-06-15")
    b, v, v3 = bars.copy(), vix.copy(), vix3m.copy()
    late = b.time > cut + pd.Timedelta("15h56min")
    b.loc[late, ["open", "close"]] *= np.random.default_rng(0).uniform(.5, 2, (late.sum(), 1))
    v[v.index >= cut] *= 3                       # the VIX close of the day itself is not known at 15:55
    v3[v3.index >= cut] *= 3
    new = lt.scores(b, v, v3)[3]
    for k in base:
        assert base[k][:"2022-06-15"].equals(new[k][:"2022-06-15"]) and not base[k]["2022-06-16":].equals(new[k]["2022-06-16":]), k


if __name__ == "__main__":
    test_no_future_data()
    print("ok" if READY else "SKIPPED, no data/history/")
