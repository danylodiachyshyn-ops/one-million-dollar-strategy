"""Component models: no future data, repeatable.

    python tests/test_models.py        (or: pytest tests)
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
sys.path.insert(0, str(ROOT / "tests"))
import hhr  # noqa: E402
import models  # noqa: E402
from targets import execution_targets  # noqa: E402
from test_no_leakage import load, scramble  # noqa: E402

CUT = "2023-07-14"


def test_catboost_future_does_not_change_past_scores():
    x, flow, all_dates = load()
    e = pd.read_csv(ROOT / "data/execution.csv", index_col="date")
    dates = all_dates[(all_dates >= "2023-06-01") & (all_dates <= CUT)]     # two refits are enough
    run = lambda x, flow, e: hhr.walk_forward(x, flow, dates, hhr.ORIGINAL, 4, y=hhr.scaled(execution_targets(e, x).net_bp), model=models.catboost)
    base = run(x, flow, e)
    assert base.equals(run(x, flow, e)), "same data, different scores"
    assert base.equals(run(scramble(x, x.index > CUT, 1), scramble(flow, flow.index > CUT, 2), scramble(e, e.index > CUT, 3)))
    assert not base.equals(run(scramble(x, x.index < "2023-05-01", 4), flow, e)), "control: past data must matter"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
