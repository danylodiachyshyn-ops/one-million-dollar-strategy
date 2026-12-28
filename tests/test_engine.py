"""The walk-forward engine takes any label and any model, and keeps the rules (past nights only, monthly refit).

    python tests/test_engine.py        (or: pytest tests)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
sys.path.insert(0, str(ROOT / "tests"))
import hhr  # noqa: E402
from targets import execution_targets  # noqa: E402
from test_no_leakage import load, scramble  # noqa: E402

x, flow, dates = load()
e = pd.read_csv(ROOT / "data/execution.csv", index_col="date")


def test_default_path_reproduces_the_frozen_scores():
    ref = pd.read_csv(ROOT / "expected/sessions.csv", index_col="date")
    for col, (settings, skip) in {"score_avg": (hhr.AVERAGED, 0), "score_orig": (hhr.ORIGINAL, 4)}.items():
        got = hhr.walk_forward(x, flow, dates, settings, skip)
        assert (got - ref[col]).abs().max() < 1e-9, col


def test_model_only_sees_finished_nights_with_a_label():
    seen = []

    def spy(train, y, test):
        assert y.notna().all() and len(train) == len(y)
        month = test.index[0][:7]
        assert (x.exit.reindex(train.index) < month + "-01").all(), "a training night is not finished before the month starts"
        assert train.index.max() < test.index.min()
        seen.append(month)
        return np.zeros(len(test))

    got = hhr.walk_forward(x, flow, dates, hhr.ORIGINAL, 4, model=spy)
    assert (got == 0).all() and len(seen) == dates.str[:7].nunique()


def test_execution_label_gives_scores_only_once_there_is_enough_training():
    label = hhr.scaled(execution_targets(e, x).net_bp)
    got = hhr.walk_forward(x, flow, dates, [(126, 5)], 0, y=label)
    # the label starts 2022-02-03 (it needs 21 past values to scale), so March has only 18 finished nights: first score in April
    assert got[:"2022-03-31"].isna().all()
    assert got["2022-04-01":].notna().all()
    assert got.notna().sum() > 1000


def test_execution_label_future_does_not_change_past_scores():
    cut = "2024-03-15"
    d = dates[dates <= cut]
    label = lambda xx, ee: hhr.scaled(execution_targets(ee, xx).net_bp)
    base = hhr.walk_forward(x, flow, d, [(126, 5)], 0, y=label(x, e))
    x2, flow2, e2 = scramble(x, x.index > cut, 1), scramble(flow, flow.index > cut, 2), scramble(e, e.index > cut, 3)
    changed = hhr.walk_forward(x2, flow2, d, [(126, 5)], 0, y=label(x2, e2))
    assert base.equals(changed)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
