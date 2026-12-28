"""Targets and execution mapping, checked on the real data/execution.csv.

    python tests/test_targets.py        (or: pytest tests)

Three sessions were worked out by hand with exact fractions, from the CSV row (not from targets.py).
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
from targets import execution_targets  # noqa: E402

e = pd.read_csv(ROOT / "data/execution.csv", index_col="date")
x = pd.read_csv(ROOT / "data/model_inputs.csv", index_col="date")
T = execution_targets(e, x)

# date: (gross, net, r_0000, r_0826), all bp. Normal day, Friday signal entered on Sunday, half day before 4 July.
HAND = {"2022-01-03": (38.958322, 37.725043, 28.761178, 49.155467),
        "2022-01-07": (-4.024685, -5.290260, 33.807352, -41.856721),
        "2023-07-03": (-30.328325, -31.362493, -7.790762, -52.865888)}


def test_hand_calculated_sessions():
    for d, (gross, net, r0, r8) in HAND.items():
        got = T.loc[d, ["gross_bp", "net_bp", "r_0000", "r_0826"]].astype(float)
        assert all(abs(g - h) < 1e-5 for g, h in zip(got, (gross, net, r0, r8))), (d, got.tolist())


def test_net_is_the_benchmark_net():
    ref = pd.read_csv(ROOT / "expected/sessions.csv", index_col="date").net_bp
    assert T.net_bp.sub(ref).dropna().abs().max() < 1e-9 and T.net_bp.notna().sum() == ref.notna().sum()


def test_excluded_sessions():
    assert T.index[T.excluded != ""].tolist() == ["2025-11-26"], "unexpected missing prices"
    assert T.loc[T.excluded == "", ["gross_bp", "net_bp"]].notna().all().all()


def test_friday_sunday_mapping():
    dow = pd.Series(pd.to_datetime(e.index).day_name(), e.index)
    time = e.entry_time.str[11:]
    sunday = e[time == "18:06"]
    assert (dow[sunday.index] == "Friday").all() and len(sunday) == 224
    assert (pd.to_datetime(sunday.entry_time).dt.day_name() == "Sunday").all()
    assert (pd.to_datetime(sunday.exit_day).dt.day_name() == "Monday").all()
    assert set(time) == {"15:56", "18:06", "12:56"}
    assert e.index[time == "12:56"].tolist() == ["2023-07-03", "2024-07-03", "2024-12-24", "2025-07-03", "2025-12-24"]
    assert (e.exit_day == x.exit.reindex(e.index)).all() and (e.exit_day > e.index.to_series()).all()


def test_entry_matches_model_price_except_sunday():
    diff = (e.entry - x.pm1.reindex(e.index)).abs() > 0.01
    assert (diff == (e.entry_time.str[11:] == "18:06")).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
