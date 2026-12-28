"""Monthly cutoffs use past nights only.   python tests/test_cutoff.py   (or: pytest tests)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
from experiment_r1_cutoff import WARMUP, best_total, past_cutoff  # noqa: E402

dates = pd.Index(pd.bdate_range("2022-01-03", periods=300).strftime("%Y-%m-%d"))
rng = np.random.default_rng(0)
score, net = pd.Series(rng.normal(0, .1, 300), dates), pd.Series(rng.normal(0, 40, 300), dates)


def test_cutoffs_ignore_the_same_month_and_later():
    m = dates[200][:7]
    s2, n2 = score.copy(), net.copy()
    s2[dates >= m + "-01"] *= -3
    n2[dates >= m + "-01"] *= -9
    for rule in (lambda p, _: p.quantile(.3), best_total):
        a, b = past_cutoff(score, net, dates, rule), past_cutoff(s2, n2, dates, rule)
        assert a[dates.str[:7] <= m].equals(b[dates.str[:7] <= m]) and not a.equals(b)


def test_zero_until_enough_history():
    c = past_cutoff(score, net, dates, lambda p, _: p.quantile(.3))
    assert (c[:WARMUP] == 0).all() and (c[-50:] != 0).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
