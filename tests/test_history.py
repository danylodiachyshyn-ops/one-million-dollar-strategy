"""Free-history pipeline agrees with our own trades and uses past data only.   python tests/test_history.py   (needs data/history/)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
import benchmarks as bm  # noqa: E402
import experiment_history as h  # noqa: E402

READY = (h.H / "spx_1m.parquet").exists()      # the data is not in git: without it these tests have nothing to run on
if READY:
    bars = pd.read_parquet(h.H / "spx_1m.parquet")
    vix = pd.read_csv(h.H / "VIXCLS.csv", index_col=0, parse_dates=True).iloc[:, 0]
    d, own = h.sessions(bars, vix), bm.load()


def test_known_years_match_our_trades():
    if READY:
        for y in ("2022", "2024", "2025", "2026"):         # 2023 has patchy bars; 2026 ends in November
            both = d.index[d.ok & (d.index.str[:4] == y)].intersection(own.dates[own.ok])
            assert len(both) > 200 and d.net[both].corr(own.net[both]) > 0.998, y


def test_gate_ignores_later_data():
    if READY:
        cut = "2016-03-15"
        b2, v2 = bars.copy(), vix.copy()
        late = b2.time > pd.Timestamp(cut + " 15:56")
        b2.loc[late, ["open", "close"]] *= np.random.default_rng(0).uniform(.5, 2, (late.sum(), 1))
        v2[v2.index >= cut] *= 3                   # including the VIX close of the day itself
        new = h.sessions(b2, v2)
        assert new.gate[:cut].equals(d.gate[:cut]) and not new.gate[cut:].equals(d.gate[cut:])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok" if READY else "SKIPPED, no data/history/:", name)
