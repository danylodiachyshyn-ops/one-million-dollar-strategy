"""Pattern scripts: right distances, no look-ahead, and they do find a pattern or an effect that is really there.   python tests/test_patterns.py

Made-up data, so no bars are needed. The stumpy check is skipped if stumpy is not installed.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
import patterns_1_data as data  # noqa: E402
import patterns_3_matrix_profile as mp  # noqa: E402
import patterns_4_gate1 as g1  # noqa: E402
import patterns_5_returns as g2  # noqa: E402

RNG = np.random.default_rng(1)
NOISE = RNG.normal(size=(240, 30))
OLD = np.arange(240) < 120
MONTHS = [None] * 120 + [f"2022-{1 + i // 20:02d}" for i in range(120)]


def test_distances_match_stumpy():
    try:
        import stumpy
    except ImportError:
        print("   stumpy not installed, skipped")
        return
    x, m, s = NOISE, 5, 50
    earlier = np.column_stack([x[:s], np.full(s, np.nan)]).ravel()          # a gap keeps windows inside one session
    for version, normalize in (("shape", True), ("level", False)):
        z = mp.windows(x, "ret", m, version, OLD)
        scale = 1 if normalize else np.lib.stride_tricks.sliding_window_view(x, m, axis=1)[OLD].std()
        for pos in (0, 11, 25):
            theirs = stumpy.mass(x[s, pos:pos + m] / scale, earlier / scale, normalize=normalize)
            ours = np.sqrt(mp.sq_dist(z[s, pos][None], z[:s].reshape(-1, m))[0])
            assert np.allclose(ours, theirs[np.isfinite(theirs)], atol=2e-3), version


def test_match_counts_by_hand():
    z = mp.windows(NOISE[:40], "ret", 5, "shape", OLD[:40])
    counts = mp.walk(z)[0].reshape(40, 26)
    for s, pos in ((0, 0), (17, 9), (39, 25)):
        near = (((z - z[s, pos]) ** 2).sum(axis=2) <= 1.0).any(axis=1)
        near[s] = False                                                     # its own session does not count
        assert counts[s, pos] == near.sum()


def test_later_sessions_change_nothing_before():
    x2 = NOISE.copy()
    x2[180:] = RNG.normal(size=(60, 30)) * 5
    for channel, version in (("ret", "shape"), ("vol", "level"), ("cum", "level")):
        a, b = (mp.walk(mp.windows(v, channel, 5, version, OLD), MONTHS) for v in (NOISE, x2))
        assert np.array_equal(a[1][:180], b[1][:180], equal_nan=True)
        assert [a[2][m] for m in MONTHS[120:181:20]] == [b[2][m] for m in MONTHS[120:181:20]]
        assert a[3][:60] == b[3][:60] and a[3][60:] != b[3][60:]


def test_planted_pattern_is_found_and_beats_chance():
    x, shape = NOISE.copy(), np.array([0, 3, -3, 2, 4, -4, 1, 3, -2, -4]) * 1.5
    for s in range(0, 240, 3):
        at = RNG.integers(0, 21)
        x[s, at:at + 10] = shape + RNG.normal(size=10) * 0.3
    z = mp.windows(x, "ret", 10, "shape", OLD)
    counts = mp.walk(z)[0]
    best = z.reshape(-1, 10)[mp.pick(z.reshape(-1, 10), counts, 2.0)[0]]
    assert np.corrcoef(best, shape)[0, 1] > 0.95 and counts.max() >= 75
    real = g1.strength(x, "ret", 10, "shape", OLD)
    assert real > 2 * max(g1.strength(g1.shuffled(x, "ret", OLD, RNG), "ret", 10, "shape", OLD) for _ in range(5))


def test_shuffle_keeps_each_session_and_the_clock():
    profile = np.linspace(1, 4, 30)
    s = g1.shuffled(NOISE * profile, "ret", OLD, RNG)
    usual = np.abs(NOISE * profile)[OLD].mean(axis=0)
    assert np.allclose(np.sort(s / usual, axis=1), np.sort(NOISE * profile / usual, axis=1))


def test_gate2_finds_a_real_effect_and_not_noise():
    n, year = 350, np.repeat(["2022", "2023", "2024", "2025", "2026"], 70)
    f, noise = RNG.random(n) < 0.2, RNG.normal(0, 50, n)
    orders = g2.block_orders(n, RNG)
    assert (np.sort(orders, axis=1) == np.arange(n)).all()
    hit, miss = (g2.test("", f, r, year, orders, RNG) for r in (noise + 35 * f, noise))
    assert hit["p"] < 0.005 and hit["years_same_sign"] >= 4 and hit["ci5"] > 0
    ps = [g2.test("", RNG.random(n) < 0.2, noise, year, orders, RNG)["p"] for _ in range(20)]
    assert 0.2 < np.mean(ps) < 0.8 and miss["p"] > 0.01


def test_fdr_matches_scipy():
    from scipy.stats import false_discovery_control
    p = RNG.random(40) ** 3
    assert np.allclose(g1.fdr(p), false_discovery_control(p))


def test_session_with_a_missing_minute_is_left_out():
    rows = [dict(ts_event="", open=100.0, high=101.0, low=99.0, close=100.0 + (k % 3 - 1), volume=10 + k, symbol="ESH5", date=day, clock=start + k)
            for day, start in (("2025-01-06", data.NORMAL), ("2025-01-07", data.NORMAL), ("2025-07-03", data.HALF)) for k in range(30)]
    del rows[40]
    p = data.build_panel(pd.DataFrame(rows), ["2025-01-06", "2025-01-07", "2025-07-03"])
    assert p.date.unique().tolist() == ["2025-01-06", "2025-07-03"] and p.groupby("date").half_day.first().tolist() == [False, True]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
