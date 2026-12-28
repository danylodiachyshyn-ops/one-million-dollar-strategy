"""Train once on 2012-2020 (free data), test on 2021-2026.   python tested/experiment_longtrain.py   (settings fixed in notes/step-15-long-training.md)

Needs data/history/ (python working/fetch_history.py).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working"))
import benchmarks as bm  # noqa: E402
import evaluation as ev  # noqa: E402
import experiment_history as eh  # noqa: E402
import hhr  # noqa: E402
import models  # noqa: E402

TRAIN = ("2012-01-01", "2020-12-31")
WINDOW = 126                      # standardisation, as in R1


def raw_features(bars, vix, vix3m, d):
    """13 inputs known at the signal (15:55, half days 12:55). VIX values are the previous day's closes."""
    close = pd.Series(pd.DatetimeIndex(d.close), d.index)
    grid = np.log(np.column_stack([eh.price_at(bars, close - k * 5 * eh.MIN) for k in range(36, -1, -1)]))      # last 3 hours, 5-minute steps
    step = np.diff(grid, axis=1)
    p = pd.Series(grid[:, -1], d.index)
    # average over the steps that exist; at least half must
    rv = lambda s: pd.Series(np.log(np.sqrt(pd.DataFrame(s ** 2).mean(axis=1).where(np.isfinite(s).mean(axis=1) >= .5)).clip(1e-6)).values, d.index)
    day = pd.to_datetime(d.index)
    prev = lambda s: pd.Series(np.log(s.dropna().reindex(day.union(s.dropna().index)).ffill().shift(1).reindex(day).values), d.index)
    v, v3 = prev(vix), prev(vix3m)
    return pd.DataFrame(dict(
        ret_1d=p.diff(), ret_5d=p.diff(5), ret_21d=p.diff(21), ret_3h=p - grid[:, 0], ret_30m=p - grid[:, 30],
        below_high=p - p.rolling(21, min_periods=10).max(), rv_3h=rv(step), rv_30m=rv(step[:, 30:]), rv_21d=np.log(p.diff().rolling(21, min_periods=10).std()),
        vix=v, vix_1d=v.diff(), vix_5d=v.diff(5), vix_term=v - v3))


def features(bars, vix, vix3m, d):
    return raw_features(bars, vix, vix3m, d).apply(lambda s: hhr.zscore(s, WINDOW))


def ridge(train, y, test):
    """Same penalty as R1, free intercept."""
    A, B = (np.column_stack([np.ones(len(f)), f.values]) for f in (train, test))
    P = np.eye(A.shape[1]) * hhr.RIDGE * len(A)
    P[0, 0] = 0
    return B @ np.linalg.solve(A.T @ A + P, A.T @ y.values)


def load():
    read = lambda n: pd.read_csv(eh.H / f"{n}.csv", index_col=0, parse_dates=True).iloc[:, 0]
    return pd.read_parquet(eh.H / "spx_1m.parquet"), read("VIXCLS"), read("VXVCLS")


def scores(bars, vix, vix3m):
    # a missing exit takes the last price of the 8 hours before: the crash nights of March 2020 must be in the training data
    d = eh.sessions(bars, vix, exit_stale=480)
    F, y = features(bars, vix, vix3m, d), hhr.scaled(d.net)
    fit = d.index[(d.index >= TRAIN[0]) & (d.exit <= TRAIN[1]) & y.notna()]
    test = d.index[d.index > TRAIN[1]]
    return d, F, fit, {n: pd.Series(m(F.loc[fit], y[fit], F.loc[test]), test) for n, m in (("Long ridge", ridge), ("Long trees", models.catboost))}


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    bars, vix, vix3m = load()
    d, F, fit, S = scores(bars, vix, vix3m)
    own = bm.load()
    print(f"trained on {len(fit)} nights, {fit[0]} to {fit[-1]}; crash nights in training:", [k for k in ("2020-03-06", "2020-03-11", "2020-03-12") if k in fit])

    trades = {"R0": bm.r0(own), "R1": bm.r1(own), **{n: own.gate & (s.reindex(own.dates) > 0) for n, s in S.items()}}
    start = "2022-01-03"
    rows = []
    for n, t in trades.items():
        r = ev.session_returns(own, t, start=start)
        k = t[r.index]
        rows.append(dict(model=n, trades=int(k.sum()), mean_bp=r.sum() / k.sum(), win=(r[k] > 0).mean(), sharpe=ev.sharpe(r), max_dd=ev.max_drawdown(r), worst=r.min()))
    print(f"\nMain test {start} to {ev.END}, real gate and real ES returns\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    for a, b in (("Long ridge", "R0"), ("Long trees", "R0"), ("Long ridge", "R1"), ("Long trees", "R1")):
        ra, rb = (ev.session_returns(own, trades[k], start=start) for k in (a, b))
        print(f"{a} minus {b}: %.2f bp per session (%.2f to %.2f)" % ev.block_bootstrap(ra, rb, lambda r: r.mean())[:3])
    g = own.gate & (own.dates <= ev.END)
    n = own.net[g]
    for k, s in S.items():
        s = s.reindex(n.index)
        yes = s > 0
        print(f"{k}: gated nights it takes {n[yes].mean():.1f} bp ({yes.sum()}), skips {n[~yes].mean():.1f} ({(~yes).sum()}), rank correlation {s.rank().corr(n.rank()):.3f}")
        print("   by year, bp:", n[yes].groupby(n.index[yes].str[:4]).mean().round(1).to_dict())
    e = d[(d.index.str[:4] == "2021") & d.ok]
    print("\n2021, stand-in gate and free prices:", {"R0": (int(e.gate.sum()), round(e.net[e.gate].mean(), 1))} |
          {k: (int((e.gate & (s.reindex(e.index) > 0)).sum()), round(e.net[e.gate & (s.reindex(e.index) > 0)].mean(), 1)) for k, s in S.items()})
