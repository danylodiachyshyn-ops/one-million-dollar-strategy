"""Steps 18-20: more uses of a self-organising map. Settings are fixed in notes/step-18..20.

    python tested/experiment_som_more.py
"""
import numpy as np
import pandas as pd
from experiment_som import SIDE, SHRINK, SEEDS, train_som, nearest
import hhr
import benchmarks as bm
import evaluation as ev

HISTORY = hhr.ROOT / "data/VX_statistics/5 min history VIX VVIX COR SPX.csv"
POINTS, N = 39, SIDE * SIDE


def day_shapes():
    """One row per session: SPX and VIX paths 09:30-15:50 New York (12:50 on half days), scaled by past spread."""
    h = pd.read_csv(HISTORY, usecols=["Date", "SPX", "VIX"]).dropna(subset=["Date"])
    t = pd.to_datetime(h.Date, format="%m/%d/%Y %H:%M").dt.tz_localize("Europe/Berlin", ambiguous="NaT", nonexistent="NaT")
    h = h.assign(t=t.dt.tz_convert("America/New_York")).dropna(subset=["t"])
    h["date"], h["m"] = h.t.dt.strftime("%Y-%m-%d"), h.t.dt.hour * 60 + h.t.dt.minute
    h = h[(h.m >= 570) & (h.m <= 975)]
    rows = {}
    for date, g in h.groupby("date"):
        g = g.drop_duplicates("m").set_index("m")
        spx = g.SPX.dropna()
        if spx.empty:
            continue
        end = 770 if spx.index.max() < 900 else 950
        grid = range(570, end + 1, 5)
        p = g[["SPX", "VIX"]].reindex(grid)
        if p.notna().mean().min() < 0.9:
            continue
        p = np.log(p.ffill().bfill())
        p -= p.iloc[0]
        at = np.linspace(0, 1, len(p))
        rows[date] = np.concatenate([np.interp(np.linspace(0, 1, POINTS), at, p[c]) for c in ("SPX", "VIX")])
    s = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    for first in (0, POINTS):
        spread = s[first + POINTS - 1].shift(1).rolling(63, min_periods=42).std()
        s.iloc[:, first:first + POINTS] = s.iloc[:, first:first + POINTS].div(spread, axis=0)
    return s.dropna().clip(-4, 4)


def node_values(node, y):
    return np.bincount(node, y, N) / (np.bincount(node, minlength=N) + SHRINK)


def main():
    d = bm.load()
    shapes = day_shapes()
    print("shape sessions", len(shapes), "missing from inputs:", [i for i in d.x.index if i not in shapes.index])
    run = lambda m: hhr.walk_forward(d.x, d.flow, d.dates, hhr.ORIGINAL, 4, model=m)
    mean = lambda s: pd.concat(s, axis=1).mean(axis=1)
    cache = {}
    at = lambda index: shapes.reindex(index).fillna(0.0).values      # no shape (missing bars): flat path

    def shape_map(train, seed):
        key = (train.index[-1], seed)
        if key not in cache:
            cache[key] = train_som(shapes[shapes.index <= train.index[-1]].values, seed)
        return cache[key]

    def shape_only(seed):
        def model(train, y, test):
            W = shape_map(train, seed)
            v = node_values(nearest(at(train.index), W), y.values)
            return v[nearest(at(test.index), W)]
        return model

    def shape_ridge(seed):
        def model(train, y, test):
            W = shape_map(train, seed)
            add = lambda f: f.join(pd.DataFrame(np.eye(N)[nearest(at(f.index), W)], f.index).add_prefix("node"))
            return hhr.fit_predict(add(train), y, add(test))
        return model

    # step 19: values from gated training nights only
    down = d.x.SPX_pm.diff() < 0
    gated = down & hhr.volatility_gate(d.x, d.x.index.to_series())

    def gated_value(seed):
        def model(train, y, test):
            W = train_som(train.values, seed)
            g = gated.loc[train.index].values
            v = node_values(nearest(train.values[g], W), y.values[g])
            return v[nearest(test.values, W)]
        return model

    # step 20: 1 = unfamiliar, 0 = familiar (share of seeds is not used: novelty is averaged first)
    def novelty(train, y, test):
        dist = lambda X: np.mean([np.sqrt(((X - W[nearest(X, W)]) ** 2).sum(1)) for W in maps], axis=0)
        maps = [train_som(train.values, s) for s in SEEDS]
        return (dist(test.values) > np.quantile(dist(train.values), 0.8)).astype(float)

    r0, r1 = bm.r0(d), bm.r1(d)
    trades = {"R0": r0, "R1": r1}
    s1 = [run(shape_only(s)) for s in SEEDS]
    s3 = [run(shape_ridge(s)) for s in SEEDS]
    trades["18 shape alone"] = d.gate & (mean(s1) > 0)
    trades["18 R1 and shape"] = r1 & trades["18 shape alone"]
    trades["18 R1 + shape node"] = d.gate & (mean(s3) > 0)
    trades["19 R1 with veto"] = r1 & (mean([run(gated_value(s)) for s in SEEDS]) > 0)
    size = r1 * (1 - 0.5 * run(novelty))

    sel = (d.dates >= "2022-01-03") & (d.dates <= hhr.SPLIT) & d.ok
    table = pd.DataFrame([hhr.summary(n, d.net, t, sel) for n, t in trades.items()])
    print(table.round(3).to_string(index=False))
    ret = lambda t: ev.session_returns(d, t, start="2022-01-03")
    rows = []
    for name in list(trades)[2:]:
        for base in ("R0", "R1"):
            diff, lo, hi, p = ev.block_bootstrap(ret(trades[name]), ret(trades[base]), lambda r: r.mean())
            rows.append(dict(model=name, vs=base, d_bp_per_session=diff, ci5=lo, ci95=hi, p_better=p))
    print("\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    for name, scores in (("18 alone", s1), ("18 + node", s3)):
        sh = [hhr.summary(name, d.net, d.gate & (s > 0), sel)["sharpe"] for s in scores]
        print(f"{name} Sharpe across single seeds: {min(sh):.2f} to {max(sh):.2f}")

    a, b = ret(size), ret(r1)
    half = int(((size == 0.5) & sel).sum())
    diff, lo, hi, p = ev.block_bootstrap(a, b, ev.sharpe)
    print(f"\n20 half size on {half} of {int((r1 & sel).sum())} trades: Sharpe {ev.sharpe(a):.3f} vs {ev.sharpe(b):.3f}, "
          f"difference {diff:.3f} ({lo:.3f} to {hi:.3f}), max drawdown {ev.max_drawdown(a):.4f} vs {ev.max_drawdown(b):.4f}, "
          f"total {(1 + a / 1e4).prod() - 1:.3f} vs {(1 + b / 1e4).prod() - 1:.3f}")
    # placebo: halve the same number of randomly chosen R1 trades
    idx = np.flatnonzero((r1 & sel).values)
    rng = np.random.default_rng(0)
    fake = []
    for _ in range(2000):
        s = r1 * 1.0
        s.iloc[rng.choice(idx, half, replace=False)] = 0.5
        fake.append(ev.sharpe(ret(s)))
    print(f"placebo: random halving does at least as well in {np.mean(np.array(fake) >= ev.sharpe(a)):.3f} of 2000 tries")
    table.to_csv(hhr.ROOT / "results/som_more_summary.csv", index=False)


if __name__ == "__main__":
    main()
