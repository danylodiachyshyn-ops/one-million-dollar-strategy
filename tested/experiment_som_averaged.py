"""Step 21: SOM ideas on the averaged model. Settings are fixed in notes/step-21-som-averaged.md.

    python tested/experiment_som_averaged.py
"""
import numpy as np
import pandas as pd
from experiment_som import SIDE, SEEDS, train_som, nearest, som_only, som_ridge
from experiment_som_more import day_shapes, node_values
import hhr
import benchmarks as bm
import evaluation as ev

N = SIDE * SIDE


def main():
    d = bm.load()
    shapes = day_shapes()
    at = lambda index: shapes.reindex(index).fillna(0.0).values
    cache = {}

    def shape_map(train, seed):
        key = (train.index[-1], seed)
        if key not in cache:
            cache[key] = train_som(shapes[shapes.index <= train.index[-1]].values, seed)
        return cache[key]

    def shape_only(seed):
        def model(train, y, test):
            W = shape_map(train, seed)
            return node_values(nearest(at(train.index), W), y.values)[nearest(at(test.index), W)]
        return model

    def shape_ridge(seed):
        def model(train, y, test):
            W = shape_map(train, seed)
            add = lambda f: f.join(pd.DataFrame(np.eye(N)[nearest(at(f.index), W)], f.index).add_prefix("node"))
            return hhr.fit_predict(add(train), y, add(test))
        return model

    def novelty(train, y, test):
        maps = [train_som(train.values, s) for s in SEEDS]
        dist = lambda X: np.mean([np.sqrt(((X - W[nearest(X, W)]) ** 2).sum(1)) for W in maps], axis=0)
        return (dist(test.values) > np.quantile(dist(train.values), 0.8)).astype(float)

    run = lambda m: hhr.walk_forward(d.x, d.flow, d.dates, hhr.AVERAGED, 0, model=m)
    seeds = lambda make: pd.concat([run(make(s)) for s in SEEDS], axis=1).mean(axis=1)
    r2 = bm.r2(d)
    trades = {"R0": bm.r0(d), "R2": r2}
    trades["A SOM alone"] = d.gate & (seeds(som_only) > 0)
    trades["B R2 and SOM"] = r2 & trades["A SOM alone"]
    trades["C R2 + node"] = d.gate & (seeds(som_ridge) > 0)
    trades["D shape alone"] = d.gate & (seeds(shape_only) > 0)
    trades["E R2 and shape"] = r2 & trades["D shape alone"]
    trades["F R2 + shape node"] = d.gate & (seeds(shape_ridge) > 0)

    sel = (d.dates >= "2022-01-03") & (d.dates <= hhr.SPLIT) & d.ok
    table = pd.DataFrame([hhr.summary(n, d.net, t, sel) for n, t in trades.items()])
    print(table.round(3).to_string(index=False))
    ret = lambda t: ev.session_returns(d, t, start="2022-01-03")
    rows = []
    for name in list(trades)[2:]:
        diff, lo, hi, p = ev.block_bootstrap(ret(trades[name]), ret(r2), lambda r: r.mean())
        rows.append(dict(model=name, vs="R2", d_bp_per_session=diff, ci5=lo, ci95=hi, p_better=p))
    cmp = pd.DataFrame(rows)
    print("\n" + cmp.round(3).to_string(index=False))

    flag = run(novelty) > 0.5
    net, f = d.net[r2 & sel], flag[r2 & sel]
    a, gap = net.values, net[f].mean() - net[~f].mean()
    rng = np.random.default_rng(0)
    fake = [a[p].mean() - a[~p].mean() for p in (rng.permutation(f.values) for _ in range(5000))]
    print(f"\nG unfamiliar {f.sum()} nights {net[f].mean():.1f} bp, familiar {(~f).sum()} nights {net[~f].mean():.1f} bp, "
          f"two-sided shuffle p = {np.mean(np.abs(fake) >= abs(gap)):.3f}")
    print(net.groupby([net.index.str[:4], f.values]).agg(["count", "mean"]).round(1))
    table.to_csv(hhr.ROOT / "results/som_averaged_summary.csv", index=False)
    cmp.to_csv(hhr.ROOT / "results/som_averaged_compare.csv", index=False)


if __name__ == "__main__":
    main()
