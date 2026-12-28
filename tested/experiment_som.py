"""Step 17: self-organising map on R1's inputs. Settings are fixed in notes/step-17-som.md.

    python tested/experiment_som.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working"))
import hhr
import benchmarks as bm
import evaluation as ev

SIDE, PASSES, SHRINK, SEEDS = 4, 30, 10, range(10)
GRID = np.array([(i, j) for i in range(SIDE) for j in range(SIDE)])
GRID_D2 = ((GRID[:, None] - GRID[None]) ** 2).sum(-1)


def nearest(X, W):
    return ((X[:, None] - W[None]) ** 2).sum(-1).argmin(1)


def train_som(X, seed):
    W = X[np.random.default_rng(seed).choice(len(X), SIDE * SIDE, replace=len(X) < SIDE * SIDE)].copy()
    for width in np.geomspace(2.0, 0.5, PASSES):
        H = np.exp(-GRID_D2[:, nearest(X, W)] / (2 * width ** 2))
        W = H @ X / H.sum(1, keepdims=True)
    return W


def som_only(seed):
    def model(train, y, test):
        W = train_som(train.values, seed)
        node = nearest(train.values, W)
        value = np.bincount(node, y.values, SIDE * SIDE) / (np.bincount(node, minlength=SIDE * SIDE) + SHRINK)
        return value[nearest(test.values, W)]
    return model


def som_ridge(seed):
    def model(train, y, test):
        W = train_som(train.values, seed)
        add = lambda f: f.join(pd.DataFrame(np.eye(SIDE * SIDE)[nearest(f.values, W)], f.index).add_prefix("node"))
        return hhr.fit_predict(add(train), y, add(test))
    return model


def main():
    d = bm.load()
    run = lambda m: hhr.walk_forward(d.x, d.flow, d.dates, hhr.ORIGINAL, 4, model=m)
    s1 = [run(som_only(s)) for s in SEEDS]
    s3 = [run(som_ridge(s)) for s in SEEDS]
    mean = lambda scores: pd.concat(scores, axis=1).mean(axis=1)
    trades = {"R0": bm.r0(d), "R1": bm.r1(d)}
    trades["S1 SOM alone"] = d.gate & (mean(s1) > 0)
    trades["S2 R1 and SOM"] = trades["R1"] & trades["S1 SOM alone"]
    trades["S3 R1 + node"] = d.gate & (mean(s3) > 0)

    sel = (d.dates >= "2022-01-03") & (d.dates <= hhr.SPLIT) & d.ok
    table = pd.DataFrame([hhr.summary(n, d.net, t, sel) for n, t in trades.items()])
    print(table.round(3).to_string(index=False))
    rows = []
    for name in list(trades)[2:]:
        for base in ("R0", "R1"):
            a, b = (ev.session_returns(d, trades[k], start="2022-01-03") for k in (name, base))
            diff, lo, hi, p = ev.block_bootstrap(a, b, lambda r: r.mean())
            rows.append(dict(model=name, vs=base, d_bp_per_session=diff, ci5=lo, ci95=hi, p_better=p))
    cmp = pd.DataFrame(rows)
    print("\n" + cmp.round(3).to_string(index=False))
    for name, scores in (("S1", s1), ("S3", s3)):
        sh = [hhr.summary(name, d.net, d.gate & (s > 0), sel)["sharpe"] for s in scores]
        print(f"\n{name} Sharpe across single seeds: {min(sh):.2f} to {max(sh):.2f}")
    out = hhr.ROOT / "results"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "som_summary.csv", index=False)
    cmp.to_csv(out / "som_compare.csv", index=False)


if __name__ == "__main__":
    main()
