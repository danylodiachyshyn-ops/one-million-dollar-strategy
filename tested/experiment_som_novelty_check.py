"""After-the-run look at step 20: how did R1 do on familiar and unfamiliar days, and is it just high VIX?
Exploratory: not fixed in advance.

    python tested/experiment_som_novelty_check.py
"""
import numpy as np
import pandas as pd
from experiment_som import SEEDS, train_som, nearest
import hhr
import benchmarks as bm

d = bm.load()


def novelty(train, y, test):
    maps = [train_som(train.values, s) for s in SEEDS]
    dist = lambda X: np.mean([np.sqrt(((X - W[nearest(X, W)]) ** 2).sum(1)) for W in maps], axis=0)
    return (dist(test.values) > np.quantile(dist(train.values), 0.8)).astype(float)


flag = hhr.walk_forward(d.x, d.flow, d.dates, hhr.ORIGINAL, 4, model=novelty) == 1
sel = bm.r1(d) & (d.dates >= "2022-01-03") & (d.dates <= hhr.SPLIT) & d.ok
net, f = d.net[sel], flag[sel]
vix = d.x.VIX9D_pm.reindex(net.index)
high = vix.rank(ascending=False, method="first") <= f.sum()      # same number of trades, chosen by VIX9D (uses hindsight)
for name, g in (("unfamiliar (SOM)", f), ("high VIX9D", high)):
    print(f"\n{name}; overlap with SOM flag {(g & f).sum()}")
    for label, m in (("yes", g), ("no", ~g)):
        r = net[m]
        print(f"  {label}: {len(r)} trades, mean {r.mean():.1f} bp, std {r.std():.1f}, mean/std {r.mean() / r.std():.2f}, VIX9D {vix[m].mean():.1f}")
year = net.index.str[:4]
print("\nmean bp by year (unfamiliar=True)\n", net.groupby([year, f.values]).agg(["count", "mean"]).round(1))
rng = np.random.default_rng(0)
a = net.values
gap = a[f.values].mean() - a[~f.values].mean()
fake = [a[p].mean() - a[~p].mean() for p in (rng.permutation(f.values) for _ in range(5000))]
print(f"\ngap {gap:.1f} bp, two-sided shuffle p = {np.mean(np.abs(fake) >= abs(gap)):.3f}")
