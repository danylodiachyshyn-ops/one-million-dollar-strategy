"""Patterns, step 4 (gate 1): do the motifs repeat more than chance, in most years, steadily?   python tested/patterns_4_gate1.py

No returns after the entry are read here. Pass marks: notes/step-16-patterns.md. Writes results/patterns/gate1.csv
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import patterns_3_matrix_profile as mp  # noqa: E402  (first: it limits the threads per process)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SHUFFLES, EVERY = 99, 4
KEY = ["channel", "length", "version"]


def shuffled(x, channel, scale_rows, rng):
    """Same minutes in random order within each session. The usual size of each minute of the clock stays in place."""
    if channel == "vol":
        usual = x[scale_rows].mean(axis=0)
        return rng.permuted(x - usual, axis=1) + usual
    usual = np.abs(x[scale_rows]).mean(axis=0)
    return rng.permuted(x / usual, axis=1) * usual


def strength(x, channel, length, version, scale_rows):
    """Mean number of sessions matched by the five motifs."""
    z = mp.windows(x, channel, length, version, scale_rows)
    counts = mp.walk(z)[0]
    return counts[mp.pick(z.reshape(-1, length), counts, mp.MATCH * length)].mean()


def against_chance(config):
    channel, length, version = config
    panel = pd.read_parquet(mp.OUT / "panel.parquet", columns=["date", "minute", "ret", channel] if channel != "ret" else ["date", "minute", "ret"])
    base = mp.wide(panel, "ret" if channel == "cum" else channel).iloc[::EVERY]
    old, x = base.index < mp.FIRST, base.values
    as_channel = (lambda v: v.cumsum(axis=1)) if channel == "cum" else (lambda v: v)
    real = strength(as_channel(x), channel, length, version, old)
    rng = np.random.default_rng(0)
    null = np.array([strength(as_channel(shuffled(x, channel, old, rng)), channel, length, version, old) for _ in range(SHUFFLES)])
    return dict(zip(KEY, config), real=real, shuffled=null.mean(), p=(1 + (null >= real).sum()) / (1 + SHUFFLES))


def fdr(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def steadiness(config):
    channel, length, version = config
    pick = lambda t: t[(t.channel == channel) & (t.length == length) & (t.version == version)]
    cat, a = pick(pd.read_parquet(mp.OUT / "motifs.parquet")), pick(pd.read_parquet(mp.OUT / "assignments.parquet"))
    x = mp.wide(pd.read_parquet(mp.OUT / "panel.parquet", columns=["date", "minute", channel]), channel)
    z = mp.windows(x.values, channel, length, version, x.index < mp.FIRST)
    names = cat.groupby("month").name.agg(set)
    kept = [len(b & a_) / len(b) for a_, b in zip(names, names[1:])]
    end = cat[cat.month == cat.month.max()]
    years = []
    for e in end.itertuples():
        hit = (mp.sq_dist(z[x.index.get_loc(e.example), e.minute][None], z.reshape(-1, length))[0] <= mp.MATCH * length).reshape(len(x), -1).any(axis=1)
        years.append((pd.Series(hit).groupby(x.index.str[:4]).sum() >= 10).sum())
    return dict(zip(KEY, config), years_worst=min(years), kept_monthly=np.mean(kept), first_still_there=len(names.iloc[0] & names.iloc[-1]), matched_after=(a.distance <= 1).mean())


if __name__ == "__main__":
    jobs = sorted(mp.CONFIGS, key=lambda c: c[1])
    with ProcessPoolExecutor(8) as pool:
        chance, steady = pool.map(against_chance, jobs), pool.map(steadiness, jobs)
        t = pd.DataFrame(chance).merge(pd.DataFrame(steady), on=KEY)
    t["lift"], t["p_fdr"] = t.real / t.shuffled, fdr(t.p)
    t["a_chance"], t["b_years"] = t.p_fdr <= 0.05, t.years_worst >= 8
    t["c_steady"], t["d_seen"] = (t.kept_monthly >= 0.8) & (t.first_still_there >= 3), t.matched_after >= 0.5
    t["passes"] = t[["a_chance", "b_years", "c_steady", "d_seen"]].all(axis=1)
    t = t.sort_values(KEY)
    t.to_csv(mp.OUT / "gate1.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(t.round(2).replace({True: "yes", False: "-"}).to_string(index=False))
    print(f"\nGATE 1: {t.passes.sum()} of {len(t)} configurations pass:", [f"{r.channel} {r.length} {r.version}" for r in t[t.passes].itertuples()])
