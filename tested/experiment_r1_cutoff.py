"""R1's decision boundary and R1 against CatBoost.   python tested/experiment_r1_cutoff.py   (checks fixed in notes/step-11-r1-cutoff.md)

Needs results/ledger.csv with the CatBoost rows (python tested/experiment_catboost.py) and results/ledger_hmm.csv (python tested/experiment_hmm.py). Also writes results/nights.csv: one row per
session with the 44 inputs of R1, every saved score, the gate and the net return.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working"))
import benchmarks as bm  # noqa: E402
import evaluation as ev  # noqa: E402
import hhr  # noqa: E402

GRID = np.round(np.arange(-0.10, 0.101, 0.025), 3)
WARMUP = 50


def past_cutoff(score, net, dates, rule):
    """One cutoff per month, from gated nights finished before the month. score and net: gated nights only."""
    out = {}
    for m in dates.str[:7].unique():
        past = score[score.index < m + "-01"].iloc[:-1]          # the newest night may still be open at the refit
        out[m] = rule(past, net[past.index]) if len(past) >= WARMUP else 0.0
    return pd.Series(dates.str[:7], dates).map(out)


def best_total(past, net):
    return GRID[int(np.argmax([net[past > c].sum() for c in GRID]))]


def versus(d, a, b, drop=()):
    """a against b in mean bp per session, with the nights in drop removed from both."""
    ra, rb = (ev.session_returns(d, t).drop(drop, errors="ignore") for t in (a, b))
    est, lo, hi, _ = ev.block_bootstrap(ra, rb, lambda r: r.mean())
    n = a[ra.index].sum()
    return dict(trades=int(n), mean_bp=ra.sum() / n, sharpe=ev.sharpe(ra), sharpe_vs=ev.sharpe(rb), diff=est, ci5=lo, ci95=hi)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    show = lambda title, df: print(f"\n{title}\n" + df.round(2).to_string())
    d = bm.load()
    s, r0 = bm.score_r1(d), bm.r0(d)
    r1 = r0 & (s > 0)
    w = r0 & (d.dates >= ev.START) & (d.dates <= ev.END)
    n, sw = d.net[w], s[w]
    year = n.index.str[:4]

    F = hhr.features(d.x, d.flow, *hhr.ORIGINAL[0]).loc[d.dates]
    L = pd.read_csv(hhr.ROOT / "results/ledger.csv").pivot(index="date", columns="model", values="score")
    assert np.allclose(L.R1, s), "results/ledger.csv is out of date"
    H = pd.read_csv(hhr.ROOT / "results/ledger_hmm.csv").pivot(index="date", columns="model", values="score")
    F.join(L.add_prefix("score_")).join(H.filter(like="A4").add_prefix("score_")).assign(gate=d.gate, net_bp=d.net).to_csv(hhr.ROOT / "results/nights.csv")

    b = pd.cut(sw, [-np.inf, -.10, -.05, 0, .05, .10, np.inf])
    g = n.groupby(b, observed=False)
    show("1. Net bp by R1 score", pd.DataFrame(dict(nights=g.size(), mean=g.mean(), std_error=g.std() / g.size() ** .5, median=g.median(), win=g.apply(lambda v: (v > 0).mean()), worst=g.min())))
    show("   Above / below zero per year", pd.DataFrame({"n above": (sw > 0).groupby(year).sum(), "above": n[sw > 0].groupby(year[sw > 0]).mean(),
         "n below": (sw <= 0).groupby(year).sum(), "below": n[sw <= 0].groupby(year[sw <= 0]).mean(), "below, median": n[sw <= 0].groupby(year[sw <= 0]).median()}))
    show("2. Fixed cutoffs against R0", pd.DataFrame({c: versus(d, r0 & (s > c), r0) for c in GRID}).T)

    rules = {f"past {q:.0%}": (lambda p, _, q=q: p.quantile(q)) for q in (.2, .3, .4)} | {"best past total": best_total}
    cut = {k: past_cutoff(s[r0], d.net[r0], d.dates, f) for k, f in rules.items()}
    show("3. Past-only cutoffs against R0", pd.DataFrame({k: versus(d, r0 & (s > c), r0) for k, c in cut.items()} | {"zero (R1)": versus(d, r1, r0)}).T)
    show("   the same against R1", pd.DataFrame({k: versus(d, r0 & (s > c), r1) for k, c in cut.items()}).T)

    hold = d.t.hold_days[w]
    sets = {"nothing": []} | {f"worst {k}": n.nsmallest(k).index for k in (1, 3, 5, 10)} | {f"best {k}": n.nlargest(k).index for k in (1, 3, 5, 10)}
    sets |= {"2 April 2025 nights": ["2025-04-03", "2025-04-08"], "holiday nights": hold.index[hold.isin([2, 4])]}
    sets |= {y: d.dates[d.dates.str[:4] == y] for y in sorted(set(year))}
    show("4. R1 against R0 without ...", pd.DataFrame({k: versus(d, r1, r0, v) for k, v in sets.items()}).T)

    cat = L.B2_1001.reindex(n.index) > 0
    A, B = (sw > 0) & ~cat, (sw <= 0) & cat
    print(f"\n5. R1-only {A.sum()} nights, CatBoost-only {B.sum()}. Mean {n[A].mean():.1f} / {n[B].mean():.1f}, median {n[A].median():.1f} / {n[B].median():.1f}, "
          f"mean without the 2 worst and 2 best of each {n[A].sort_values()[2:-2].mean():.1f} / {n[B].sort_values()[2:-2].mean():.1f}")
    X = F.loc[n.index]
    Z = ((X - X.mean()) / X.std()).fillna(0.0)
    both, na = np.r_[Z[A].values, Z[B].values], A.sum()
    gap = both[:na].mean(0) - both[na:].mean(0)
    rng = np.random.default_rng(0)
    top = np.array([np.abs(both[p[:na]].mean(0) - both[p[na:]].mean(0)).max() for p in (rng.permutation(len(both)) for _ in range(4000))])
    rank = Z.rank().corrwith(n.rank())
    null = np.array([np.abs(np.corrcoef(Z.rank().values.T, rng.permutation(n.rank().values))[-1, :-1]).max() for _ in range(1000)])
    T = pd.DataFrame(dict(gap_sd=gap, p_gap=[(top >= abs(v)).mean() for v in gap], corr_return=rank.values, p_return=[(null >= abs(v)).mean() for v in rank]), Z.columns)
    show("   Inputs that differ most (p corrected for 44 inputs)", T.sort_values("gap_sd", key=abs, ascending=False).head(10))
    show("   Inputs that go most with returns, all 314 nights", T.sort_values("corr_return", key=abs, ascending=False).head(6))
