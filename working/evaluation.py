"""Judge any trade series: paired same-date comparison with uncertainty, cost stress, half-year view.

    python working/evaluation.py

A model is a boolean Series (trade yes/no per session), as in benchmarks.py. Returns are per session in bp
(net return on a trade night, 0 otherwise), so two models are compared on exactly the same sessions.
"""
import numpy as np
import pandas as pd
import hhr
import benchmarks as bm

START, END = "2022-04-01", hhr.SPLIT      # the common window
BLOCK, DRAWS, SEED = 10, 4000, 0           # moving blocks of 10 sessions, 4000 resamples


def session_returns(d, trade, cost_mult=1.0, start=START, end=END):
    """bp per session. cost_mult scales all costs: 1 = as in the benchmark, 1.5 = costs 50% higher."""
    cost = d.t.gross_bp - d.net                       # fee_bp plus the extra tick, per session
    net = d.t.gross_bp - cost * cost_mult
    sel = (d.dates >= start) & (d.dates <= end) & d.ok
    return (net * trade)[sel].fillna(0.0)


def sharpe(r):
    return r.mean() / r.std() * 252 ** 0.5


def max_drawdown(r):
    eq = (1 + r / 1e4).cumprod()
    return (eq / eq.cummax().clip(lower=1) - 1).min()


def block_bootstrap(a, b, stat, block=BLOCK, draws=DRAWS, seed=SEED):
    """Statistic stat(a) - stat(b) on the same resampled sessions (moving blocks, so streaks stay together).
    Returns point estimate, 5th and 95th percentile, and the share of draws above zero."""
    a, b = a.values, b.values
    n = len(a)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(draws, -(-n // block)))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    out = np.array([stat(pd.Series(a[i])) - stat(pd.Series(b[i])) for i in idx])
    return stat(pd.Series(a)) - stat(pd.Series(b)), *np.percentile(out, [5, 95]), (out > 0).mean()


def compare(d, trades, pairs):
    """One row per (model, baseline): trades, paired difference in mean bp per session and in Sharpe, with 90% intervals."""
    rows = []
    for m, base in pairs:
        a, b = session_returns(d, trades[m]), session_returns(d, trades[base])
        mean = block_bootstrap(a, b, lambda r: r.mean())
        sh = block_bootstrap(a, b, sharpe)
        rows.append({"model": m, "vs": base, "trades": int(trades[m][a.index].sum()), "trades_vs": int(trades[base][a.index].sum()),
                     "d_mean_bp_per_session": mean[0], "ci5": mean[1], "ci95": mean[2], "p_better": mean[3],
                     "d_sharpe": sh[0], "sh_ci5": sh[1], "sh_ci95": sh[2], "d_maxdd": max_drawdown(a) - max_drawdown(b)})
    return pd.DataFrame(rows)


def cost_stress(d, trades, mults=(1.0, 1.25, 1.5, 2.0)):
    rows = []
    for k in mults:
        for m, t in trades.items():
            r = session_returns(d, t, k)
            n = int(t[r.index].sum())
            rows.append({"costs x": k, "model": m, "trades": n, "mean_bp_per_trade": r.sum() / n, "sharpe": sharpe(r), "max_dd": max_drawdown(r)})
    return pd.DataFrame(rows)


def half_year_view(d, trades):
    sel = (d.dates >= START) & (d.dates <= END)
    return hhr.half_years(d.net, trades, d.ok & sel)


if __name__ == "__main__":
    d = bm.load()
    trades = {"R0": bm.r0(d), "R1": bm.r1(d), "R2": bm.r2(d), "R3a": bm.r3a(d), "R3b": bm.r3b(d)}
    pd.set_option("display.width", 200)
    print(f"Common window {START} to {END}. Differences are per session, with 90% block-bootstrap intervals.\n")
    cmp = compare(d, trades, [("R1", "R0"), ("R2", "R0"), ("R3a", "R0"), ("R3b", "R0"), ("R2", "R1"), ("R3a", "R1"), ("R3b", "R2")])
    print(cmp.round(4).to_string(index=False))
    print("\nCost stress (same trades, all costs scaled)\n" + cost_stress(d, trades).round(3).to_string(index=False))
    (hhr.ROOT / "results").mkdir(exist_ok=True)
    cmp.to_csv(hhr.ROOT / "results/compare.csv", index=False)
    half_year_view(d, trades).to_csv(hhr.ROOT / "results/half_years_common.csv")
