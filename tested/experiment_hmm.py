"""Test A4: Ridge plus HMM regime probabilities.   python tested/experiment_hmm.py   (settings fixed in notes/step-10-hmm.md)"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working"))
import benchmarks as bm  # noqa: E402
import evaluation as ev  # noqa: E402
import hhr  # noqa: E402
import ledger  # noqa: E402
import regimes  # noqa: E402

SEEDS, STATES = range(5), (2, 3)


def probabilities(job):
    states, seed, month = job
    d = bm.load()
    return regimes.month_probabilities(regimes.inputs(d.x, d.flow), month, states, seed)


if __name__ == "__main__":
    d = bm.load()
    months = list(d.dates.str[:7].unique())
    jobs = [(k, s, m) for k in STATES for s in SEEDS for m in months]
    with ProcessPoolExecutor(max(1, os.cpu_count() - 2)) as pool:
        probs = dict(zip(jobs, pool.map(probabilities, jobs, chunksize=10)))
    P = lambda k, s: {m: probs[k, s, m] for m in months}
    LABELS = {"1001": None, "exec": bm.exec_label(d)}
    run = lambda k, s, lab: hhr.walk_forward(d.x, d.flow, d.dates, hhr.ORIGINAL, 4, y=LABELS[lab], model=regimes.ridge_with_regimes(P(k, s)))
    s = {f"A4_{lab}_{k}s": run(k, 0, lab) for lab in LABELS for k in STATES}
    trades = {"R0": bm.r0(d), "R1": bm.r1(d), "R3a": bm.r3a(d), **{n: d.gate & (v > 0) for n, v in s.items()}}

    pd.set_option("display.width", 220)
    print(bm.evaluate(d, trades).round(3).to_string(index=False))
    pairs = [(n, base) for n in s for base in ("R0", "R1" if "1001" in n else "R3a")]
    print("\n" + ev.compare(d, trades, pairs).round(3).to_string(index=False))
    w = (d.dates >= ev.START) & (d.dates <= ev.END) & d.ok
    for n in s:
        base = trades["R1" if "1001" in n else "R3a"]
        add, drop = trades[n] & ~base & w, base & ~trades[n] & w
        print(f"{n}: adds {add.sum()} trades ({d.net[add].mean():.1f} bp), drops {drop.sum()} ({d.net[drop].mean():.1f} bp)")

    print("\nStability (seed 0)")
    for k in STATES:
        live = pd.concat([probs[k, 0, m][probs[k, 0, m].index >= m + "-01"] for m in months])        # what was known each day
        state = pd.Series(live.values.argmax(axis=1), live.index)
        keep = [(a.values.argmax(1) == b.loc[a.index].values.argmax(1)).mean() for a, b in zip(list(P(k, 0).values()), list(P(k, 0).values())[1:])]
        print(f"{k} states: share of days {state.value_counts(normalize=True).sort_index().round(2).tolist()}, "
              f"switches {(state.diff().dropna() != 0).sum()} in {len(state)} days, "
              f"past days keeping their state after a refit: mean {np.mean(keep):.1%}, worst {min(keep):.1%}")
        g = d.gate.reindex(live.index) & (live.index <= ev.END)
        print("   gated nights, net bp by state (count):", {int(i): (round(v.mean(), 1), len(v)) for i, v in d.net[g].groupby(state[g])})
    print("\nSeed check, common window")
    for k in STATES:
        for lab in LABELS:
            res = []
            for seed in SEEDS:
                r = ev.session_returns(d, d.gate & (run(k, seed, lab) > 0))
                res.append(f"{ev.sharpe(r):.2f}")
            print(f"{k} states, {lab}: Sharpe by seed {', '.join(res)}")

    L = pd.concat([ledger.build(d)] + [ledger.rows(n, "move_1001", v) if "1001" in n else ledger.rows(n, "exec_net", v, hhr.past_spread(d.net))
                                       for n, v in s.items()], ignore_index=True)
    ledger.check(L).to_csv(hhr.ROOT / "results/ledger_hmm.csv", index=False)
