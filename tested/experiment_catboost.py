"""Test A2: CatBoost against the Ridge benchmarks.   python tested/experiment_catboost.py   (settings fixed in notes/step-9-catboost.md)"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working"))
import benchmarks as bm  # noqa: E402
import evaluation as ev  # noqa: E402
import hhr  # noqa: E402
import ledger  # noqa: E402
import models  # noqa: E402


LABELS = {"B2_1001": lambda d: None, "B2_exec": bm.exec_label}


def score(job):
    """CatBoost scores for one (label name, seed)."""
    name, seed = job
    d = bm.load()
    return hhr.walk_forward(d.x, d.flow, d.dates, hhr.ORIGINAL, 4, y=LABELS[name](d), model=partial(models.catboost, seed=seed))


if __name__ == "__main__":
    d = bm.load()
    jobs = [(name, seed) for seed in range(5) for name in LABELS]
    with ProcessPoolExecutor(max(1, os.cpu_count() - 2)) as pool:      # one single-threaded fit series per process
        done = dict(zip(jobs, pool.map(score, jobs)))
    s = {name: done[name, 0] for name in LABELS}
    trades = {"R0": bm.r0(d), "R1": bm.r1(d), "R3a": bm.r3a(d), **{k: d.gate & (v > 0) for k, v in s.items()}}
    pd.set_option("display.width", 220)
    print(bm.evaluate(d, trades).round(3).to_string(index=False))
    cmp = ev.compare(d, trades, [("B2_1001", "R0"), ("B2_exec", "R0"), ("B2_1001", "R1"), ("B2_exec", "R1"), ("B2_exec", "R3a")])
    print("\n" + cmp.round(3).to_string(index=False))
    print("\n" + ev.cost_stress(d, trades, (1.0, 2.0)).round(3).to_string(index=False))
    print("\n" + ev.half_year_view(d, {k: trades[k] for k in ("R0", "R1", "B2_1001", "B2_exec")}).filter(like=" bp").round(1).to_string())
    L = pd.concat([ledger.build(d), ledger.rows("B2_1001", "move_1001", s["B2_1001"]),
                   ledger.rows("B2_exec", "exec_net", s["B2_exec"], hhr.past_spread(d.net))], ignore_index=True)
    (hhr.ROOT / "results").mkdir(exist_ok=True)
    ledger.check(L).to_csv(hhr.ROOT / "results/ledger.csv", index=False)
    print("\nSeed check, common window")
    for (k, seed), v in done.items():
        t = d.gate & (v > 0)
        r = ev.session_returns(d, t)
        print(f"seed {seed} {k}: {int(t[r.index].sum())} trades, {r.sum() / t[r.index].sum():.1f} bp, Sharpe {ev.sharpe(r):.2f}")
