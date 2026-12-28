"""Patterns, step 2: the models we already have, on the sessions that have minute bars.   python tested/patterns_2_baseline.py

CatBoost and HMM were removed after they were rejected. Their code is read from git commit 7bc14af into a temporary folder. Needs catboost.
"""
from concurrent.futures import ProcessPoolExecutor
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working"))
import benchmarks as bm  # noqa: E402
import evaluation as ev  # noqa: E402
import hhr  # noqa: E402

OUT = hhr.ROOT / "results/patterns"


def score(job):
    """R1's walk-forward with another model for one test month (None = all months at once)."""
    folder, name, month = job
    sys.path.insert(0, folder)
    d = bm.load()
    dates = d.dates[d.dates.str[:7] == month]
    if name == "catboost":
        import models
        model = models.catboost
    else:
        import regimes
        model = regimes.ridge_with_regimes({month: regimes.month_probabilities(regimes.inputs(d.x, d.flow), month, 2, 0)})
    return hhr.walk_forward(d.x, d.flow, dates, hhr.ORIGINAL, 4, model=model)


if __name__ == "__main__":
    d = bm.load()
    with tempfile.TemporaryDirectory() as tmp:
        old = subprocess.run(["git", "archive", "7bc14af", "tested"], cwd=hhr.ROOT, capture_output=True, check=True).stdout
        tarfile.open(fileobj=io.BytesIO(old)).extractall(tmp, filter="data")
        months = list(d.dates.str[:7].unique())
        jobs = [(tmp + "/tested", name, m) for name in ("catboost", "hmm") for m in months]
        with ProcessPoolExecutor(8) as pool:
            done = list(pool.map(score, jobs))
    s = {name: pd.concat(done[i * len(months):(i + 1) * len(months)]) for i, name in enumerate(("catboost", "hmm"))}
    trades = {"R0 rules only": bm.r0(d), "R1": bm.r1(d), "R2": bm.r2(d), "CatBoost": d.gate & (s["catboost"] > 0), "HMM": d.gate & (s["hmm"] > 0)}

    frozen = pd.read_csv(hhr.ROOT / "expected/sessions.csv", index_col="date")
    assert (frozen.trade_orig == trades["R1"]).all() and (frozen.trade_avg == trades["R2"]).all()
    print("R1 and R2 trades are identical to expected/")
    have = pd.read_parquet(OUT / "panel.parquet", columns=["date"]).date.unique()
    rows = []
    for label, a, b in (("notes window, for the check", ev.START, ev.END), ("all sessions with bars", "2022-01-03", max(have))):
        sel = (d.dates >= a) & (d.dates <= b) & d.ok & d.dates.isin(have)
        rows += [dict(window=label, **hhr.summary(n, d.net, t, sel)) for n, t in trades.items()]
    table = pd.DataFrame(rows)
    for w, g in table.groupby("window", sort=False):
        print(f"\n{w}\n" + g.drop(columns="window").round(3).to_string(index=False))
    table.to_csv(OUT / "baseline.csv", index=False)

    r1, cat = trades["R1"], trades["CatBoost"]
    w = (d.dates >= ev.START) & (d.dates <= ev.END) & d.ok
    print("\nR1 against CatBoost, notes window")
    for name, t in (("both", r1 & cat), ("R1 only", r1 & ~cat), ("CatBoost only", cat & ~r1), ("neither, all sessions", ~r1 & ~cat), ("neither, gated sessions", d.gate & ~r1 & ~cat)):
        print(f"  {name}: {(t & w).sum()} nights, {d.net[t & w].mean():.1f} bp")
