"""R0 (rules 1 and 2, no model) on 2012-2021 from free data. Rules and pass mark: notes/step-14-history-test.md

    python tested/experiment_history.py check     2022-2026, against our own data
    python tested/experiment_history.py run       2012-2021
Needs data/history/ (python working/fetch_history.py).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working"))
import benchmarks as bm  # noqa: E402
import evaluation as ev  # noqa: E402
import hhr  # noqa: E402

H = hhr.ROOT / "data/history"
COST_POINTS = 0.125 + 0.4646        # extra tick on half the position + the fee of early 2022, in index points per round trip
MIN = pd.Timedelta(minutes=1)


def file_clock(ts):
    """New York time -> clock of the price file. Until 2018 they are the same. From 2019 the file is London time minus 5 hours, so it
    runs one hour behind New York in the weeks when only one side is on summer time (the 9:30 opening jump shows at 8:30)."""
    known = ts.dropna()
    london = known.dt.tz_localize("America/New_York").dt.tz_convert("Europe/London").dt.tz_localize(None) - pd.Timedelta("5h")
    return known.where(known < "2019-01-01", london).reindex(ts.index)


def price_at(bars, ts, stale=15):
    """Open of the first bar within 5 minutes; if there is none, the last close of the `stale` minutes before."""
    t, o, c = bars.time.values, bars.open.values, bars.close.values
    ts = file_clock(ts)
    ts, known = ts.fillna(pd.Timestamp("1990-01-01")).values, ts.notna().values
    i = np.searchsorted(t, ts)
    nxt, prv = np.minimum(i, len(t) - 1), np.maximum(i - 1, 0)
    soon = (i < len(t)) & (t[nxt] - ts <= np.timedelta64(5, "m"))
    recent = (i > 0) & (ts - t[prv] <= np.timedelta64(stale, "m"))
    return np.where(known & soon, o[nxt], np.where(known & recent, c[prv], np.nan))


def sessions(bars, vix, exit_stale=15):
    """One row per trading day (a day with a VIX close), with rules, prices and returns. Same calendar rules as data/execution.csv."""
    vix = vix.dropna()
    vix = vix[(vix.index < "2022-01-01") | vix.index.isin(pd.to_datetime(pd.read_csv(hhr.ROOT / "data/model_inputs.csv").date))]   # later VIX has values on holidays
    d = pd.DataFrame({"vix_prev": vix.shift(1)})
    day = d.index.to_series()
    d["exit"] = day.shift(-1)
    hold = (d.exit - day).dt.days
    tg = (day.dt.month == 11) & (day.dt.day_of_week == 4) & day.dt.day.between(23, 29)              # day after Thanksgiving
    half = tg | day.dt.strftime("%m-%d").isin(["07-03", "12-24"])
    sunday = (day.dt.day_of_week == 4) & (hold == 3)
    close = day + np.where(half, 12 * 60 + 55, 15 * 60 + 55) * MIN
    entry = (close + MIN).where(~sunday, day + pd.Timedelta("2D18h6min"))

    d["close"] = close
    d["spx"], d["entry"] = price_at(bars, close), price_at(bars, entry)
    d["p0"], d["p8"] = price_at(bars, d.exit, exit_stale), price_at(bars, d.exit + 506 * MIN, exit_stale)
    d["gross"] = 1e4 * ((d.p0 + d.p8) / 2 / d.entry - 1)
    d["net"] = d.gross - 1e4 * COST_POINTS / d.entry
    limit = {}
    month = day.dt.strftime("%Y-%m")
    for m in month.unique():
        limit[m] = d.vix_prev[d.exit.shift(-3) < m + "-01"].quantile(0.4)
    d["gate"] = (d.spx.diff() < 0) & (d.vix_prev >= month.map(limit))
    d["ok"] = d[["net", "spx"]].notna().all(axis=1) & d.spx.shift(1).notna()
    d.index = d.index.strftime("%Y-%m-%d")
    return d


def load():
    return sessions(pd.read_parquet(H / "spx_1m.parquet"), pd.read_csv(H / "VIXCLS.csv", index_col=0, parse_dates=True).iloc[:, 0])


def interval(a, b=None, draws=ev.DRAWS):
    """Mean of a over its nights (minus the mean of b over its nights), 5% and 95% from a block bootstrap. NaN = not in the group."""
    n = len(a)
    idx = (np.random.default_rng(0).integers(0, n - ev.BLOCK + 1, (draws, -(-n // ev.BLOCK)))[:, :, None] + np.arange(ev.BLOCK)).reshape(draws, -1)[:, :n]
    f = lambda v: np.nanmean(v.values[idx], axis=1)
    out = f(a) - (f(b) if b is not None else 0)
    return a.mean() - (b.mean() if b is not None else 0), *np.percentile(out, [5, 95])


def report(d, value="net"):
    v, g = d[value], d.gate
    r = (v * g)
    eq = (1 + r / 1e4).cumprod()
    return dict(nights=len(d), trades=int(g.sum()), mean_bp=v[g].mean(), median=v[g].median(), win=(v[g] > 0).mean(), sharpe=ev.sharpe(r),
                max_dd=(eq / eq.cummax().clip(lower=1) - 1).min(), other_nights_bp=v[~g].mean())


if __name__ == "__main__":
    d = load()
    if sys.argv[1:] == ["check"]:
        own = bm.load()
        d = d[(d.index >= "2022-01-01") & (d.index < own.dates[-1])]
        both = d.index[d.ok].intersection(own.dates[own.ok])
        print("sessions", len(d), "usable", d.ok.sum(), "| in our data", ((own.dates >= "2022") & (own.dates < own.dates[-1])).sum(), "| both", len(both))
        a, b = d.loc[both], own.net[both]
        print("net return: corr %.4f, mean difference %.2f bp, median |difference| %.2f" % (a.net.corr(b), (a.net - b).mean(), (a.net - b).abs().median()))
        g = own.gate[both]
        print("gate agreement %.3f | trades %d vs %d | mean bp %.1f vs %.1f" % ((a.gate == g).mean(), a.gate.sum(), g.sum(), a.net[a.gate].mean(), b[g].mean()))
        fee = own.e.fee_bp * own.e.entry / 1e4
        print("fee in points by year:", fee.groupby(own.dates.str[:4]).agg(["min", "max"]).round(4).to_dict("index"))
    elif sys.argv[1:] == ["run"]:
        pd.set_option("display.width", 200)
        full = d[(d.index >= "2012-01-01") & (d.index <= "2021-12-31")]
        d = full[full.ok]
        print("sessions", len(full), "left out for missing prices", (~full.ok).sum(), full[~full.ok].groupby(full.index[~full.ok].str[:4]).size().to_dict())
        periods = {"2012-2021": d} | {f"{a}-{b}": d[(d.index.str[:4] >= a) & (d.index.str[:4] <= b)] for a, b in (("2012", "2016"), ("2017", "2021"))}
        years = {y: d[d.index.str[:4] == y] for y in sorted(set(d.index.str[:4]))}
        print(pd.DataFrame({k: report(v) for k, v in (periods | years).items()}).T.round(3).to_string())
        print("before costs, 2012-2021:", {k: round(float(x), 3) for k, x in report(d, "gross").items()})
        for name, v in (("after costs", d.net), ("before costs", d.gross)):
            print(name, "mean bp per trade: %.2f (%.2f to %.2f)" % interval(v.where(d.gate)), "| minus other nights: %.2f (%.2f to %.2f)" % interval(v.where(d.gate), v.where(~d.gate)))
    else:
        sys.exit(__doc__)
