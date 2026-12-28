"""Patterns, step 1: ES minute by minute before the entry, and a separate file with the outcomes.   python tested/patterns_1_data.py <ES 1m .csv.zst>

Writes results/patterns/panel.parquet (one row per session and minute, no returns after 15:55) and outcomes.parquet.
Settings: notes/step-16-patterns.md
"""
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working"))
import benchmarks as bm  # noqa: E402
import hhr  # noqa: E402

OUT = hhr.ROOT / "results/patterns"
NORMAL, HALF, N = 15 * 60 + 25, 12 * 60 + 25, 30          # window start in minutes after midnight New York, and its length
ROLL = {"2018-06-08": "ESU8", "2019-06-14": "ESU9", "2020-03-13": "ESH0", "2022-12-09": "ESH3"}   # days before a roll: closing_activity.csv uses this contract, not the one with most volume


def read_bars(path):
    """Outright ES contracts in the two windows, New York time."""
    parts = []
    with subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE) as p:
        for c in pd.read_csv(p.stdout, chunksize=2_000_000, usecols=["ts_event", "open", "high", "low", "close", "volume", "symbol"]):
            c = c[c.symbol.str.fullmatch(r"ES[HMUZ]\d")]
            t = pd.to_datetime(c.ts_event, utc=True).dt.tz_convert("America/New_York")
            m = t.dt.hour * 60 + t.dt.minute
            keep = m.between(NORMAL, NORMAL + N - 1) | m.between(HALF, HALF + N - 1)
            parts.append(c[keep].assign(date=t[keep].dt.strftime("%Y-%m-%d"), clock=m[keep]))
    assert p.returncode == 0, "zstd failed"
    return pd.concat(parts, ignore_index=True)


def build_panel(bars, days):
    """30 rows per session. A session without a full window in one contract is left out, never filled."""
    bars = bars[bars.date.isin(days)]
    assert not bars.duplicated(["date", "clock", "symbol"]).any()
    has_normal = bars.date.isin(bars.date[bars.clock >= NORMAL].unique())
    w = bars[(bars.clock >= NORMAL) == has_normal].copy()
    volume = w.groupby(["date", "symbol"]).volume.sum().reset_index().sort_values("volume").drop_duplicates("date", keep="last").set_index("date").symbol
    volume.update(pd.Series(ROLL))
    w = w[w.symbol == w.date.map(volume)].sort_values(["date", "clock"])
    w = w[w.groupby("date").clock.transform("size") == N]
    w["half_day"] = w.clock < NORMAL
    w["minute"] = w.clock - np.where(w.half_day, HALF, NORMAL)
    w["ret"] = np.log(w.close / w.open)
    w["cum"] = w.groupby("date").ret.cumsum()
    w["vol"] = np.log(w.volume)
    w["press"] = np.sign(w.close - w.open) * w.volume / w.groupby("date").volume.transform("mean")
    w["rv"] = w.ret.abs()
    return w.drop(columns=["ts_event", "clock"]).reset_index(drop=True)


def daily(panel):
    """The columns of closing_activity.csv, rebuilt from the panel."""
    g = panel.groupby("date")
    return pd.DataFrame(dict(vol=g.volume.sum(), pressure=g.press.mean(), ret30=np.log(g.close.last() / g.open.first()),
                             rv30=np.sqrt((panel.ret ** 2).groupby(panel.date).sum())))


def build_outcomes(d):
    e, x = d.e, d.x
    ny = lambda s: pd.to_datetime(s).dt.tz_localize("America/New_York")
    o = pd.DataFrame(dict(entry_time=ny(e.entry_time), exit_0000=ny(e.exit_day), exit_0826=ny(e.exit_day + " 08:26"), contract=e.es,
                          entry=e.entry, price_0000=e.price_0000, price_0826=e.price_0826, fee_bp=e.fee_bp), index=d.dates)
    o["entry_utc"] = o.entry_time.dt.tz_convert("UTC")
    o["friday"] = pd.to_datetime(d.dates).day_of_week == 4
    o["half_day"] = e.entry_time.str[-5:] == "12:56"
    o["rule1"], o["rule2"] = x.SPX_pm.diff().reindex(d.dates) < 0, hhr.volatility_gate(x, d.dates)
    o["gate"], o["score_r1"] = d.gate, bm.score_r1(d)
    o["trade_r1"] = d.gate & (o.score_r1 > 0)
    return o.join(d.t[["r_0000", "r_0826", "r_1001", "gross_bp", "net_bp", "excluded"]])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = bm.load()
    bars = read_bars(sys.argv[1])
    panel, o = build_panel(bars, d.flow.index), build_outcomes(d)
    have = panel.date.unique()
    inside = d.flow.index[d.flow.index <= bars.date.max()]
    print(f"Bars {bars.date.min()} to {bars.date.max()}. Sessions in closing_activity.csv: {len(d.flow)}, after the last bar: {len(d.flow) - len(inside)}")
    print(f"Panel: {len(have)} sessions x {N} minutes, half days {panel[panel.half_day].date.nunique()}, sessions with missing minutes: {len(inside.difference(have))}")

    a, b = daily(panel), d.flow.loc[have]
    print("\nRebuilt against closing_activity.csv (largest difference)")
    gap = (a - b).abs().max()
    print(gap.to_string())
    assert (gap / b.abs().max() < 1e-9).all(), "the panel does not match closing_activity.csv"
    own = d.x.es.reindex(have).dropna()
    other = own[own != panel.groupby("date").symbol.first()[own.index]]
    print("Contract differs from model_inputs.csv on:", other.index.tolist() or "no session")

    print("\nTimes and outcomes")
    print("entry clock (day of week 0 = Monday, clock):", o.groupby([o.entry_time.dt.day_of_week, o.entry_time.dt.strftime("%H:%M")]).size().to_dict())
    fri = o[o.friday]
    print("Friday signals entered on Sunday:", (fri.entry_time.dt.day_of_week == 6).sum(), "of", len(fri), "| the others are half days or have a holiday Monday:",
          bool(((fri.half_day) | ((fri.exit_0000.dt.normalize().dt.tz_localize(None) - pd.to_datetime(fri.index)).dt.days != 3))[fri.entry_time.dt.day_of_week != 6].all()))
    assert o.index.is_unique and (o.entry_time < o.exit_0000).all() and (o.exit_0000 < o.exit_0826).all()
    cost = o.gross_bp - o.net_bp
    assert np.allclose((cost - o.fee_bp - 1250 / o.entry).dropna(), 0)
    print(f"cost per trade: fee_bp {o.fee_bp.mean():.2f} + extra tick {(1250 / o.entry).mean():.2f} = {cost.mean():.2f} bp, counted once")
    use = o.loc[o.index.isin(have)]
    print(f"usable sessions with outcomes {(use.excluded == '').sum()}, passing rules 1 and 2: {use.gate.sum()}, R1 trades: {use.trade_r1.sum()}")
    OUT.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT / "panel.parquet", index=False)
    o.to_parquet(OUT / "outcomes.parquet")
    print("\nDATA GATE: OK")
