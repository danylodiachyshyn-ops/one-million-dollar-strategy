"""Plain-assert checks for stage_b.py. `python test_stage_b.py [trades.parquet] [prices.csv]` (pytest also works).
Data folder: env STAGE_B_DATA (default ./data). The real-data check is skipped, and says so, when the parquet is missing."""
import os
import sys
from datetime import date
from pathlib import Path
from unittest import SkipTest
import pandas as pd
from stage_b import chain_at, delta, load_prices, load_trades, payoff, pick_condor, pick_straddle

BASE = Path(os.environ.get("STAGE_B_DATA", "data"))   # folder holding the two data files
TRADES = BASE / "friday_entry_trades.parquet"
PRICES = BASE / "deribit/history/btc_delivery_prices.csv"


def fake_chain():
    # strike, kind, mark_usd, delta: spot 100000
    rows = [(k, c, m, d) for k, c, m, d in [
        (90000, "C", 11000, .85), (100000, "C", 2000, .50), (105000, "C", 1200, .38), (110000, "C", 500, .25), (120000, "C", 100, .10),
        (80000, "P", 80, -.10), (90000, "P", 400, -.25), (95000, "P", 900, -.35), (100000, "P", 1800, -.50)]]
    return pd.DataFrame(rows, columns=["strike", "kind", "mark_usd", "delta"]).assign(spot=100000.0, iv=60.0, n=3)


def test_delta():
    assert abs(delta("C", 100, 100, 60, 7 / 365) - 0.5) < .02
    assert abs(delta("C", 100, 90, 60, .02) - delta("P", 100, 90, 60, .02) - 1) < 1e-12   # put-call parity of deltas


def test_payoff_straddle():   # 2000 + 1800 collected less 2 x 7 slip, put finishes 3000 in the money
    legs = pick_straddle(fake_chain())
    assert [(l["kind"], l["strike"], l["qty"], l["price"]) for l in legs] == [("C", 100000, -1, 1993), ("P", 100000, -1, 1793)]
    assert payoff(legs, 97000) == 786


def test_payoff_condor():     # max loss = 10,000 wing - 692 net credit
    legs = pick_condor(fake_chain())
    assert sorted((l["kind"], l["strike"], l["qty"]) for l in legs) == [("C", 110000, -1), ("C", 120000, 1), ("P", 80000, 1), ("P", 90000, -1)]
    assert payoff(legs, 125000) == payoff(legs, 1000) == -9308
    assert payoff(legs, 100000) == 692


def test_skip_when_missing():
    c = fake_chain()
    assert pick_straddle(c[~((c.strike == 100000) & (c.kind == "P"))]) is None
    assert pick_condor(c[c.kind == "C"]) is None
    assert pick_condor(c[c.strike != 120000]) is None   # nearest long call is 0.38 delta: too far from 0.10, so skip
    assert pick_straddle(c.iloc[0:0]) is None


def test_chain_at():
    def row(name, ts, mark, iv=60.0, block=False, combo=False):
        return dict(instrument_name=name, timestamp=pd.Timestamp(ts, tz="UTC").value // 10**6, mark_price=mark, iv=iv,
                    index_price=100000.0, is_block=block, is_combo=combo)
    good = "BTC-29NOV24-99000-C"
    t = pd.DataFrame([
        row(good, "2024-11-22 08:30", .02), row(good, "2024-11-22 11:59", .04),            # kept, median .03
        row(good, "2024-11-22 07:59", .50), row(good, "2024-11-22 12:00", .50),            # outside the window
        row(good, "2024-11-22 09:00", .50, block=True), row(good, "2024-11-22 09:00", .50, combo=True),
        row(good, "2024-11-22 09:00", .50, iv=0.0), row("BTC-6DEC24-99000-C", "2024-11-22 09:00", .50)])   # bad iv, wrong expiry
    t["time"] = pd.to_datetime(t["timestamp"], unit="ms", utc=True)
    c = chain_at(t, date(2024, 11, 22))
    assert len(c) == 1 and c.loc[0, "n"] == 2 and abs(c.loc[0, "mark_usd"] - 3000) < 1e-6 and c.loc[0, "strike"] == 99000


def real_data():
    if not TRADES.exists():
        raise SkipTest(f"{TRADES} not found")
    t = load_trades(TRADES)
    fridays = sorted(t["time"].dt.date.unique())
    assert (len(t), len(fridays)) == (394138, 109)   # the data version the plan was written for
    assert all(d.weekday() == 4 for d in fridays)
    for d in fridays:
        c = chain_at(t, d)
        assert c["delta"].between(-1, 1).all() and (c["iv"] > 0).all()
    return t, fridays


def test_real_data():
    real_data()


if __name__ == "__main__":
    # argv is read only here, so pytest's own arguments never become paths
    TRADES, PRICES = (Path(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (TRADES, PRICES)
    for name, f in list(globals().items()):
        if name.startswith("test_") and name != "test_real_data":
            f()
    print("OK")
    try:
        t, fridays = real_data()
    except SkipTest as e:
        sys.exit(f"SKIPPED real-data check: {e}")
    if not PRICES.exists():
        print(f"no delivery prices at {PRICES}: payoffs not shown")
    px = load_prices(PRICES) if PRICES.exists() else {}
    for d in (fridays[0], fridays[54], fridays[-2]):
        c, exp = chain_at(t, d), pd.Timestamp(d) + pd.Timedelta(days=7)
        print(d, "spot", round(c["spot"].median()), "expiry", exp.date(), "options", len(c))
        for name, legs in (("straddle", pick_straddle(c)), ("condor", pick_condor(c))):
            s = px.get(exp) if len(px) else None
            print("  ", name, legs and [(l["kind"], l["strike"], l["qty"], round(l["price"])) for l in legs],
                  "" if legs is None or s is None else f"pnl@{s:.0f}: {payoff(legs, s):.0f}")
