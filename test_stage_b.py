"""Plain-assert checks for stage_b.py. `python test_stage_b.py [trades.parquet] [prices.csv]` (pytest also works).
The real-data check runs only when the parquet exists."""
import sys
from datetime import date
from pathlib import Path
import pandas as pd
from stage_b import chain_at, delta, load_prices, load_trades, payoff, pick_condor, pick_straddle

BASE = Path("/Users/diachykdiachyshyn/Desktop/VIX/data/processed")
TRADES = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "friday_entry_trades.parquet"
PRICES = Path(sys.argv[2]) if len(sys.argv) > 2 else BASE / "deribit/history/btc_delivery_prices.csv"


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
    assert pick_straddle(c.iloc[0:0]) is None


def test_real_data():
    if not TRADES.exists():
        return
    t = load_trades(TRADES)
    fridays = sorted(t["time"].dt.date.unique())
    assert (len(t), len(fridays)) == (394138, 109)
    assert all(d.weekday() == 4 for d in fridays)
    for d in fridays:
        c = chain_at(t, d)
        assert c["delta"].between(-1, 1).all() and (c["iv"] > 0).all()
    return t, fridays


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and name != "test_real_data":
            f()
    out = test_real_data()
    print("OK")
    if out:
        t, fridays = out
        px = load_prices(PRICES) if PRICES.exists() else {}
        for d in (fridays[0], fridays[54], fridays[-2]):
            c, exp = chain_at(t, d), pd.Timestamp(d) + pd.Timedelta(days=7)
            print(d, "spot", round(c["spot"].median()), "expiry", exp.date(), "options", len(c))
            for name, legs in (("straddle", pick_straddle(c)), ("condor", pick_condor(c))):
                s = px.get(exp) if len(px) else None
                print("  ", name, legs and [(l["kind"], l["strike"], l["qty"], round(l["price"])) for l in legs],
                      "" if legs is None or s is None else f"pnl@{s:.0f}: {payoff(legs, s):.0f}")
