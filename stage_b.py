"""Stage B of the short-volatility test plan: Friday option chain, straddle and iron condor legs, expiry payoff.
Python 3.9+, pandas.

    python test_stage_b.py [friday_entry_trades.parquet] [btc_delivery_prices.csv]   checks, then legs for 3 Fridays
"""
from math import erf, log, sqrt
import pandas as pd

SLIP = 7.0                      # USD per option: sold at mark - SLIP, bought at mark + SLIP (stress test: 14)
DELTA_TOL = 0.03                # a condor leg further than this from its target delta skips the week
YEAR_MS = 365 * 86_400_000      # Bitcoin trades every day, so 365


def load_trades(path):
    """Friday-window trades with a UTC `time` column."""
    t = pd.read_parquet(path)
    t["time"] = pd.to_datetime(t["timestamp"], unit="ms", utc=True)
    return t


def load_prices(path):
    """Delivery (expiry) price in USD, indexed by expiry date."""
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")["delivery_price"]


def _tag(d):
    return f"{d.day}{d.strftime('%b').upper()}{d:%y}"       # Deribit style: 9DEC24, 29NOV24


def _cdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def delta(kind, spot, strike, iv, years):
    """Black-Scholes delta, zero rates. `iv` in percent as in the files. Call 0..1, put -1..0."""
    sig = iv / 100 * sqrt(years)
    d1 = (log(spot / strike) + 0.5 * sig * sig) / sig
    return _cdf(d1) - (kind == "P")


def chain_at(trades, friday):
    """Options expiring the next Friday, one row per option traded in the 08:00-12:00 UTC window on `friday`.
    Columns: kind, strike, mark_usd (median mark in USD), iv (median, %), spot (median index), delta, n."""
    start = pd.Timestamp(friday, tz="UTC") + pd.Timedelta(hours=8)
    expiry = start + pd.Timedelta(days=7)
    t = trades[(trades["time"] >= start) & (trades["time"] < start + pd.Timedelta(hours=4))]
    t = t[(t["iv"] > 0) & ~t["is_block"] & ~t["is_combo"]]
    t = t[t["instrument_name"].str.startswith(f"BTC-{_tag(expiry)}-")]
    if t.empty:
        return t.iloc[0:0]
    t = t.assign(usd=t["mark_price"] * t["index_price"])
    g = t.groupby("instrument_name").agg(usd=("usd", "median"), iv=("iv", "median"), spot=("index_price", "median"),
                                          ts=("timestamp", "median"), n=("timestamp", "size"))
    parts = g.index.str.split("-")
    g["strike"] = [float(p[2]) for p in parts]
    g["kind"] = [p[3] for p in parts]
    years = (expiry.value // 1_000_000 - g["ts"]) / YEAR_MS
    g["delta"] = [delta(k, s, x, v, y) for k, s, x, v, y in zip(g["kind"], g["spot"], g["strike"], g["iv"], years)]
    return g.rename(columns={"usd": "mark_usd"}).drop(columns="ts").reset_index(drop=True)


def _leg(row, qty, slip):
    """qty -1 = sold, +1 = bought; price is what we get or pay per option in USD."""
    return {"kind": row["kind"], "strike": float(row["strike"]), "qty": qty, "price": float(row["mark_usd"]) + qty * slip}


def _near(c, kind, target):
    """Row of `kind` whose |delta| is closest to `target`, or None if none is within DELTA_TOL."""
    c = c[c["kind"] == kind]
    gap = (c["delta"].abs() - target).abs()
    return None if c.empty or gap.min() > DELTA_TOL else c.loc[gap.idxmin()]


def pick_straddle(chain, slip=SLIP):
    """Sell the call and put at the strike nearest the spot. None if that strike lacks either side (skip the week)."""
    if chain.empty:
        return None
    k = chain.loc[(chain["strike"] - chain["spot"].median()).abs().idxmin(), "strike"]
    both = chain[chain["strike"] == k]
    if set(both["kind"]) != {"C", "P"}:
        return None
    return [_leg(r, -1, slip) for _, r in both.iterrows()]


def pick_condor(chain, slip=SLIP):
    """Sell call and put near 0.25 delta, buy call and put near 0.10. None if a leg is missing, off target by more than DELTA_TOL, or the strikes do not nest."""
    sc, lc, sp, lp = _near(chain, "C", .25), _near(chain, "C", .10), _near(chain, "P", .25), _near(chain, "P", .10)
    if any(r is None for r in (sc, lc, sp, lp)) or not (lp["strike"] < sp["strike"] < sc["strike"] < lc["strike"]):
        return None
    return [_leg(sc, -1, slip), _leg(sp, -1, slip), _leg(lc, 1, slip), _leg(lp, 1, slip)]


def payoff(legs, price):
    """USD profit at expiry per 1 BTC of each leg, before fees: sum(qty * (intrinsic - price paid))."""
    return sum(l["qty"] * (max(price - l["strike"], 0) if l["kind"] == "C" else max(l["strike"] - price, 0)) - l["qty"] * l["price"]
               for l in legs)
