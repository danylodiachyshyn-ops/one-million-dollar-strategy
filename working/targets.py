"""Exact payoff of the HHR trade, per session, from the actual execution prices.

Buy at `entry`, sell half at 00:00 and half at 08:26. All returns are in bp of the entry price.
    gross_bp = half of the 00:00 return + half of the 08:26 return
    net_bp   = gross_bp - 0.25 index point on the half sold at 00:00 (extra tick) - fee_bp
The net formula is the one `hhr.py` has always used, so net_bp equals the benchmark's net_bp.
Secondary targets: r_0000, r_0826 (one exit each) and r_1001 (the old model label, from the actual entry).
"""
import pandas as pd

EXTRA_TICK = 0.25   # index points, charged on the half sold at 00:00


def execution_targets(e, x):
    """e = execution.csv, x = model_inputs.csv (for exit1, the price at 10:01 next session)."""
    ret = lambda p: 1e4 * (p / e.entry - 1)
    out = pd.DataFrame(index=e.index)
    out["r_0000"], out["r_0826"], out["r_1001"] = ret(e.price_0000), ret(e.price_0826), ret(x.exit1.reindex(e.index))
    out["gross_bp"] = 0.5 * out.r_0000 + 0.5 * out.r_0826
    out["net_bp"] = out.gross_bp - 1e4 * 0.5 * EXTRA_TICK / e.entry - e.fee_bp
    out["hold_days"] = (pd.to_datetime(e.exit_day) - pd.to_datetime(e.index)).dt.days
    out["excluded"] = e[["entry", "price_0000", "price_0826"]].isna().any(axis=1).map({True: "missing price", False: ""})
    return out
