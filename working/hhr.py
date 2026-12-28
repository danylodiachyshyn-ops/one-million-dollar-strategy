"""HHR: ES overnight rebound after a nervous fall. Python 3.9+, numpy, pandas.

    python working/hhr.py            run the model, write results/, compare with expected/

Rule: buy ES at 15:56 New York (Friday signals: Sunday 18:06), sell half at 00:00 and half at 08:26, if
  1. the S&P 500 at 15:50 is below its 15:50 level of the previous session,
  2. VIX9D at 15:50 is at or above the 40th percentile of its own past, and
  3. the HHR score is above zero.
"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from targets import execution_targets

ROOT = Path(__file__).resolve().parent.parent
RIDGE = 0.25                 # ridge penalty per training row
TRAIN_START = "2021-05-24"   # first training session
SPLIT = "2026-11-11"         # last session of the main test period; later sessions are the small after-build sample
# (standardisation window in days, horizon of the COR3M change in days)
ORIGINAL = [(126, 5)]
AVERAGED = list(itertools.product((63, 126, 252), (3, 5, 10)))   # nine settings, scores averaged


def zscore(s, window):
    """Standardise with past values only; a missing value becomes 0 (neutral)."""
    past = s.shift(1).rolling(window, min_periods=42)
    return ((s - past.mean()) / past.std().replace(0, np.nan)).clip(-3, 3).fillna(0.0)


def features(x, flow, window, horizon):
    """44 inputs known at 15:50-15:55. Suffix _pm = 15:50 value, no suffix = 09:55 value of the same day."""
    z = lambda s: zscore(s, window)
    pm = lambda name: x[name + "_pm"]
    move = lambda name: np.log(pm(name) / x[name])
    v, w, c = pm("VIX"), pm("VVIX"), pm("COR3M")
    p1, p2, p3 = x.prior1, x.prior2, x.prior3            # previous-day settlements of the first three VX futures
    slope = (p2 / p1 - 1) * 30 / (x.dte2 - x.dte1)
    raw = pd.DataFrame(dict(
        # V: fear level and speed
        V_level=np.log(v), V_fast=np.log(v).diff(), V_week=np.log(v).diff(5),
        V_front=pm("VIX9D") / v, V_term=v / pm("VIX3M"), V_move=move("VIX"),
        # W: volatility of the VIX
        W_level=np.log(w), W_fast=np.log(w).diff(), W_week=np.log(w).diff(5), WV_ratio=np.log(w / v), W_move=move("VVIX"),
        # C: implied correlation
        C_level=c, C_fast=c.diff(), C_week=c.diff(5), C_move=c - x.COR3M, C_front=pm("COR1M") - c, C_long=pm("COR1Y") - c,
        C_skew=pm("COR70D") - pm("COR30D"), C_near=pm("COR1M").diff(), C_shape=2 * pm("COR9M") - pm("COR6M") - pm("COR1Y"),
        # T: VX futures curve
        T_slope=slope, T_bend=slope - 30 * (p3 / p2 - 1) / (x.dte3 - x.dte2), T_change=slope.diff(5), TV_basis=p1 / v - 1,
        # H: concentration of the S&P 500 (weights of the previous day)
        H_top=x.top10, H_hhi=x.hhi, H_change=x.top10.diff(21), H_fast=x.hhi.diff(5)))
    u = raw.apply(z)
    u["V_term0"] = np.tanh(10 * (v / pm("VIX3M") - 1))
    u["T_slope0"] = np.tanh(12 * slope)
    u["VW_split"] = (u.W_level - u.V_level) / 2
    u["VC_split"] = (u.C_level - u.V_level) / 2
    u["VH_shock"] = u.H_hhi * u.V_fast
    u["HC_disp"] = u.H_top * z(c.diff(horizon))          # concentration x change in implied correlation
    u["CT_stress"] = u.C_level * u.T_slope
    u["VW_link"] = u.W_move * u.V_move
    u["WC_confirm"] = u.W_fast * u.C_fast
    u["VC_gap"] = (u.V_week - u.C_week) / 2
    u["WT_term"] = u.W_week * u.T_slope
    u["CH_index"] = z(np.sqrt(x.hhi + (1 - x.hhi) * c / 100))
    # P: ES in the last 30 minutes, 15:25-15:54
    activity = pd.DataFrame(dict(P_vol=np.log(flow.vol), P_pressure=flow.pressure, P_ret=flow.ret30,
                                 P_rv=np.log(flow.rv30.clip(lower=1e-8)))).apply(z)
    return u.clip(-3, 3).join(activity)


def fit_predict(train, y, test):
    """Ridge regression with a free intercept and two hinges in closing pressure."""
    lo, hi = train.P_pressure.quantile([0.25, 0.75])
    design = lambda f: np.column_stack([np.ones(len(f)), f.values, (lo - f.P_pressure).clip(lower=0), (f.P_pressure - hi).clip(lower=0)])
    A = design(train)
    penalty = np.eye(A.shape[1]) * RIDGE * len(A)
    penalty[0, 0] = 0
    return design(test) @ np.linalg.solve(A.T @ A + penalty, A.T @ y.values)


def past_spread(move):
    """Std of the 42 most recent returns known on each session (values up to 2 sessions ago)."""
    return move.shift(2).rolling(42, min_periods=21).std()


def scaled(move):
    """Divide a return series by the spread of its own past; clip at +-4."""
    return (move / past_spread(move)).clip(-4, 4)


def default_label(x):
    """The original label: ES 15:56 -> 10:01 next session, in dollars, scaled."""
    return scaled(50 * (x.exit1 - x.pm1))


def walk_forward(x, flow, dates, settings, skip, y=None, model=fit_predict, min_train=20):
    """Refit every month on finished nights only; average the scores of all settings.

    skip: number of most recent finished nights left out of each fit (averaged version 0, original version 4).
    y: label per session, indexed like x (default: the original 10:01 label). A missing label drops that night from the fit.
    model(train_features, train_label, test_features) -> one score per test row (default: the ridge in fit_predict).
    min_train: a month with fewer usable training nights gets no score (NaN, so no trade) instead of a fit.
    """
    y = default_label(x) if y is None else y.reindex(x.index)
    complete = y.rolling(skip + 1).sum().shift(-skip).notna()
    month = dates.str[:7]
    members = []
    for window, horizon in settings:
        F = features(x, flow, window, horizon)
        parts = []
        for m in month.unique():
            train = x.index[(x.index >= TRAIN_START) & (x.exit.shift(-skip) < m + "-01") & complete]
            test = dates[month == m]
            score = model(F.loc[train], y[train], F.loc[test]) if len(train) >= min_train else np.nan
            parts.append(pd.Series(score, test))
        members.append(pd.concat(parts))
    return pd.concat(members, axis=1).mean(axis=1)


def volatility_gate(x, dates):
    """VIX9D at 15:50 >= 40th percentile of its past, updated monthly."""
    limit = {m: x.VIX9D_pm[x.exit.shift(-3) < m + "-01"].quantile(0.4) for m in dates.str[:7].unique()}
    return x.VIX9D_pm.reindex(dates) >= pd.Series(dates.str[:7], dates).map(limit)


def summary(name, net, trade, sel):
    r = (net * trade)[sel].fillna(0) / 1e4
    t = net[sel & trade]
    eq = (1 + r).cumprod()
    return dict(strategy=name, trades=len(t), mean_bp=t.mean(), win_rate=(t > 0).mean(), total_return=eq.iloc[-1] - 1,
                sharpe=r.mean() / r.std() * 252 ** 0.5, max_drawdown=(eq / eq.cummax().clip(lower=1) - 1).min())


def half_years(net, rules, ok):
    """Mean bp per trade, trade count and Sharpe for each half-year, one column group per rule."""
    d = net.index[ok]
    half = pd.Series(d.str[:4] + "H" + np.where(d.str[5:7].astype(int) > 6, "2", "1"), d)
    cols = {}
    for name, t in rules.items():
        r = (net * t)[ok] / 1e4
        g, t = r.groupby(half), t[ok]
        cols[name + " bp"] = net[ok][t].groupby(half[t]).mean()
        cols[name + " trades"] = t.groupby(half).sum()
        cols[name + " sharpe"] = g.mean() / g.std() * 252 ** 0.5
    return pd.DataFrame(cols)


def main():
    x = pd.read_csv(ROOT / "data/model_inputs.csv", index_col="date")
    flow = pd.read_csv(ROOT / "data/closing_activity.csv", index_col="date")
    e = pd.read_csv(ROOT / "data/execution.csv", index_col="date")
    ok = e[["entry", "price_0000", "price_0826"]].notna().all(axis=1)
    dates = e.index
    net = execution_targets(e, x).net_bp   # half out at 00:00 with one extra tick of cost, half at 08:26, minus fee_bp
    down = x.SPX_pm.diff().reindex(dates) < 0
    gate = down & volatility_gate(x, dates) & ok
    out = pd.DataFrame(dict(gate=gate, score_avg=walk_forward(x, flow, dates, AVERAGED, 0), score_orig=walk_forward(x, flow, dates, ORIGINAL, 4), net_bp=net))
    out["trade_avg"] = gate & (out.score_avg > 0)
    out["trade_orig"] = gate & (out.score_orig > 0)
    rules = {"no model (rule 1+2)": gate, "averaged HHR (use this)": out.trade_avg, "original HHR": out.trade_orig}
    periods = {f"2022-01-03..{SPLIT}": dates <= SPLIT, f"after {SPLIT} (after the model was built)": dates > SPLIT}
    table = pd.DataFrame([dict(period=p, **summary(n, net, t, k & ok)) for p, k in periods.items() for n, t in rules.items()])
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results/sessions.csv")
    e.join(out)[out.trade_avg].to_csv(ROOT / "results/trades_averaged.csv")
    table.to_csv(ROOT / "results/summary.csv", index=False)
    half_years(net, rules, ok).to_csv(ROOT / "results/half_years.csv")
    show = table.copy()
    for c in ("win_rate", "total_return", "max_drawdown"):
        show[c] = (100 * show[c]).round(1).astype(str) + "%"
    show[["mean_bp"]] = show[["mean_bp"]].round(1)
    show["sharpe"] = show.sharpe.round(2)
    for p, g in show.groupby("period", sort=False):
        print("\n" + p)
        print(g.drop(columns="period").to_string(index=False))
    reference = ROOT / "expected/sessions.csv"
    if not reference.exists():
        print("\nNo expected/sessions.csv found: nothing to compare with.")
    else:
        r = pd.read_csv(reference, index_col="date")
        same = (r.trade_avg == out.trade_avg).all() and (r.trade_orig == out.trade_orig).all()
        gap = max((r[c] - out[c]).abs().max() for c in ("score_avg", "score_orig", "net_bp"))
        print("\nCheck against expected/:", "OK, identical trades" if same and gap < 1e-6 else "DIFFERENT", f"(largest difference {gap:.1e})")


if __name__ == "__main__":
    main()
