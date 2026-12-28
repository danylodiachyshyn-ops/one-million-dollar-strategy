"""Forecast ledger: one row per (session, model). Every model writes its forecasts here, nothing else is shared.

    python working/ledger.py        builds results/ledger.csv for R1, R2, R3a, R3b and checks it

Columns
  date          signal session
  model         R1, R2, R3a, R3b, later B2 (CatBoost) ...
  label         what the model was trained to predict: "move_1001" (ES 15:56 -> 10:01, scaled) or "exec_net" (the exact trade, scaled)
  score         the model output, in units of the scaled label (the average of the nine settings for R2 and R3b)
  scale         past spread used to scale the label (exec_net only), known on the signal date
  expected_bp   score * scale: expected net return of the trade in bp (exec_net only, empty for move_1001)
  train_cutoff  first day of the month: the model was fitted on nights finished before this day
"""
import pandas as pd

COLUMNS = ["date", "model", "label", "score", "scale", "expected_bp", "train_cutoff"]


def rows(model, label, score, scale=None):
    score = score.dropna()
    out = pd.DataFrame({"date": score.index, "model": model, "label": label, "score": score.values})
    out["scale"] = scale.reindex(score.index).values if scale is not None else float("nan")
    out["expected_bp"] = out.score * out.scale
    out["train_cutoff"] = out.date.str[:7] + "-01"
    return out[COLUMNS]


def check(ledger):
    """Raise if the ledger breaks a rule."""
    assert list(ledger.columns) == COLUMNS, "unexpected columns"
    assert not ledger.duplicated(["date", "model"]).any(), "two rows for one date and model"
    assert (ledger.train_cutoff <= ledger.date).all(), "a fit date after the signal date"
    assert ledger.score.notna().all(), "empty score"
    assert (ledger.date.str[:7] + "-01" == ledger.train_cutoff).all(), "refit is not at the start of the month"
    ex = ledger.label == "exec_net"
    assert ledger.loc[ex, "scale"].notna().all() and ledger.loc[~ex, ["scale", "expected_bp"]].isna().all().all()
    return ledger


def trades(ledger, model, gate):
    """Trade yes/no per session from the ledger: gate and score > 0 (the current HHR rule)."""
    s = ledger[ledger.model == model].set_index("date").score
    return gate & (s.reindex(gate.index) > 0)


def build(d):
    import benchmarks as bm
    import hhr
    scale = hhr.past_spread(d.net)
    return check(pd.concat([rows("R1", "move_1001", bm.score_r1(d)), rows("R2", "move_1001", bm.score_r2(d)),
                            rows("R3a", "exec_net", bm.score_r3a(d), scale), rows("R3b", "exec_net", bm.score_r3b(d), scale)],
                           ignore_index=True))


if __name__ == "__main__":
    import benchmarks as bm
    import hhr
    d = bm.load()
    L = build(d)
    (hhr.ROOT / "results").mkdir(exist_ok=True)
    L.to_csv(hhr.ROOT / "results/ledger.csv", index=False)
    print(L.groupby("model").agg(rows=("score", "size"), first=("date", "min"), last=("date", "max")).to_string())
    print("\nexpected_bp on gated nights (exec_net models):")
    g = L[L.label == "exec_net"].assign(gated=lambda t: t.date.map(d.gate)).query("gated")
    print(g.groupby("model").expected_bp.describe().round(2).to_string())
