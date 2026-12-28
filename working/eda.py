"""EDA for the HHR data. Prints plain text an LLM (or a person) can read in one pass, and saves it to results/eda.md.

    python working/eda.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILES = ["model_inputs", "closing_activity", "execution"]
out = []


def say(*a):
    out.append(" ".join(str(i) for i in a))


def table(df, digits=3):
    return df.round(digits).to_string()


data = {n: pd.read_csv(ROOT / f"data/{n}.csv", index_col="date") for n in FILES}
x, flow, e = (data[n] for n in FILES)

say("# EDA: HHR data\n")
say("One row per trading session, index = `date` (text, YYYY-MM-DD). Columns are explained in README.md.\n")

say("## 1. Files")
for n, d in data.items():
    say(f"- {n}.csv: {len(d)} rows x {d.shape[1]} columns, {d.index[0]} to {d.index[-1]}, "
        f"duplicate dates {d.index.duplicated().sum()}, sorted {d.index.is_monotonic_increasing}")
say(f"- dates in execution but not in model_inputs: {len(e.index.difference(x.index))}; "
    f"in model_inputs but not in closing_activity: {len(x.index.difference(flow.index))}")

say("\n## 2. Missing values (only columns with any)")
for n, d in data.items():
    m = d.isna().sum()
    m = m[m > 0]
    if len(m):
        say(f"{n}:", ", ".join(f"{c}={v} (first valid {d[c].first_valid_index()})" for c, v in m.items()))
    else:
        say(f"{n}: none")

say("\n## 3. Number columns: mean, std, min, median, max")
for n, d in data.items():
    s = d.select_dtypes("number").describe().T[["mean", "std", "min", "50%", "max"]]
    say(f"\n### {n}\n```\n{table(s)}\n```")

say("\n## 4. Text columns")
for n, d in data.items():
    for c in d.select_dtypes(exclude="number"):
        if d[c].nunique() == len(d):
            continue  # one value per row (dates): nothing to count
        v = d[c].value_counts()
        say(f"- {n}.{c}: {len(v)} distinct; top: " + ", ".join(f"{k}={c_}" for k, c_ in v.head(5).items()))

say("\n## 5. Checks that matter for the model")
fri = e.entry_time.str[:10] != e.index
say(f"- execution rows where entry date differs from signal date (Friday signals entered on Sunday): {fri.sum()}")
say(f"- execution rows missing an exit price: {e[['price_0000', 'price_0826']].isna().any(axis=1).sum()} "
    f"({', '.join(e.index[e[['price_0000', 'price_0826']].isna().any(axis=1)])})")
say(f"- entry differs from model_inputs.pm1 on {(e.entry - x.pm1.reindex(e.index)).abs().gt(0.01).sum()} rows (expected: the Fridays)")
say(f"- fee_bp: mean {e.fee_bp.mean():.2f}, min {e.fee_bp.min():.2f}, max {e.fee_bp.max():.2f}")
days = pd.Series(pd.to_datetime(x.index), x.index).diff().dt.days
say("- model_inputs gaps over 4 days: " + (", ".join(f"{d} ({int(g)} days)" for d, g in days[days > 4].items()) or "none"))

say("\n## 6. Target and gate (2022 onward)")
net = 1e4 * ((e.price_0000 - 0.25 + e.price_0826) / 2 / e.entry - 1) - e.fee_bp
down = x.SPX_pm.diff().reindex(e.index) < 0
say(f"- net return per session in bp (after costs): mean {net.mean():.1f}, std {net.std():.1f}, "
    f"min {net.min():.0f}, max {net.max():.0f}, skew {net.skew():.2f}, win rate {(net > 0).mean():.1%}")
say(f"- rule 1 (S&P 500 down vs previous 15:50): true on {down.mean():.1%} of sessions; mean net bp when true {net[down].mean():.1f}, when false {net[~down].mean():.1f}")
say(f"- net bp 5th / 95th percentile: {net.quantile(.05):.0f} / {net.quantile(.95):.0f}")
by = net.groupby(pd.to_datetime(e.index).day_of_week).agg(["mean", "count"])
by.index = ["Mon", "Tue", "Wed", "Thu", "Fri"]
say(f"- net bp by signal weekday:\n```\n{table(by, 1)}\n```")

say("\n## 7. Mean net bp by year: all sessions, and only sessions with rule 1 true (n_down)")
yr = pd.DataFrame(dict(all=net.groupby(e.index.str[:4]).mean(), down=net[down].groupby(e.index[down].str[:4]).mean(),
                       n_down=down.groupby(e.index.str[:4]).sum()))
say(f"```\n{table(yr, 1)}\n```")

say("\n## 8. Strongest correlations with next-night ES move (15:56 -> 10:01, dollars), 2021 onward")
move = 50 * (x.exit1 - x.pm1)
num = x.select_dtypes("number").drop(columns=["exit1", "pm1"], errors="ignore")
c = num.corrwith(move).dropna().sort_values(key=abs, ascending=False)
say("```\n" + table(c.head(10).to_frame("corr"), 3) + "\n```")
say("These are single raw columns, not the model's 44 standardised inputs. Expect weak numbers.")

text = "\n".join(out)
print(text)
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results/eda.md").write_text(text + "\n")
