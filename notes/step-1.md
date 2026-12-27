# Step 1: freeze the benchmark

Frozen: `expected/sessions.csv` and `expected/summary.csv`, copied from a run of `hhr.py` on the data in `data/`.
`python hhr.py` now ends with "OK, identical trades (largest difference 0.0e+00)".

Checks
- Two runs in a row give identical `results/` files.
- A copy of only hhr.py, requirements.txt, expected/ and the three CSVs (no results/) prints the same line.
- The six summary rows match the README table (trades, mean bp, Sharpe, drawdown), for both periods.

Versions: Python 3.14.3, numpy 2.5.5, pandas 3.1.2 (see `requirements-lock.txt`).
`requirements.txt` keeps its ranges, because the README says Python 3.9+ and these versions need a newer Python.

Changes
- `SPLIT` constant in `hhr.py`. The second period label in `summary.csv` is now "after 2026-11-11 (after the model was built)" (was "2026-11-12..2026-12-18 ..."). Numbers are unchanged. `expected/summary.csv` is frozen with the new label.
- A message when `expected/` is missing.
- `half_years()` writes `results/half_years.csv`. `eda.py` added.
- README: Original HHR bullet, correct COR missing dates, new files listed.
- `.gitignore` for results/, .idea/, .venv/, __pycache__/.

Left alone on purpose: model, target, features, costs.

Not committed by me: the parquet files in `data/` (75 MB `VX_oi_minute.parquet` among them) and `HHR_2_0_precise_research_plan.md`. They were already staged by you.

Open for Step 3: what `fee_bp` covers, whether the 10:01 label is deliberate, which goal ranks first.
