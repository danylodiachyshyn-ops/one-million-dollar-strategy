# Step 5a: B0 and the common evaluation

`benchmarks.py`: each benchmark is a function `data -> trade yes/no per session`. `evaluate()` scores any of them the same way, with the same net returns, costs and the existing `hhr.summary`, on three windows:
- README window 2022-01-03..2026-11-11 (matches the README table)
- common window 2022-04-01..2026-11-11 (the dates every model, including the execution-label ones, can be scored on; see step 4)
- after split 2026-11-12 onward (11 weeks; tiny sample)

B0 = rules 1 and 2, no model. README window: 347 trades, 8.2 bp, Sharpe 1.34, max drawdown -3.1%: same as the README and `expected/summary.csv`.
Common window: 314 trades, 9.0 bp, Sharpe 1.46, drawdown -2.9%. After split: 15 trades, 1.2 bp.

`tests/test_benchmarks.py` checks B0 against `expected/summary.csv` to 1e-9 and equals the frozen `gate` column session by session.

Assumption to confirm: B3 is not defined in the plan (B0 filters only, B1 original, B2 averaged). I take B3 = the execution-aligned Ridge (Experiment A).
