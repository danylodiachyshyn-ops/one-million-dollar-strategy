# Step 7: evaluation harness

`evaluation.py` (run `python evaluation.py`, 3 s). Works on any trade yes/no series, on the common window 2022-04-01 to 2026-11-11.
- Per-session returns in bp (net return on a trade night, 0 otherwise), so models are compared on identical sessions.
- `compare`: paired difference in mean bp per session and in Sharpe, with 90% intervals from a moving-block bootstrap (blocks of 10 sessions, 4000 draws, fixed seed), share of draws where the model is better, and the drawdown difference.
- `cost_stress`: all costs (fee_bp and the extra tick) scaled by 1.25, 1.5, 2.
- `half_year_view`: wraps `hhr.half_years`. Output files in `results/`: `compare.csv`, `half_years_common.csv`.

Tests: `tests/test_evaluation.py` (6): zero difference for identical series; a constant +5 bp shift recovered exactly; wide interval containing zero for pure noise; repeatable; Sharpe and drawdown equal the frozen `hhr.summary`; the cost multiplier only changes costs on trade nights.

First results (difference per session, 90% interval)
- R1 against R0: +0.77 bp (0.04 to 1.51), Sharpe +0.83 (0.32 to 1.29). Better than no model, only just at 90%.
- R2 against R0: +0.32 (-0.46 to 1.13). Cannot be told apart from no model.
- R3a, R3b against R0: -0.26 and -0.31, intervals contain 0. No gain from the execution label.
- R2 against R1: -0.45 (-0.85 to -0.07). R3a against R1: -1.03 (-1.85 to -0.36). R1 is better than the others at 90%.
- Costs are small next to the edge: doubling them takes about 1 bp per trade off every model. No ranking changes.

Read with care
- Seven comparisons were run. At 90% about one interval in ten excludes zero by chance, and the R1-against-R0 interval only just does.
- R1 is the version the original authors kept after trying several, so R1 beating R2 and R3 is partly selection (see plan: model selection bias).
- Drawdown differences are 0.1 point or less everywhere. Max drawdown does not separate any model.
- The blocks assume dependence lasts at most 10 sessions.
