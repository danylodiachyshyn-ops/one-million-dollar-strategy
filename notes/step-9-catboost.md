# Step 9: B2 CatBoost (test A2)

## Fixed before the first run
- Features: the 44 inputs in R1's setting (126-day standardisation, 5-day COR3M change), 4 newest finished nights left out, monthly refit. Only the model differs from R1 / R3a.
- Two runs: label 10:01 move (control R1) and label execution net return (control R3a).
- Grid: depth 2 or 4, 100 or 300 trees. Learning rate 0.03, L2 10, seed 0. Chosen each month on the newest 25% of the training nights by squared error, then refitted on all. Under 100 training nights: depth 2, 100 trees.
- Trade rule: gate and score > 0. Window 2022-04-01 to 2026-11-11.
- Keep only if (1) mean and Sharpe beat R0 and drawdown is not worse, and (2) the 90% paired interval against R1 for mean bp per session is above zero.
- Seeds 1 to 4 are run as a stability check only. The seed is not chosen by result.

## Result: rejected
Common window 2022-04-01 to 2026-11-11, seed 0:
- R0 314 trades, 9.0 bp, Sharpe 1.46. R1 224 trades, 16.6 bp, Sharpe 2.28. R3a 207 trades, 12.2 bp, Sharpe 1.46.
- B2 on the 10:01 label: 215 trades, 11.7 bp, Sharpe 1.51, drawdown -2.8%.
- B2 on the execution label: 233 trades, 11.3 bp, Sharpe 1.47, drawdown -2.8%.

Rule 1 passes only barely (Sharpe +0.05 and +0.02 over R0; both intervals contain zero). Per session, both earn less than R0 (-0.26 and -0.18 bp).
Rule 2 fails: against R1 -1.03 bp per session (-1.71 to -0.38) and -0.95 (-1.71 to -0.26).
Same label, trees against ridge: B2_exec against R3a +0.08 (-0.46 to 0.66), no difference.
Seeds 0 to 4: Sharpe 1.51 to 1.61 (10:01 label), 1.42 to 1.57 (execution label). No seed comes near R1, so the result is not seed luck.
After the split (8 and 10 trades): too few to use.

The grid was not widened after seeing this. R1 was itself chosen on this data, so its lead is partly selection.

Files: `models.py`, `experiment_catboost.py` (10 runs in parallel, also writes the B2 rows to `results/ledger.csv`), `tests/test_models.py` (scrambled future data leaves scores unchanged; repeatable; past data does matter).
`python ledger.py` rewrites the ledger with the Ridge models only; run the experiment again to add B2 back.
