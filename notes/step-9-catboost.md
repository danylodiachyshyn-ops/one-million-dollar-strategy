# Step 9: B2 CatBoost (test A2)

## Fixed before the first run
- Features: the 44 inputs in R1's setting (126-day standardisation, 5-day COR3M change), 4 newest finished nights left out, monthly refit. Only the model differs from R1 / R3a.
- Two runs: label 10:01 move (control R1) and label execution net return (control R3a).
- Grid: depth 2 or 4, 100 or 300 trees. Learning rate 0.03, L2 10, seed 0. Chosen each month on the newest 25% of the training nights by squared error, then refitted on all. Under 100 training nights: depth 2, 100 trees.
- Trade rule: gate and score > 0. Window 2022-04-01 to 2026-11-11.
- Keep only if (1) mean and Sharpe beat R0 and drawdown is not worse, and (2) the 90% paired interval against R1 for mean bp per session is above zero.
- Seeds 1 to 4 are run as a stability check only. The seed is not chosen by result.
