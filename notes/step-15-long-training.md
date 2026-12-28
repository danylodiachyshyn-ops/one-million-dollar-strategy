# Step 15: train on 2012-2020, test on 2021-2026

## Fixed before the run
- This is a new, smaller model, not R1: of R1's 44 inputs only prices, VIX and VIX3M are free back to 2012.
- 13 inputs known by 15:55: S&P returns over 1, 5, 21 days, last 3 hours, last 30 minutes; distance below the 21-day high; realised volatility over 3 hours, 30 minutes, 21 days; previous day's VIX close, its 1-day and 5-day change, VIX against VIX3M. Standardised on the past 126 sessions, like R1.
- Label: exact trade return after costs, scaled by its own past spread. All nights, not only gated ones. A missing exit takes the last price before the gap, so the March 2020 crash nights are in the training data.
- Trained once on nights finished by 2020-12-31, then frozen. No refit.
- Two models: ridge with R1's penalty; CatBoost with the grid from step 9, chosen on the newest quarter of the training nights.
- Trade: rules 1 and 2 and score > 0.
- Main test 2022-01-03 to 2026-11-11: real gate and our own ES returns, same nights as R0 and R1. 2021 is shown apart (stand-in gate, free prices).
- Pass: 90% interval against R0 above zero (bp per session), higher Sharpe than R0, drawdown not worse.
- Not a clean test in one sense: 2022-2026 has been looked at many times, and 2012-2021 was used in step 14. But neither model has seen a night after 2020.
