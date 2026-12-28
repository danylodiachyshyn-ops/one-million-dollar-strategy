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

## Result: rejected
Trained on 2251 nights. Main test, same nights for all:
- R0 347 trades, 8.2 bp, Sharpe 1.34, drawdown -3.1%. R1 251 trades, 15.3 bp, Sharpe 2.23, -2.8%.
- Long ridge 218 trades, 9.7 bp, Sharpe 1.20, -3.4%. Against R0 -0.62 bp per session (-1.35 to 0.11).
- Long trees 199 trades, 8.3 bp, Sharpe 0.98, -3.9%. Against R0 -0.98 (-1.61 to -0.21): worse.
Neither can tell good gated nights from bad: rank correlation 0.045 and 0.023 (R1 0.16); the trees skip nights worth 8.1 bp and take nights worth 8.3.
2021 (stand-in gate): R0 3.3 bp on 101 trades, long ridge 7.1 on 48, long trees 4.3 on 43. Too few to weigh.

Free price data now runs to 2026-11-13 and matches our own trades in 2026 (correlation 0.9997).

Diagnosis after the run (not candidates): the same 13-input ridge refitted monthly gives Sharpe 1.12 when trained from 2021-05 only and 1.22 when trained from 2012. So recent data does not rescue it, and old data does not hurt it. The 13 free inputs with this label carry almost no signal.
This does not show that R1's extra inputs are what makes R1 better: R1 also learns another label (10:01 move). With all 44 inputs and this label (R3a, step 5d) Sharpe was 1.46 on the common window, also well below R1's 2.28.
