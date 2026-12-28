# Step 18: SOM on the shape of the day

## Fixed before the run
- Data: the team's 5-minute history. Its clock is Central European time; converted to New York it matches model_inputs.csv exactly.
- Shape: SPX and VIX from 09:30 to 15:50 (12:50 on half days), log change from 09:30, resampled to 39 points each. Each channel is divided by the standard deviation of its end-of-window change over the 63 previous sessions, clipped at +-4.
- Map: 4 x 4, same training code as step 17. Trained each month on all sessions since 2010 up to the last training night.
- Node value, ten seeds, S1/S2/S3, window and pass rule: as in step 17.
- Added after the first start stopped with an error, before any result: a session without a shape (2024-05-30, and December 2026, after the history ends) is treated as a flat path.

## Result: rejected
2022-01-03 to 2026-11-11. R0 347 trades, 8.2 bp, Sharpe 1.34. R1 251, 15.3 bp, 2.23.
- Shape alone: 210 trades, 10.0 bp, Sharpe 1.20. Against R1 -1.44 bp per session (-2.19 to -0.65).
- R1 and shape agree: 155 trades, 16.6 bp, Sharpe 1.76. Against R1 -1.05 (-1.59 to -0.48).
- R1 plus shape node: 253 trades, 14.6 bp, Sharpe 2.15. Against R1 -0.13 (-0.40 to 0.13): no detectable difference. Single seeds 2.15 to 2.23.
