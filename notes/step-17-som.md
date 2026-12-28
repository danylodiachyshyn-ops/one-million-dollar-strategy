# Step 17: does a self-organising map (SOM) add anything to R1?

## Fixed before the run
- Inputs: R1's 44 inputs (126-day standardisation, 5-day COR3M change). Same monthly walk-forward, label and 4 skipped nights as R1.
- Map: 4 x 4, batch training, 30 passes, neighbourhood width from 2.0 down to 0.5. Trained on past nights only, without returns.
- Node value: sum of the past labels in the node / (number of nights + 10).
- Ten seeds. The score is the mean over seeds; single seeds are shown to see how much luck matters.
- S1 SOM alone: rules 1 and 2 and node value > 0.
- S2 both agree: R1 trades and S1 trades.
- S3 R1 plus the node (16 yes/no columns) as extra ridge inputs, rules 1 and 2 and score > 0.
- Window 2022-01-03 to 2026-11-11. Compared with R0 and R1 on the same sessions.
- Pass: 90% interval of the difference against R1 (bp per session) above zero, higher Sharpe, drawdown not worse.
- Not a clean test: these years have been looked at many times.

## Result: rejected
One run, settings as above. 2022-01-03 to 2026-11-11.
- R0 347 trades, 8.2 bp, Sharpe 1.34. R1 251 trades, 15.3 bp, Sharpe 2.23.
- S1 SOM alone: 227 trades, 7.7 bp, Sharpe 0.97. Against R0 -0.91 bp per session (-1.57 to -0.31): worse.
- S2 both agree: 174 trades, 15.0 bp, Sharpe 1.75. Against R1 -1.02 (-1.58 to -0.52): worse.
- S3 R1 plus node: 249 trades, 13.5 bp, Sharpe 1.92. Against R1 -0.40 (-0.81 to -0.06): worse.
Single seeds: S1 Sharpe 0.63 to 1.39, S3 1.78 to 2.10. No seed of S3 reaches R1.
This covers one map size and these 44 inputs. It does not cover a SOM on intraday paths.
