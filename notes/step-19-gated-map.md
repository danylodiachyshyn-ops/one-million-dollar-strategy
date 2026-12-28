# Step 19: a veto from how each market state did on signal nights

## Fixed before the run
- Why: step 17 valued a node on all nights, but we only trade nights that pass rules 1 and 2, which may behave differently.
- Map: step 17 (44 inputs, 4 x 4, ten seeds).
- Node value: sum of past labels of gated training nights in the node / (number + 10). Gate as in rules 1 and 2, over all training sessions.
- Trade: R1 trades and the mean value over seeds is above zero.
- Pass: as step 17 (against R1).

## Result: rejected
178 trades, 16.0 bp, Sharpe 1.86. Against R1 -0.83 bp per session (-1.30 to -0.39).
