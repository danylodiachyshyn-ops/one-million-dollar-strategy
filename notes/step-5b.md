# Step 5b: B1, original HHR

`benchmarks.b1(d)`: gate (B0) and score > 0, where the score is one ridge setting (126-day standardisation, 5-day COR3M change), trained on the original 10:01 label, 4 newest finished nights left out of each monthly fit.

Frozen check: README window 251 trades, 15.3 bp, Sharpe 2.23, drawdown -2.8%; after split 10 trades, 20.6 bp. All match `expected/summary.csv` to 1e-9, and B1 trades equal the frozen `trade_orig` session by session (`tests/test_benchmarks.py`).

Common window (2022-04-01 on): B1 224 trades, 16.6 bp, Sharpe 2.28 against B0 314 trades, 9.0 bp, Sharpe 1.46.
The edge over B0 is about the same on the common dates as on the README window (+7.6 bp against +7.1 bp), so the missing first quarter is not driving it.
