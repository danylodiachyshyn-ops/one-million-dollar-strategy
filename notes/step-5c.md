# Step 5c: B2, averaged HHR

`benchmarks.b2(d)`: gate (B0) and score > 0, where the score is the mean of nine ridge settings (standardisation 63, 126, 252 days x COR3M change 3, 5, 10 days), no nights left out of the fit, original 10:01 label.
Matches the frozen summary (README window 250 trades, 12.3 bp, Sharpe 1.71, drawdown -3.8%; after split 11 trades, 16.4 bp) and the frozen `trade_avg` column session by session.

Side by side on the common window (2022-04-01 to 2026-11-11):
- B0: 314 trades, 9.0 bp, Sharpe 1.46, drawdown -2.9%
- B1: 224 trades, 16.6 bp, Sharpe 2.28, drawdown -2.8%
- B2: 220 trades, 14.5 bp, Sharpe 2.00, drawdown -2.8%

Notes
- B2's README-window drawdown (-3.8%) comes from January to March 2022, which the common window leaves out. From April 2022 on, B2 and B1 both have -2.8%.
- B1 and B2 pick nearly the same nights: 206 in both, 18 only B1 (mean 23.1 bp), 14 only B2 (mean -7.3 bp). The gap between them rests on about 32 trades.
- The README calls B2 "use this one", but B1 has the higher mean and Sharpe in every window. With 32 differing trades, this is not strong evidence either way.
