# Step 5d: B3, execution-aligned ridge

`benchmarks.b3a`: B1 with the label replaced by the scaled execution net return (half out at 00:00, half at 08:26, after costs, from the real entry, Sunday 18:06 on Fridays). `benchmarks.b3b`: the same for B2. Everything else is unchanged. First scores in April 2022.

Common window (2022-04-01 to 2026-11-11), same dates for all:
- B0  314 trades  9.0 bp  Sharpe 1.46  drawdown -2.9%
- B1  224 trades 16.6 bp  Sharpe 2.28  drawdown -2.8%
- B2  220 trades 14.5 bp  Sharpe 2.00  drawdown -2.8%
- B3a 207 trades 12.2 bp  Sharpe 1.46  drawdown -2.8%
- B3b 216 trades 11.4 bp  Sharpe 1.41  drawdown -2.9%

Result: training on the exact trade payoff did not help. B3a has the same Sharpe as B0 (no model) and is below B1, B2 on mean and Sharpe. The README window rows for B3 (Sharpe 1.43, 1.38) are not comparable: they count Jan-Mar 2022 as no-trade.

Check on the scores (gated nights, April 2022 on, rank correlation of score with the actual net return): B1 0.169, B3a 0.133. The 10:01 label's score ranks the real trade results no worse than the exact-payoff label's.

After the split B3a and B3b trade all 15 gated nights (same as B0): every score is above zero there. The share of gated nights with a positive score is 0.77 in 2026.

Caveats
- One set of results, no uncertainty yet (Step 6): differences of 1-4 bp on 200+ trades are within noise.
- B1 and B2 were designed with the 10:01 label and tuned on this data; B3 was not tuned. So B3 not beating them is not a clean win for the old label either.
- Holiday trades (49 of 1246) have unclear exit dates and sit in every label here.
