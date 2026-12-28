# Step 23: step 21 with a 3 x 3 map

## Fixed before the run
- Asked for by the user after seeing the 4 x 4 results. Only the map size changes (3 x 3); everything else, including the pass rule, as in step 21.
- Six more variants (A-F): 20 fixed in advance in total. G is again a description, not a test.

## Result: no variant passed
R2 250 trades, 12.3 bp, Sharpe 1.71, total 35.5% (same as step 21; R0 also the same). All maps had 9 nodes.
Returns are after costs (about 1 bp per trade). Difference against R2 in bp per session (90% interval):

| variant | trades | mean bp | Sharpe (4 x 4) | total | difference |
|---|---|---|---|---|---|
| A SOM alone | 263 | 10.3 | 1.39 (1.23) | 30.4% | -0.31 (-1.07 to 0.32) |
| B R2 and SOM | 205 | 14.5 | 1.77 (1.54) | 34.2% | -0.08 (-0.40 to 0.21) |
| C R2 + node | 245 | 11.9 | 1.61 (1.62) | 33.3% | -0.14 (-0.31 to 0.02) |
| D shape alone | 190 | 6.8 | 0.80 (1.25) | 13.4% | -1.47 (-2.20 to -0.73) |
| E R2 and shape | 140 | 10.0 | 0.97 (1.33) | 14.8% | -1.37 (-1.97 to -0.75) |
| F R2 + shape node | 243 | 12.8 | 1.77 (1.80) | 35.9% | +0.02 (-0.26 to 0.31) |

G: unfamiliar 108 nights 16.5 bp, familiar 142 nights 9.1 bp, shuffle p = 0.24.

Checks on B and F, the two with a higher Sharpe than R2 (seeds 10-19 and 20-29 also run, nothing written to results/):
- B: Sharpe 1.77, 1.73, 1.73 in the three ten-seed groups; 16 of 30 single seeds beat R2, 1 of 30 on total return.
  Sharpe difference 0.05 (-0.17 to 0.27). Dropping 45 R2 trades at random gives as high a Sharpe 14% of the time.
  The 4 x 4 version was clearly worse (1.54).
- F: same trades in all three groups; 30 of 30 single seeds beat R2 on Sharpe. It differs from R2 in only 19 trades.
  Sharpe difference 0.05 (-0.13 to 0.24). Sum of bp by year against R2: 2022 +259, 2023 0, 2024 -117, 2025 -112,
  2026 -1. The whole gain is from 2022. Seed stability here does not show the edge would repeat.
- With 20 variants fixed in advance, two small and unclear improvements are what luck alone could give.
