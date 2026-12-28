# Step 21: the SOM ideas again, on the averaged model (R2)

## Fixed before the run
- Why: steps 17-20 added SOM to the original setting only, which is probably partly lucky.
- Base: R2 (nine settings, scores averaged, no nights left out). SOM code, map size, ten seeds as before.
- A: SOM alone on each of the nine input sets. B: R2 and A agree. C: R2 plus node columns. D: day-shape map alone.
  E: R2 and D agree. F: R2 plus day-shape node.
- G: R2 mean bp on unfamiliar and familiar nights (step 20 definition, averaged over the nine settings, above 0.5 = unfamiliar).
  A check of the step 20 observation on an overlapping set of nights, not an independent test.
- Window 2022-01-03 to 2026-11-11. Pass: as step 17, against R2. Six more variants, so 14 fixed in advance in total.

## Result: no variant passed
R2 250 trades, 12.3 bp, Sharpe 1.71. Difference against R2 in bp per session (90% interval):
A 1.23 Sharpe, -0.64 (-1.47 to 0.05). B 1.54, -0.48 (-0.95 to -0.07). C 1.62, -0.18 (-0.49 to 0.07).
D 1.25, -0.72 (-1.40 to -0.00). E 1.33, -0.83 (-1.31 to -0.31). F 1.80, +0.10 (-0.18 to 0.40), drawdown -3.7% against -3.8%.
G: unfamiliar 120 nights 17.2 bp, familiar 130 nights 7.8 bp, shuffle p = 0.13.
Not rerun on R2: the step 19 veto and the step 20 half size.
