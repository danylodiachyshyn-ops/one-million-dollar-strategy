# Step 11: how far to trust R1's zero cutoff, and what separates R1 from CatBoost

## Fixed before the run (score spread was looked at, returns by score were not)
Known already: R1 narrowly skipped 2025-04-03 (score -0.001) and 2025-04-08 (-0.022). So this is diagnosis, not a clean test. No part of the data is untouched.
Universe: nights passing rules 1 and 2, 2022-04-01 to 2026-11-11 (314).
1. Returns by score: below -0.10, -0.10 to -0.05, -0.05 to 0, 0 to 0.05, 0.05 to 0.10, above 0.10. Above against below zero, per year.
2. Fixed cutoffs -0.10 to 0.10 in steps of 0.025.
3. Cutoffs set each month from past gated R1 scores only (zero until 50 past nights exist): past 20th, 30th, 40th percentile; and the cutoff with the best past total return among the values in 2. Compared with R1 and R0 by the paired bootstrap.
4. Dependence on extremes, R1 against R0 with nights removed from both: worst 1, 3, 5, 10 gated nights; best 1, 3, 5, 10; the two April 2025 nights; each calendar year; the holiday nights (hold of 2 or 4 days).
5. R1-only against CatBoost-only nights (10:01 label): the 44 inputs, difference in means in standard deviations, permutation test corrected for looking at 44 inputs. Then: does each input that differs also go with returns across all 314 nights?
Verdict rule: R1's edge is called robust only if the 90% interval against R0 stays above zero in most checks of 4 and for the three past-percentile cutoffs.
