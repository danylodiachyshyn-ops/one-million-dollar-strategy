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

## Result: R1's edge is NOT robust by the rule above
1. By score: above zero is good and flat (19, 18, 16 bp for 0 to 0.05, 0.05 to 0.10, above 0.10). Below zero is worse, but not in order: -23 bp just below zero, -13, then -1 bp below -0.10 (median +8). So the score works as yes / no, not as strength. A jump from -23 to +19 bp across zero is sharper than a smooth score would give; bins hold 18 to 148 nights.
   Per year, nights above zero beat nights below in all five years (2022 to 2026). 2024 has only 3 nights below. The medians below zero are positive in 2022, 2024 and 2026.
2. Fixed cutoffs: only zero has an interval against R0 above zero. Sharpe 1.85 at -0.025, 2.28 at 0, 2.13 at 0.025. Every cutoff tried has a higher Sharpe than R0 (1.46).
3. Past-only cutoffs, Sharpe: 20% 1.65, 30% 2.36, 40% 1.73, best past total 2.24. Only the 30% one has an interval above zero (0.03 to 1.57). It copies R1's own trade share, so it is not independent support.
4. R1 minus R0 is positive in every check, but the interval is above zero in only 8 of 15. It fails without the worst 3, 5 or 10 nights, without the two April 2025 nights (0.46, -0.12 to 1.00), and without 2022, 2023 or 2025. It does not depend on the best nights or the holiday nights.
   So R1 earns its edge by avoiding a few very bad nights, not by finding better ones.
5. R1-only (48) against CatBoost-only (39): mean 11.9 / -16.0, median 6.5 / 1.6, trimmed (2 worst and 2 best out of each) 10.1 / -11.6. The gap is not only two nights.
   Largest input differences: 5-day change of the VX curve slope (0.61 sd, corrected p 0.07), 5-day change of VVIX (-0.60, p 0.09), 5-day change of VIX (-0.56, p 0.17). None passes 5%, and none of them goes with returns across the 314 nights (corrected p 1.0). No single input of the 44 does (strongest: V_move -0.09, p 0.91).
   So there is no identifiable input or rule to copy from R1.

Decision: keep R1 as champion, keep the zero cutoff (nothing past-only beats it), do not tune it. Treat the edge over R0 as likely but unproven.

Files: `experiment_r1_cutoff.py` (4 s), `results/nights.csv` (one row per session: 44 inputs, all scores, gate, net return), `tests/test_cutoff.py`.
