# Step 22: independent check of the SOM work (steps 17-21, plus a quick look at 23)

## Verdict
The numbers are right and no look-ahead was found. "No SOM variant beats the model" holds.
Two statements are weaker than they sound (the "unfamiliar days" idea and the "+ node" tests).

## Verified
- Every number in steps 17-21 (including the novelty check and G) reproduces from a fresh run in a copy of the repo.
  Step 23 output files are identical on a rerun.
- No look-ahead: with all data after 2023-07-14 replaced by noise (inputs, flow, prices, 5-minute history),
  every SOM score up to that date is unchanged. A deliberately planted leak makes the test fail. One cutoff, 2 seeds.
- The SOM code matches an independent plain-loop version.
- Clock: the history file read as Central European time matches all 24 index columns of `model_inputs.csv` exactly,
  including the DST mismatch weeks and half days.
- Rebuilt from raw files with exact agreement: entry, 00:00, 08:26 and 10:01 prices and `pm1` (to 2026-11-11),
  `closing_activity.csv` (2,479 of 2,504 days; the other 25 are after the ES data ends), VX contracts, days to expiry
  and previous settlements (one difference, 2025-01-10, the day after a market closure), `top10` and `hhi` (previous day).
- `working/hhr.py` matches `expected/`; the 24 older tests pass.

## Findings
| # | Severity | Finding | Effect |
|---|---|---|---|
| 1 | Medium | "R1 does better on unfamiliar days" holds for one setting only. 4x4 map, 80th percentile: gap 11.8 bp, p 0.047. Other seeds: p 0.07. Thresholds 60/70/90% and 3x3 or 5x5 maps: p 0.12 to 0.87, gap from -4 to +9 bp. | Treat as noise. Not a lead worth acting on. |
| 2 | Medium | The "+ node" variants (17 S3, 18, 21 C and F) barely let the map speak: the ridge penalty keeps only about 12-25% of each node column. | "No difference" is partly built in. It does not show the map carries no information there. |
| 3 | Low | Some "worse than baseline" intervals depend on seeds. With seeds 10-19, 21 A, B and D (Sharpe or mean) and the step 20 Sharpe interval include or nearly include zero. | "Not better" is solid. "Significantly worse" is not always. |
| 4 | Low | The novelty cutoff is measured on training days the map was fitted to, so 31% of all later days (49% of R1 trades) count as unfamiliar, not 20%. | Step 20 tested a much broader rule than it reads. |
| 5 | Low | Values labelled 15:50 are prices at 15:55 (bars are stamped at their start); half days 12:55. The day shape covers 09:35-15:55. | Before the 15:56 entry, so no leak, but live there is one minute to act. Already noted in step 13; README and step 18 wording still say 15:50. |
| 6 | Low | Variant count: "about a third" chance of a lucky pass was for 8 variants. At 14 it is up to about half, at 20 (step 23) up to about two thirds. | None passed, so no verdict changes. The p 0.047 in finding 1 does not survive any correction. |
| 7 | Low | "Fixed in advance" cannot be proven: nothing is committed and the notes were edited after the runs. | Commit settings before running next time. |
| 8 | Low | Step 20 and the novelty results are only printed, not saved; `results/` is not in git. Each SOM script writes its own file names, so none overwrites another. | Reproducibility only. |
| 9 | Low | README says Friday signals are entered on Sunday. Fridays before a Monday holiday are entered Friday 15:56 (27 cases); the data is consistent with the raw bars. | Wording only. |

## Robustness that did hold
Bootstrap block length 1, 5, 10, 20 or 40 sessions and five bootstrap seeds change no conclusion.
Across SOM seeds 0-9 and 10-19, no variant has a 90% interval above zero.

## Not checked
- Anything after the raw data ends: ES prices after 2026-11-12 and index values in December 2026, so most of the
  "after the model was built" table rests on the CSVs alone.
- `fee_bp` (no source file). Point-in-time correctness of the vendor files and the S&P weights.
- Step 23's note has no results section yet, and the leakage test does not run the 3x3 script (same code, other size).

## Added
`tests/test_som.py` (7 tests, about 7 minutes) and this note.
