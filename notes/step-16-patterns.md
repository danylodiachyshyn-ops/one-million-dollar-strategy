# Step 16: do closing patterns (15:25-15:54) say anything R1 does not?

One script per step. Each prints its result and saves it in `results/patterns/`.
1. `tested/patterns_1_data.py` session panel and outcomes, data gate
2. `tested/patterns_2_baseline.py` R0, R1, R2, CatBoost, HMM on the same sessions
3. `tested/patterns_3_matrix_profile.py` monthly motif catalogues, assignments of later sessions
4. `tested/patterns_4_gate1.py` do motifs repeat more than chance? No returns used
5. `tested/patterns_5_returns.py` only if step 4 passes: motifs against returns

## Fixed before the first run of step 3
The years were used in earlier steps, so nothing here is an untouched test. No returns had been compared with patterns when this was written.

**Data.** Databento ES one-minute bars, 2017-01-03 to 2026-11-12. Contract with the most volume in the window, except on four days before a roll where our file already uses the next contract. Half days use 12:25-12:54.
**Channels, per minute.** `ret` log(close/open). `cum` running sum of `ret`, measured from the start of each window. `vol` log volume. `press` volume signed by the bar's direction, divided by the session's mean minute volume. `rv` absolute `ret`. `press` is not true order flow: it knows only whether the bar closed up or down.
**Lengths.** 5, 10, 15 and 30 minutes. At 30 there is one window per session, so it is a nearest-session comparison.
**Two versions.** `shape`: each window standardised by itself. `level`: divided by the channel's spread before 2022 (`vol` also minus its mean).
**Match.** Two windows from different sessions match if their squared distance is at most 0.2 x length. For `shape` this is a correlation of at least 0.9.
**Motifs.** Each month, on all sessions before it: the window matched by the most other sessions is motif 1; the next is the most matched window more than two radii from those already chosen; five in all.
**Names over time.** A motif keeps last month's name if it lies within one radius of it, otherwise it gets a new name.
**Assignment.** Each session of the month goes to the nearest motif. Distance and position are saved, and novelty: each window's distance to its nearest window in any earlier session, largest value in the session.
**Evaluation months.** 2022-01 to 2026-11.

**Gate 1.** A configuration (channel, length, version; 40 in all) passes if all hold:
- a. its five motifs are matched by more sessions than in shuffled data, at 5% false discovery rate over the 40. Shuffling moves the minutes around inside each session after taking out each minute's usual size, so the time-of-day profile and the session's level stay and only the order is lost. For `cum` the returns are shuffled;
- b. in the last catalogue every motif is matched by at least 10 sessions in at least 8 of the 10 years;
- c. at least 80% of motifs keep their name from one month to the next, and at least 3 of the first 5 are still there at the end;
- d. at least half of the evaluation sessions lie within one radius of a motif.

**Gate 2.** Gated sessions only (rules 1 and 2). Net return after removing what R1's score, the 30-minute return and log realised volatility explain (straight-line fit). For each motif with at least 20 gated sessions: mean of its sessions minus the others. For each configuration also the slope on novelty. p-values from shuffling blocks of 10 sessions. A result passes if it holds at 10% false discovery rate over all tests, has the same sign in at least 4 of 5 years, and keeps its sign without its two best and two worst nights.
Only a passing result may become an R1 overlay.

Details fixed before running step 4: the shuffle comparison uses every fourth session (620, spread over all years) for real and shuffled data alike, 99 shuffles, one-sided p-values. The measure is the mean number of sessions matched by the five motifs.
