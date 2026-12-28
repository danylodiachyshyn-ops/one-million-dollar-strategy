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

Details of the shuffle comparison (written before running step 4, but committed together with its result, so git does not show the order): the shuffle comparison uses every fourth session (620, spread over all years) for real and shuffled data alike, 99 shuffles, one-sided p-values. The measure is the mean number of sessions matched by the five motifs.

## Result: rejected, no R1 overlay
**Step 1, data.** 2,479 sessions with all 30 minutes, 20 of them half days, none incomplete. The panel rebuilds `closing_activity.csv` exactly. The last 25 sessions of our files are after the last bar. 348 gated sessions, 252 R1 trades. Costs are counted once (0.76 bp fee + 0.24 bp extra tick).

**Step 2, baselines.** R1 and R2 trades are identical to `expected/`; CatBoost and HMM give the numbers of steps 9 and 10. On all sessions with bars: R0 8.3 bp, R1 15.4, R2 12.4, CatBoost 10.9, HMM 14.5.

**Step 4, gate 1.** 2 of 40 configurations pass.
- Returns, cumulative move and volatility: none of 24 repeats more often than the same minutes in random order. Gradual selling, selling with recovery and so on do occur, but as often as in shuffled data.
- Volume repeats clearly more than chance (10-minute shapes 3 times, 15-minute 4.7 times), but beyond 5 minutes the matches are too rare or too unsteady. The 5-minute shapes pass (1.2 times chance).
- Pressure: the 5-minute shapes pass. The effect is small (1.09 times chance) but clear, about 8 standard deviations above shuffled data. Both 10-minute versions also repeat more than chance (1.15 and 1.24 times) but are too rare. The adjusted p of 0.04 is the lowest value 99 shuffles gave here; ten configurations share it, so it does not rank them.
- `step-16-motifs.png` shows the ten motifs. The five volume motifs are the same jump, most often the one at 15:50, at five positions in the window. The pressure motifs are two turns (buying to selling, selling to buying) at different positions. So gate 2 compares positions of the same shapes, not ten different closing patterns.

**Step 5, gate 2.** 0 of 12 tests pass. Smallest p-value 0.15 before and 0.97 after correction.
- Largest effects: volume M3 (spike in the third minute, then fading) +10.7 bp (90% interval -0.8 to 22.2) and pressure M2 (three minutes of buying, then two of selling) +9.2 bp (-1.5 to 19.4).
- The most unusual sessions (April 2025, May 2022) are unusual by size. Gate 2 tested only the novelty of the two 5-minute shapes, which ignores size, and found nothing. Whether sessions of unusual size have different returns was not tested.

**What this does and does not show**
- It does not prove that the closing path is useless. The 90% intervals of the motif effects reach 8 to 13 bp on each side. In a simulation on the same nights (strictest corrected threshold), a true effect of 10 bp is found in 8 to 16% of runs, 20 bp in 48 to 79%, 25 bp in 72 to 92%. So effects below roughly 25 bp can be missed, and 10 bp nearly always would be.
- Each session is labelled with its nearest motif only. 86% of sessions since 2022 contain two or more pressure motifs and 95% two or more volume motifs, so the "other nights" often contain the motif too. The test asks which motif fits best, not whether a motif is present.
- It covers patterns of 5 to 30 minutes in one-minute bars under this definition of a match. Real buyer/seller data was not tested.
- The tests plant a pattern and an effect of 35 bp and find both; distances agree with `stumpy`.
- DTW, functional PCA, change points and archetypes were not run. The plan makes them wait for stable structure here. In the price channels there is none beyond chance.

Run: `pip install -r requirements-research.txt`, then the six scripts in order. Step 1 needs the path of the Databento file and the `zstd` program; the bars and `results/patterns/` are not in git. Step 4 takes about 2 minutes, the others under 30 seconds. `patterns_6_charts.py` draws the motifs and lists the unusual sessions.
