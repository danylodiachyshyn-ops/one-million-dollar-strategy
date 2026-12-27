# Step 3: execution-aligned target

Answers from the owner: `fee_bp` = full round trip (entry and both exits, with spread); label: test both 10:01 and the exact trade;
goal: balanced (beat the plain rules on mean and Sharpe, and not worsen drawdown). `fee_bp` is taken as stated, not checked against broker data.

Added: `targets.py` with `execution_targets(e, x)`: `gross_bp`, `net_bp`, `r_0000`, `r_0826`, `r_1001`, `hold_days`, `excluded`.
- `net_bp` is the formula `hhr.py` already used (0.25 index point extra on the half sold at 00:00, minus `fee_bp`). `hhr.py` now calls this function. Check against `expected/`: OK, largest difference 2e-12 (float order only).
- `r_1001` is the old label's price (10:01 next session) but measured from the actual entry, so Friday rows start at Sunday 18:06 (the old label starts at Friday 15:56).
- The plan's gross formula has no extra tick; the 0.25 point is in net only.

Tests: `tests/test_targets.py` (5 tests, real data). Three sessions worked out by hand with exact fractions: a normal day (2022-01-03), a Friday signal entered Sunday (2022-01-07) and a half day (2023-07-03). It also checks net equals the frozen benchmark, only 2025-11-26 is excluded, and Friday/Sunday mapping.

Checked in the data
- 224 Friday signals are entered Sunday 18:06 and exit Monday. 5 half days enter 12:56 (2023-07-03, 2024-07-03, 2024-12-24, 2025-07-03, 2025-12-24).
- Entry differs from `pm1` exactly on those 224 Sunday rows.

Open (not resolved)
- 35 trades have `exit_day` 4 days after the signal date (27 are Fridays before a Monday holiday), and 14 have 2 days. For these I cannot tell on which date the "00:00" and "08:26" prices were taken. Their 00:00 moves are larger (mean abs 40 bp against 24 bp for normal days), which fits a longer hold than one night. They enter the benchmark and any target as they are. Needs the raw ES bars to settle.
- DST: entry times are stored as New York text without a zone, so a DST shift can't be checked from the file.
