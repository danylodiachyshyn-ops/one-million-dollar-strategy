# Step 2: no-peeking test

File: `tests/test_no_leakage.py`. Run `python tests/test_no_leakage.py` (3.7 s) or `pytest tests`.
Data: the real `data/model_inputs.csv` and `data/closing_activity.csv`; test sessions are the dates in `data/execution.csv`.

Tests
1. Future data: for cutoffs 2022-03-31, 2023-07-14, 2025-02-20, every number after the cutoff is multiplied by a random factor 0.5 to 2. Averaged score, original score and the VIX9D gate on or before the cutoff must be identical.
2. Control: scramble data before the last month. Scores must change, so test 1 is not passing by checking nothing.
3. Own-day outcomes: multiply `pm1` and `exit1` by 1.3 from 2024-06-01. Scores in June 2024 must not change.

Result: all pass on the current code. I also broke the code on purpose, in a throwaway script:
- z-score window centred on today (looks ahead): test 1 fails, test 3 does not.
- a feature built from today's `exit1`: test 3 fails, test 1 does not.
So the two tests catch different leaks and both are needed.

Limits
- Only the scoring path is tested (features, monthly fit, gate). Execution prices and costs are not inputs to it.
- Three cutoffs, one month for test 3. A leak that appears only in other months or from 2021 data would not show.
- Scrambling keeps text columns (contract names, `exit` dates) as they are.
- This shows the code does not read future rows. It does not show the input CSVs were themselves built from data known at 15:55. That needs the raw files.
