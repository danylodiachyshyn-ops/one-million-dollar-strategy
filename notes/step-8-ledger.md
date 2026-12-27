# Step 8: forecast ledger

`ledger.py`: one row per (session, model). Columns: date, model, label (`move_1001` or `exec_net`), score, scale, expected_bp, train_cutoff.
`python ledger.py` writes `results/ledger.csv` (R1, R2: 1246 rows from 2022-01-03; R3a, R3b: 1184 rows from 2022-04-01).
Every new model (CatBoost, XGBoost, blends) adds rows through `ledger.rows(...)` and must pass `ledger.check`.

Rules enforced by `check`: no two rows for one date and model, refit at the start of the month and not after the signal date, no empty scores, `expected_bp` only for the exec_net label.
Only models trained on the execution label get `expected_bp` (score times the past spread of the net return, known on the signal date). A `move_1001` score is in 10:01 move units and is not a bp forecast.
Added helper `hhr.past_spread`; `benchmarks.py` gained `score_r1, score_r2, score_r3a, score_r3b` and the trades are built from them. Numbers unchanged.

Tests (`tests/test_ledger.py`): trades rebuilt from the ledger equal the benchmark trades for all four models; `expected_bp` is score times scale, and the scale does not move when today's or later returns change; `check` rejects duplicate rows, a late fit date and a missing column.

Calibration of expected_bp on gated nights 2022-04 to 2026-11-11 (n=314): ordinary correlation of realised net return with the forecast: 0.16 for both R3a and R3b.
The forecast is too spread out: realised = 7.8 + 0.40 x expected (R3a), 6.9 + 0.51 x expected (R3b). Mean expected 3.0 and 4.2 bp, mean realised 9.0 bp.
So expected_bp is not a calibrated bp forecast. The decision step must set thresholds from past validation data, not read expected_bp at face value. (Calibration slope fitted in-sample, for information only.)
