# Step 4: walk-forward engine takes any label and any model

`hhr.walk_forward(x, flow, dates, settings, skip, y=None, model=fit_predict, min_train=20)`.
- `y`: label per session. Default is the original 10:01 label (`default_label`). Any other label, such as `scaled(execution_targets(e, x).net_bp)`, goes through the same scaling helper `scaled`.
- `model(train_features, train_label, test_features)`: any function that returns one score per test row. Default is the ridge in `fit_predict`.
- `min_train`: a month with fewer usable finished nights gets NaN (no trade) instead of a fit. Before this, an empty training set would crash on a singular matrix.
- Unchanged: monthly refit, finished nights only, `skip`, the gate. Default path gives the frozen scores to 1e-9 and `python hhr.py` still prints OK.

Tests: `tests/test_engine.py` (4 tests, 1 s each, real data)
1. Default reproduces `expected/` scores (averaged and original) to 1e-9.
2. A spy model checks every training night is finished before the test month starts, has a label, and comes before the test dates.
3. Execution-target label: no scores until April 2022, scores for every session after.
4. Execution-target label with all future data (prices, execution rows, closing activity) scrambled after 2024-03-15: scores up to then unchanged.

Consequence to carry into Step 5
- The execution label needs 21 past values to scale and starts 2022-02-03. With 20 finished nights required, the first scored month is April 2022. The 10:01 label has training data from 2021-05-24, so its first scored month is January 2022.
- To compare the two targets fairly, B0, B1, B2 and the candidates must be reported on the same dates, from 2022-04-01 (about 60 sessions fewer than the README table).
- Option for later: train on the 10:01 label for 2021 rows and the execution label after. Not done here.
