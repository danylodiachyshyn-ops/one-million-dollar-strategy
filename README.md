# HHR: ES overnight rebound after a nervous fall

## Run
```
pip install -r requirements.txt
python working/hhr.py
```
It takes a few seconds, writes `results/`, and compares every session with `expected/`. The last line should say `OK, identical trades`. Any "matmul" warnings on a Mac are harmless.

## The trade
Buy one ES position at 15:56 New York time. Friday signals are entered on Sunday at 18:06. Sell half at 00:00 and half at 08:26. Trade only if all three hold:
1. the S&P 500 at 15:50 is below its 15:50 level of the previous session;
2. VIX9D at 15:50 is at or above the 40th percentile of its own past (updated monthly);
3. the HHR score is above zero.

## The model
A ridge regression on 44 inputs known by 15:55, refitted at the start of each month on finished nights only, first training session 2021-05-24. It learns the ES move from 15:56 to 10:01 the next session, on all nights, and is used only on nights that pass rules 1 and 2.

Two versions:
- **Averaged HHR (use this one):** the average score of nine settings: standardisation over 63, 126 or 252 days, and a COR3M change over 3, 5 or 10 days.
- **Original HHR:** one setting (standardisation over 126 days, COR3M change over 5 days), and the 4 most recent finished nights are left out of each monthly fit.


## Expected results (after costs, no leverage)
| 2022-01-03 to 2026-11-11 | Trades | Mean | Sharpe | Max drawdown |
|---|---|---|---|---|
| No model, rules 1 and 2 only | 347 | 8.2 bp | 1.34 | -3.1% |
| **Averaged HHR** | 250 | 12.3 bp | **1.71** | -3.8% |
| Original HHR | 251 | 15.3 bp | 2.23 | -2.8% |

| 2026-11-12 to 2026-12-18, after the model was built | Trades | Mean | Total |
|---|---|---|---|
| No model | 15 | 1.2 bp | +0.1% |
| Averaged HHR | 11 | 16.4 bp | +1.8% |
| Original HHR | 10 | 20.6 bp | +2.1% |

## Files
| File | One row per session | Main columns |
|---|---|---|
| `data/model_inputs.csv` | 2021-01-04 to 2026-12-18 | Cboe indices at 09:55 (`VIX`, ...) and 15:50 (`VIX_pm`, ...); previous-day settlement and days to expiry of the first three VX futures with at least 6 days left (`prior1-3`, `dte1-3`); previous-day S&P 500 weight of the ten largest companies and sum of squared weights (`top10`, `hhi`); ES at 15:56 (`pm1`) and at 10:01 next session (`exit1`); `exit` = next session |
| `data/closing_activity.csv` | from 2017 | ES one-minute bars 15:25-15:54: volume, signed volume share (`pressure`), log return, realised volatility |
| `data/execution.csv` | 2022-01-03 to 2026-12-18 | ES contract, entry time and price, prices at 00:00 and 08:26, `fee_bp` (costs) |
| `expected/` | | our sessions and summary, for the check (frozen copy of `results/`; `python working/hhr.py` compares sessions against it) |

Prices are the opens of ES one-minute bars. On half days the index values are from 12:50 and the entry is at 12:56. Implied-correlation indices are missing until 2021-05-24 (`COR3M`) and until 2022-03-18 (all other `COR*` columns); a missing input counts as neutral. 2025-11-26 has no exit price and is left out.

To check the inputs independently, rebuild them from the team's raw files (ES and VX one-minute bars and statistics, five-minute index history, daily S&P 500 weights). 

## Other scripts and files
- `working/eda.py` prints a plain-text summary of the three CSVs and saves it to `results/eda.md`.
- `results/half_years.csv` (written by `working/hhr.py`) has mean bp, trade count and Sharpe per half-year for each rule.
- `requirements-lock.txt` has the exact versions the frozen `expected/` files were made with (Python 3.14). `requirements-research.txt` is for the pattern scripts.

## Folders
| Folder | What is in it |
|---|---|
| `working/` | What we rely on. `hhr.py` the strategy, `targets.py` exact trade returns, `benchmarks.py` models R0 to R3, `evaluation.py` comparisons with uncertainty, `eda.py` data summary, `fetch_history.py` free price history |
| `tested/` | `experiment_history.py`: plain rules on 2012-2021, result weak. Kept for the crash-limit test. `patterns_1_data.py` to `patterns_6_charts.py`: recurring patterns in the last 30 minutes, one script per step, no gain over R1 (`notes/step-16-patterns.md`) |
| `tests/` | Automatic checks for both folders |
| `notes/` | One note per step, with settings fixed in advance and results. File names in older notes are from before the folders existed |

R3a and R3b (Ridge on the exact trade return) gave no gain either. They stay in `working/benchmarks.py` because the comparisons use them.

## Removed experiments
CatBoost, HMM regimes, R1's zero cutoff and models trained on 2012-2020 gave no improvement and were deleted. Results are in `notes/` (steps 8 to 11 and 15). To get a script back: `git checkout 7bc14af -- tested working/ledger.py tests`.
