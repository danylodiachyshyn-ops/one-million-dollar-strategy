# HHR: ES overnight rebound after a nervous fall

## Run
```
pip install -r requirements.txt
python hhr.py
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
| `expected/` | | our sessions and summary, for the check |

Prices are the opens of ES one-minute bars. On half days the index values are from 12:50 and the entry is at 12:56. Implied-correlation indices are missing in early 2021; a missing input counts as neutral. 2025-11-26 has no exit price and is left out.

To check the inputs independently, rebuild them from the team's raw files (ES and VX one-minute bars and statistics, five-minute index history, daily S&P 500 weights). 

## Short-volatility test plan, Stage B (`stage_b.py`)
Friday option chain, straddle and iron condor legs, and expiry payoff from Deribit trades. No fees, hedging or ladder steps yet.
```
python test_stage_b.py [friday_entry_trades.parquet] [btc_delivery_prices.csv]
```
Runs the checks (394,138 rows, 109 Fridays, hand-worked payoffs), then prints the legs for three Fridays to inspect by hand. Data stays outside the repo; set `STAGE_B_DATA` to a folder holding `friday_entry_trades.parquet` and `deribit/history/btc_delivery_prices.csv` (default `./data`), or pass the two paths. The real-data check is skipped, with a message, if the parquet is missing. Prices are USD per option, converted from Bitcoin with the median index price in the window; payoff is at the delivery price, ignoring that Deribit pays in Bitcoin.

The condor skips a week when a leg's delta misses its target (0.25 / 0.10) by more than 0.03 (`DELTA_TOL`). On the 109 Fridays that is 37 skips, mostly because the traded strikes are too sparse far out of the money; count them in the results.
