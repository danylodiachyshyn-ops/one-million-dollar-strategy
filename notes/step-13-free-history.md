# Step 13: free history from 2012

Fetched by `fetch_history.py` into `data/history/` (not in git).

## Works
- S&P 500 CFD one-minute bars, histdata.com, 2011-01 to 2025-12, 4.37 million bars, 24 hours, no volume. Against our real ES trades 2022-2025 (874 with all prices): correlation of the gross trade return 0.997 (summer), 0.999 (winter), median difference 1.0 / 0.7 bp, CFD 0.4 to 0.7 bp higher on average. The clock is New York time: read as fixed EST the summer correlation falls to 0.77.
- Rule 1 rebuilt from it agrees with ours on 99.4% of 1056 days (2021-2025).
- Days with a 15:50 and 15:56 price: 245 to 251 a year in 2012-2018, 229 to 236 in 2019-2021. The 00:00 price is missing on up to 21% of weekdays in 2012-2017.
- FRED: VIX and VIX3M daily closes. Rule 2 with the previous VIX close instead of VIX9D at 15:50 agrees on 86.7% of days (2022-2026): 290 gated nights against 362, 280 shared, 8.8 against 7.9 bp. A stand-in, not the same rule.

## Does not
- Cboe's free files (VIX9D, VVIX, COR, VX futures): the server refuses this country (error 1009). Not worked around.
- Dukascopy: 429 on every request; its help page points to a pay-per-download Amazon bucket.
- ES one-minute bars, closing volume and signed volume: no free source of known origin found.
- S&P weights: a Kaggle set (2000-2024) exists, page could not be read, unchecked.
So R0 can be tested on 2012-2021 with a stand-in for rule 2. R1 cannot: most of its 44 inputs have no free history.

## Learned about our own data
- Holiday trades (open since step 3): the 00:00 and 08:26 prices are from `exit_day` (37 of 49 checked, median difference 0.8 bp, max 5). So these trades are held up to 4 days, not one night.
- `SPX_pm` (named 15:50) is the 15:55 price: median difference to the CFD 0.8 bp at 15:55, 6.8 at 15:50. It is the close of the 15:50-15:55 bar. No look-ahead (entry 15:56), but live there is one minute from signal to order. The morning value (09:55) fits 10:00 best.
