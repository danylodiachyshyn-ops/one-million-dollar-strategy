# Step 14: R0 on 2012-2021, years not used before

## Fixed before the run (only session counts were seen for 2012-2021, no returns)
- Trade: as in our data. Entry 15:56 (12:56 on half days; Friday to a normal Monday: Sunday 18:06). Half out at 00:00, half at 08:26 of the next trading day.
- Rule 1: S&P at 15:55 below the day before. Rule 2: previous day's VIX close at or above the 40th percentile of its past since 2011, updated monthly (stand-in for VIX9D). No R1: its inputs have no free history.
- Costs: 0.59 index points per round trip, the same in every year (0.4646 fee as in early 2022, plus the extra tick on half). In bp this is about 4 in 2012 and 1.5 in 2021, because the index was lower. Also shown before costs.
- Prices: first bar within 5 minutes, else the last close of the 15 minutes before, else the session is left out and counted.
- Pass: mean net bp per trade has a 90% block-bootstrap interval above zero AND at least 6 of 10 years are positive.
  Weak: mean above zero but not a pass. Fail: mean zero or below.
- Second question, does not change the verdict: are gated nights better than the other nights (interval for the difference)?
- One run. Nothing is adjusted afterwards.

## Pipeline check on 2022-2025 (known years)
Correlation with our own net returns above 0.998 in 2022, 2024 and 2025 (2023 has patchy bars).
The price file runs on the New York clock until 2018 and on London time minus 5 hours from 2019 (seen from the 9:30 opening jump in every year). This is corrected in `file_clock`. Step 13 said New York time throughout; that is wrong for 3 to 4 weeks a year from 2019.
