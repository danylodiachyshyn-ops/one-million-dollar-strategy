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

## Verdict: WEAK, not a pass (corrected)
The run below passes by the letter, but it left out three gated nights because the morning price was missing: 2020-03-06, 2020-03-11 and 2020-03-12, the Covid crash, when the feed stopped. They were losing 109, 459 and 417 bp at midnight. Missing prices there are not random, so leaving them out was a flaw in my rule.
Filled with the last price before the gap: 513 trades, 2.7 bp per trade (-1.1 to 6.9), Sharpe 0.28, max drawdown -9.1%. The nights cost -111, -490 and -29 bp.
Filled with the first price after the gap: 2.4 bp (-1.7 to 6.7), Sharpe 0.24, max drawdown -10.8%.
Either way the interval includes zero: positive on average, not proven. 7 of 10 years stay positive.

## The run as it was fixed (three crash nights missing)
2012-2021: 2478 sessions, 510 trades. Net 4.0 bp per trade (90% interval 0.07 to 8.40), 7 of 10 years positive, win rate 58%, Sharpe 0.44, max drawdown -5.2%. Before costs 6.3 bp (2.4 to 10.7).
Gated nights minus other nights: +5.4 bp (1.0 to 10.4) after costs. The other nights lose 1.4 bp after costs.
2012-2016 3.3 bp, 2017-2021 4.4 bp. For comparison, 2022-04 to 2026-11 with the real rule 2: 9.0 bp, Sharpe 1.46.

Read after the run (does not change the verdict)
- The free prices flatter each trade by about 0.34 bp (pipeline check). Taking that off moves the lower end below zero.
- 2020 has 93 of the 510 trades and over half of the total profit.
- 39 sessions had missing prices and were left out. 4 of them were gated: the three above and 2012-12-24 (no midnight price).
- Without 2020: 417 trades, 2.0 bp (-1.4 to 5.6).
These years are now used. They are no longer a clean test for any later change.
