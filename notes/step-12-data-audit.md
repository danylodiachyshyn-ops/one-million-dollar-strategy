# Step 12: audit of the unused files in data/, and where to get more

## Files we have
- `VX_statistics_daily`: official open interest (OI) and cleared volume per VX contract. Rows 2018-11-05 to 2026-11-11, OI from 2021-10-15. The OI on a row is that day's final figure, so only `prev_open_interest` may be used at 15:55. It exists for all 314 gated nights. Usable. Cleared volume is missing on about 20% of rows in 2022-2025; same-day rule applies too.
- `VX_oi_daily`: same OI, plus screen and spread volume, 2019-12-30 to 2025-10-30. Full-day volumes: only the previous day may be used.
- `VX_oi_minute`: 2021-10-18 to 2025-10-29, 239 of 314 gated nights. Prices and volume are usable. `open_interest`, `d_oi`, `oi_low`, `oi_high` must NOT be used: on all 2026 contract-days the last minute equals that day's official OI, so the final figure was spread over the minutes. The 15:50 change correlates 0.975 with the final daily change. This is look-ahead.
- `friday_entry_trades`: Bitcoin options (all 394,138 rows BTC), Fridays 2024-11-22 to 2026-12-18. Nothing to do with ES; cannot check our entries or costs.
- Check on existing inputs: `prior1` against the VX price at 15:59 the day before, 1004 days: median difference 0.026 points, 95% within 0.08.

## Sources (vendor pages read 2026-12-28 unless noted)
- The team's raw files named in the README (ES and VX one-minute bars, five-minute index history, S&P weights).
- Databento: ES from 2010-06-06, VX from 2018-11-04, trades and one-minute bars. Pay as you go, $125 sign-up credit (valid 6 months). $/GB not on the pages.
- PiTrading: one-minute NYSE advancers, decliners (1998), up and down volume (2000), TICK, TRIN (2001). $179 for the set.
- FirstRate Data: intraday VIX family, COR1M, COR3M (index bundle only). Price and start dates not on the page read. A search summary gives VIX9D from 2013-10, VVIX from 2012-03, COR3M from 2022-07 (later than ours).
- Cboe daily files: page refused access, not checked.
