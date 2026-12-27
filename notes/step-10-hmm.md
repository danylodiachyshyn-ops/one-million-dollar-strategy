# Step 10: B4 HMM regime probabilities added to Ridge (test A4)

`hmmlearn` has no package for Python 3.14, so `hmm.py` is our own small Gaussian HMM (numpy only). It gives probabilities from past days only.

## Fixed before the first run
- HMM inputs, all known by 15:55: log VIX, log VIX9D/VIX, log VVIX (15:50 values), log realised volatility 15:25-15:54. Standardised with the training days only.
- Refit each month on all days since 2021-01-04 before that month. Best of 5 random starts by training likelihood, seed 0. States ordered by mean VIX.
- Main version: 2 states. Check: 3 states.
- Use: state probabilities (lowest-VIX state left out), standardised on the training nights, are added to R1's 44 inputs. Same ridge, 126/5 setting, 4 nights left out, gate and score > 0.
- Labels: 10:01 move (control R1) and execution net return (control R3a).
- Window 2022-04-01 to 2026-11-11.
- Keep only if the 2-state version on the 10:01 label (1) beats R1 with the 90% paired interval for mean bp per session above zero, and (2) beats R0 on mean and Sharpe with no worse drawdown.
- Stability, for information: days per state, state switches, share of past days that keep their state after the next monthly refit, and seeds 1 to 4.
