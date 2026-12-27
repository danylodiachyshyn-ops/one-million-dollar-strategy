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

## Result: rejected
Common window 2022-04-01 to 2026-11-11, seed 0:
- R0 314 trades, 9.0 bp, Sharpe 1.46. R1 224 trades, 16.6 bp, Sharpe 2.28. R3a 207 trades, 12.2 bp, Sharpe 1.46.
- 10:01 label: 2 states 222 trades, 15.7 bp, Sharpe 2.07. 3 states 215 trades, 13.2 bp, Sharpe 1.67.
- Execution label: 2 states 212 trades, 12.5 bp, Sharpe 1.56. 3 states 208 trades, 12.8 bp, Sharpe 1.56.
- Drawdown -2.8% for all four.

Rule 1 fails: main version against R1 -0.21 bp per session (-0.54 to 0.00). Only 4 trades differ from R1 (1 added, -190 bp; 3 dropped, mean +17 bp), so this shows no gain; it does not prove harm.
3 states against R1: -0.76 (-1.41 to -0.30), worse.
Execution label against R3a: +0.11 (-0.08 to 0.35) and +0.11 (-0.14 to 0.37). Small, within noise, and still no better than R0 per session (-0.15).
Seeds 0 to 4: 2 states 2.06 to 2.07; 3 states 1.65 to 1.82 (10:01 label).

Stability: 2 states are steady (78 switches in 1246 days; after a refit 97.8% of past days keep their state, worst month 80.1%). 3 states are not (93.8%, worst month 26.9%).
The regimes are real but add little: the inputs (VIX, VIX9D, VVIX, realised volatility) are already in R1's 44, and rule 2 already selects nervous days.

Only an additive use was tested. A model that changes its weights by regime (C3 in the plan) was not, and there is no sign here that it would pay.

Files: `hmm.py`, `regimes.py`, `experiment_hmm.py` (30 s, writes `results/ledger_hmm.csv`), `tests/test_hmm.py` (likelihood and filter against brute force over all state paths, known states recovered, EM improves, scrambled future leaves scores unchanged).
