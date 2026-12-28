# Step 20: trade half size on unfamiliar days

## Fixed before the run
- Why: a regression is least reliable on inputs unlike those it was trained on. A SOM can measure that without using returns.
- Novelty: distance from tonight's 44 inputs to the nearest node, averaged over ten seeds.
- Trade: R1's trades; half size when novelty is above the 80th percentile of the training nights' novelty, else full size.
- Pass: 90% block-bootstrap interval of the Sharpe difference against R1 above zero and drawdown not worse.

## Result: rejected
123 of 251 trades were halved (signal nights are often unfamiliar). Sharpe 2.00 against 2.23, difference -0.23 (-0.49 to -0.01).
Drawdown -2.1% against -2.8%, total return 28.6% against 46.4%. Random halving does at least as well in 80% of 2000 tries.

## Looked at after the run (exploratory, not fixed in advance)
`tested/experiment_som_novelty_check.py`. R1 earned 21.3 bp on the 123 unfamiliar nights and 9.5 bp on the 128 familiar ones
(shuffle p = 0.047, not corrected), higher on unfamiliar nights in 4 of 5 years. Splitting by VIX9D instead gives 16.1 against 14.6 bp.
This is the opposite of what step 20 assumed. It was found after nine looks at SOM, so it is an idea to follow forward, not a rule.

## Count over steps 17-20
8 variants fixed in advance (3 + 3 + 1 + 1), none passed. If none had any real effect, the chance that at least one passed by luck
would have been up to roughly a third. All used years that had been looked at before.

Later check (step 22): this holds only for the exact setting used. Treat it as noise, not a lead.
