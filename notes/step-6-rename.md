# Step 6: naming fix

Plan v2 used B0, B1, B2 for the benchmarks and B1 to B4 for the model components. To avoid the clash:
- R0 filters only (was B0), R1 original HHR (was B1), R2 averaged HHR (was B2), R3a and R3b Ridge on the execution label (was B3a, B3b).
- B1 Ridge, B2 CatBoost, B3 XGBoost, B4 HMM are kept for the components.
Plan v2 test names: A0 = R0, R1, R2. A1 = R3a, R3b.

Only names changed: `benchmarks.py` functions `r0, r1, r2, r3a, r3b`, the model labels in its output, and `tests/test_benchmarks.py`. Numbers are identical. Earlier notes (`step-5a` to `step-5d`) keep the old names on purpose, as a record.
