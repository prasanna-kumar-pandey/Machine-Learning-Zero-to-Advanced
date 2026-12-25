# Day 025 · Outlier Detection and Treatment — Treatment: removal, capping and log transform
# Run: python example_2.py

import numpy as np
import pandas as pd
from scipy import stats

rng = np.random.default_rng(1)
income = pd.Series(np.exp(rng.normal(10.5, 0.6, 1000)))       # log-normal incomes
print(f"raw:        skew={income.skew():6.2f}  max={income.max():12,.0f}")
capped = income.clip(*income.quantile([0.01, 0.99]))
print(f"winsorised: skew={capped.skew():6.2f}  max={capped.max():12,.0f}")
logged = np.log1p(income)
print(f"log1p:      skew={logged.skew():6.2f}")
q1, q3 = income.quantile([0.25, 0.75])
kept = income[(income >= q1 - 1.5 * (q3 - q1)) & (income <= q3 + 1.5 * (q3 - q1))]
print(f"IQR removal kept {len(kept)}/{len(income)} rows")
print("winsorize from scipy:", stats.mstats.winsorize(income.values, limits=[0.01, 0.01]).max().round(0))
