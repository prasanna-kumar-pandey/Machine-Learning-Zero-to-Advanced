# Day 098 · Monitoring Models in Production: Data Drift and Concept Drift — A data-quality monitor for incoming batches
# Run: python example_3.py

import numpy as np
import pandas as pd

EXPECTED = {"temp_c": (-10, 55), "load_kw": (0, 5000), "voltage_v": (200, 260)}
def check_batch(df, reference):
    issues = []
    for col, (lo, hi) in EXPECTED.items():
        if col not in df:
            issues.append(f"missing column {col}"); continue
        miss = df[col].isna().mean()
        if miss > 0.05: issues.append(f"{col}: {miss:.0%} missing")
        out = ((df[col] < lo) | (df[col] > hi)).mean()
        if out > 0.01: issues.append(f"{col}: {out:.0%} out of range [{lo}, {hi}]")
        shift = abs(df[col].mean() - reference[col].mean()) / reference[col].std()
        if shift > 1: issues.append(f"{col}: mean shifted by {shift:.1f} standard deviations")
    return issues or ["✅ batch OK"]

rng = np.random.default_rng(0)
ref = pd.DataFrame({"temp_c": rng.normal(30, 5, 1000), "load_kw": rng.normal(1200, 300, 1000), "voltage_v": rng.normal(230, 4, 1000)})
good = ref.sample(200, random_state=1)
bad = good.copy(); bad["load_kw"] = bad["load_kw"] * 1000; bad.loc[bad.index[:30], "temp_c"] = np.nan   # units bug + missing values
print("good batch:", check_batch(good, ref))
print("bad batch :", check_batch(bad, ref))
