# Day 008 · Pandas Selection, Filtering and Sorting — Sorting, ranking and top-N
# Run: python example_2.py

import pandas as pd
from sklearn.datasets import load_diabetes

df = load_diabetes(as_frame=True, scaled=False).frame
print(df.sort_values(["sex", "target"], ascending=[True, False]).head(4)[["age", "sex", "bmi", "target"]])
print(df.nlargest(3, "bmi")[["age", "bmi", "target"]])
df["target_rank"] = df["target"].rank(ascending=False)
print(df[["target", "target_rank"]].head())
print("patients with bmi above the 90th percentile:", (df.bmi > df.bmi.quantile(0.9)).sum())
