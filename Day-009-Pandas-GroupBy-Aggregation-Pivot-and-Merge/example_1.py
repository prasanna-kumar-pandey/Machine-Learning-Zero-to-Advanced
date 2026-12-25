# Day 009 · Pandas GroupBy, Aggregation, Pivot and Merge — GroupBy and named aggregations
# Run: python example_1.py

import pandas as pd
import numpy as np

rng = np.random.default_rng(0)
df = pd.DataFrame({"branch": rng.choice(["EE", "CS", "ME"], 60),
                   "year": rng.choice([1, 2, 3, 4], 60),
                   "cgpa": rng.normal(8, 0.8, 60).clip(5, 10).round(2)})
print(df.groupby("branch")["cgpa"].mean().round(2))
summary = df.groupby("branch").agg(avg=("cgpa", "mean"), best=("cgpa", "max"), students=("cgpa", "size"))
print(summary.round(2))
df["branch_avg"] = df.groupby("branch")["cgpa"].transform("mean")
df["above_branch_avg"] = df["cgpa"] > df["branch_avg"]
print(df.head().round(2))
