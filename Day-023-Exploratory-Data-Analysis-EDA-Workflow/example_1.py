# Day 023 · Exploratory Data Analysis (EDA) Workflow — Automated EDA report function
# Run: python example_1.py

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

def eda_report(df, target):
    print(f"Shape: {df.shape} | duplicates: {df.duplicated().sum()} | missing cells: {df.isna().sum().sum()}")
    print("Target distribution:\n", df[target].value_counts(normalize=True).round(3).to_string())
    num = df.select_dtypes("number").drop(columns=target)
    summary = pd.DataFrame({"mean": num.mean(), "std": num.std(), "skew": num.skew(),
                            "outliers_%": ((num - num.mean()).abs() > 3 * num.std()).mean() * 100,
                            "corr_target": num.corrwith(df[target])})
    print("\nMost informative features:")
    print(summary.reindex(summary.corr_target.abs().sort_values(ascending=False).index).head(6).round(3))
    print("\nHighly skewed (|skew| > 2):", list(summary.index[summary["skew"].abs() > 2])[:5])

df = load_breast_cancer(as_frame=True).frame
eda_report(df, "target")
