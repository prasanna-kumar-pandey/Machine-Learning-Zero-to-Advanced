# Day 007 · Pandas Series and DataFrame Basics — Exploring a real dataset
# Run: python example_2.py

import pandas as pd
from sklearn.datasets import load_wine

wine = load_wine(as_frame=True)
df = wine.frame
print(df.shape)
print(df.head(3).iloc[:, :6])
df.info(memory_usage="deep")
print(df.describe().T.head(6).round(2))
print("target counts:\n", df["target"].value_counts())
print("missing values:", int(df.isna().sum().sum()), "| unique per column:", df.nunique().head(4).to_dict())
