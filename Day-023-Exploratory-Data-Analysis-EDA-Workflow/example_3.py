# Day 023 · Exploratory Data Analysis (EDA) Workflow — Multicollinearity check
# Run: python example_3.py

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

X = load_breast_cancer(as_frame=True).data
corr = X.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
pairs = upper.stack().sort_values(ascending=False)
print("Most correlated feature pairs (redundant information):")
print(pairs.head(8).round(3).to_string())
to_drop = [c for c in upper.columns if (upper[c] > 0.95).any()]
print(f"\n{len(to_drop)} features to drop if we keep one of each pair with r > 0.95:", to_drop[:6], "...")
