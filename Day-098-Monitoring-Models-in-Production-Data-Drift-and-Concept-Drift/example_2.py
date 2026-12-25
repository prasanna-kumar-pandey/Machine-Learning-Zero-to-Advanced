# Day 098 · Monitoring Models in Production: Data Drift and Concept Drift — Monitoring model performance over time with delayed labels
# Run: python example_2.py

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(1)
def month_data(m, n=800):
    X = rng.normal(size=(n, 3)); X[:, 0] += 0.15 * max(0, m - 6)           # drift begins in month 7
    w = np.array([1.5, -1.0, 0.5]) if m < 9 else np.array([0.2, -1.0, 1.8])   # concept drift in month 9
    return X, (X @ w + rng.normal(0, 0.5, n) > 0).astype(int)

X0, y0 = month_data(0)
model = LogisticRegression().fit(X0, y0)
rows = []
for m in range(1, 13):
    X, y = month_data(m)
    rows.append({"month": m, "feature0_mean": X[:, 0].mean().round(2), "positive_rate_predicted": model.predict(X).mean().round(2),
                 "accuracy": round(model.score(X, y), 3)})
df = pd.DataFrame(rows)
df["alert"] = np.where(df.accuracy < 0.85, "🚨 retrain", "")
print(df.to_string(index=False))
