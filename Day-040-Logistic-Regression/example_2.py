# Day 040 · Logistic Regression — sklearn LogisticRegression and odds ratios
# Run: python example_2.py

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 1000
hours = rng.uniform(0, 10, n); attendance = rng.uniform(40, 100, n)
logit = -9 + 0.8 * hours + 0.07 * attendance
passed = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X = np.column_stack([hours, attendance])
m = LogisticRegression().fit(X, passed)
print("weights:", m.coef_.round(3), "bias:", m.intercept_.round(3))
print(pd.Series(np.exp(m.coef_[0]), index=["hours", "attendance"]).round(3).to_string(), "<- odds multiplier per unit")
for h, a in [(2, 60), (6, 85), (9, 95)]:
    print(f"study {h}h with {a}% attendance -> P(pass) = {m.predict_proba([[h, a]])[0, 1]:.2f}")
