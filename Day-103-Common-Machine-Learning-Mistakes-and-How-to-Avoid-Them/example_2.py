# Day 103 · Common Machine Learning Mistakes (and How to Avoid Them) — Mistakes 3 and 18: shuffled time series and duplicates across splits
# Run: python example_2.py

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
t = np.arange(2000)
y = np.cumsum(rng.normal(0, 1, 2000)) + 50                    # a random-walk price
X = np.column_stack([t, np.sin(t / 50)])
rf = RandomForestRegressor(n_estimators=100, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)  # ❌ shuffled
print(f"❌ shuffled split R² = {rf.fit(Xtr, ytr).score(Xte, yte):.3f} (it interpolates between neighbouring days)")
print(f"✅ time split R²     = {rf.fit(X[:1600], y[:1600]).score(X[1600:], y[1600:]):.3f} (real forecasting is HARD)")
df = pd.DataFrame(rng.normal(size=(500, 5))); df = pd.concat([df, df.sample(200, random_state=0)])   # 200 duplicated rows
tr, te = train_test_split(df, random_state=0)
print("duplicate rows shared between train and test:", len(pd.merge(tr.drop_duplicates(), te.drop_duplicates())))
