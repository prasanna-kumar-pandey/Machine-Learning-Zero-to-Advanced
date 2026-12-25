# Day 029 · Feature Engineering — Domain features improve a model (electrical example)
# Run: python example_3.py

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(2)
n = 1500
P = rng.uniform(1, 100, n)          # active power, kW
Q = rng.uniform(0, 80, n)           # reactive power, kVAR
V = rng.uniform(400, 440, n)        # line voltage
current = np.sqrt(P ** 2 + Q ** 2) * 1000 / (np.sqrt(3) * V) + rng.normal(0, 1, n)   # what we want to predict
raw = np.column_stack([P, Q, V])
eng = np.column_stack([P, Q, V, np.sqrt(P ** 2 + Q ** 2) / V])                        # domain feature: S/V
for name, X in [("raw P, Q, V", raw), ("+ apparent power / V", eng)]:
    lr = cross_val_score(LinearRegression(), X, current, cv=5, scoring="r2").mean()
    rf = cross_val_score(RandomForestRegressor(n_estimators=100, random_state=0), X, current, cv=5, scoring="r2").mean()
    print(f"{name:<22} Linear R²={lr:.4f} | RandomForest R²={rf:.4f}")
