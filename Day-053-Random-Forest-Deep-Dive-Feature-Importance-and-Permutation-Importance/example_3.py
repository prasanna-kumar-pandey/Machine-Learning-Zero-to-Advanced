# Day 053 · Random Forest Deep Dive: Feature Importance and Permutation Importance — Drop-column importance and correlated features
# Run: python example_3.py

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(1)
n = 1000
temp = rng.normal(30, 5, n)
temp_copy = temp + rng.normal(0, 0.3, n)                  # an almost-duplicate sensor
hour = rng.uniform(0, 24, n)
load = 5 * temp + 30 * np.sin(hour / 24 * 2 * np.pi) + rng.normal(0, 5, n)
X = np.column_stack([temp, temp_copy, hour]); names = ["temp", "temp_copy", "hour"]
rf = RandomForestRegressor(n_estimators=200, random_state=0)
base = cross_val_score(rf, X, load, cv=3).mean()
perm = permutation_importance(rf.fit(X, load), X, load, n_repeats=5, random_state=0).importances_mean
for j, nm in enumerate(names):
    drop = base - cross_val_score(rf, np.delete(X, j, axis=1), load, cv=3).mean()
    print(f"{nm:<10} permutation={perm[j]:.3f}  drop-column={drop:.4f}")
print("Each temperature sensor looks unimportant when dropped, because the other one covers for it.")
