# Day 053 · Random Forest Deep Dive: Feature Importance and Permutation Importance — Permutation importance from scratch
# Run: python example_2.py

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

data = load_diabetes()
X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, random_state=0)
model = RandomForestRegressor(n_estimators=200, random_state=0).fit(X_tr, y_tr)
base = r2_score(y_te, model.predict(X_te))
rng = np.random.default_rng(0)
drops = {}
for j, name in enumerate(data.feature_names):
    scores = []
    for _ in range(10):
        Xp = X_te.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
        scores.append(base - r2_score(y_te, model.predict(Xp)))
    drops[name] = np.mean(scores)
for name, d in sorted(drops.items(), key=lambda kv: -kv[1])[:5]:
    print(f"{name:<5} R² drop when shuffled = {d:.4f}")
