# Day 044 · K-Nearest Neighbors (KNN) — The curse of dimensionality and KNN regression
# Run: python example_3.py

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

rng = np.random.default_rng(0)
for d in [2, 10, 100, 1000]:
    P = rng.random((500, d))
    dist = np.linalg.norm(P[1:] - P[0], axis=1)
    print(f"d={d:<5} nearest/farthest distance ratio = {dist.min() / dist.max():.3f}  (close to 1 = everything is equally far)")
x = np.sort(rng.uniform(0, 10, 80)).reshape(-1, 1); y = np.sin(x).ravel() + rng.normal(0, 0.2, 80)
for k in [1, 7, 40]:
    print(f"KNN regression k={k:<3} train R² = {KNeighborsRegressor(k).fit(x, y).score(x, y):.3f}")
