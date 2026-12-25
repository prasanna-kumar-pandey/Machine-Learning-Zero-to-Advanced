# Day 050 · Handling Imbalanced Data — SMOTE from scratch
# Run: python example_2.py

import numpy as np
from sklearn.neighbors import NearestNeighbors

def smote(X_min, n_new, k=5, seed=0):
    rng = np.random.default_rng(seed)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_min)
    _, idx = nn.kneighbors(X_min)
    out = []
    for _ in range(n_new):
        i = rng.integers(len(X_min)); j = idx[i, rng.integers(1, k + 1)]
        out.append(X_min[i] + rng.random() * (X_min[j] - X_min[i]))     # a random point on the line between them
    return np.array(out)

rng = np.random.default_rng(1)
X_min = rng.normal([3, 3], 0.6, (20, 2))
synthetic = smote(X_min, 80)
print("minority before:", len(X_min), "| synthetic created:", len(synthetic))
print("original mean:", X_min.mean(0).round(2), "| synthetic mean:", synthetic.mean(0).round(2), "-> same region, new points")
