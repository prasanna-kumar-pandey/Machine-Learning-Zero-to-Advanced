# Day 064 · DBSCAN and Density-Based Clustering — HDBSCAN copes with different densities
# Run: python example_3.py

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import adjusted_rand_score

rng = np.random.default_rng(0)
dense = rng.normal([0, 0], 0.2, (300, 2))
sparse = rng.normal([4, 4], 1.0, (300, 2))
X = np.vstack([dense, sparse]); y = np.repeat([0, 1], 300)
for eps in [0.15, 0.5]:
    lab = DBSCAN(eps=eps, min_samples=10).fit_predict(X)
    print(f"DBSCAN eps={eps:<5} clusters={len(set(lab)) - (-1 in lab)} noise={(lab == -1).sum():<4} ARI={adjusted_rand_score(y, lab):.3f}")
lab = HDBSCAN(min_cluster_size=20).fit_predict(X)
print(f"HDBSCAN           clusters={len(set(lab)) - (-1 in lab)} noise={(lab == -1).sum():<4} ARI={adjusted_rand_score(y, lab):.3f}")
