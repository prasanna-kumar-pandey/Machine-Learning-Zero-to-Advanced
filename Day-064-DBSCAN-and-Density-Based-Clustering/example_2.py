# Day 064 · DBSCAN and Density-Based Clustering — Choosing eps with a k-distance curve
# Run: python example_2.py

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs
from sklearn.neighbors import NearestNeighbors

X, _ = make_blobs(n_samples=600, centers=4, cluster_std=0.6, random_state=2)
k = 5
d, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
kd = np.sort(d[:, -1])
knee = kd[np.argmax(np.diff(kd, 2)) + 1]
print("k-distance percentiles:", np.percentile(kd, [50, 90, 95, 99]).round(3), "| knee ≈", round(knee, 3))
for eps in [0.2, 0.4, round(knee, 2), 1.5]:
    lab = DBSCAN(eps=eps, min_samples=k).fit_predict(X)
    print(f"eps={eps:<5} clusters={len(set(lab)) - (-1 in lab):<3} noise={(lab == -1).sum()}")
