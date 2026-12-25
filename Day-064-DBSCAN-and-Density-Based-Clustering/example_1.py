# Day 064 · DBSCAN and Density-Based Clustering — DBSCAN on moons with noise
# Run: python example_1.py

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

X, y = make_moons(n_samples=500, noise=0.07, random_state=0)
X = np.vstack([X, np.random.default_rng(0).uniform(-1.5, 2.5, (20, 2))])     # add 20 noise points
y = np.concatenate([y, -np.ones(20, int)])
db = DBSCAN(eps=0.2, min_samples=5).fit(X)
labels = db.labels_
print("clusters found:", len(set(labels)) - (-1 in labels), "| noise points:", (labels == -1).sum())
print("ARI on the real points: DBSCAN =", round(adjusted_rand_score(y[:500], labels[:500]), 3),
      "| KMeans =", round(adjusted_rand_score(y[:500], KMeans(2, n_init=10, random_state=0).fit_predict(X)[:500]), 3))
