# Day 065 · Gaussian Mixture Models and the EM Algorithm — Choosing K with BIC, and density-based anomaly detection
# Run: python example_3.py

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

X, _ = make_blobs(n_samples=900, centers=3, cluster_std=[0.5, 1.0, 1.5], random_state=4)
for k in range(1, 7):
    g = GaussianMixture(k, random_state=0).fit(X)
    print(f"K={k}: BIC={g.bic(X):8.1f}  AIC={g.aic(X):8.1f}")
best = GaussianMixture(3, random_state=0).fit(X)
scores = best.score_samples(X)                       # log-density of each point
threshold = np.percentile(scores, 1)
new_points = np.array([[0, 0], [20, 20]])
print("log-density of new points:", best.score_samples(new_points).round(1), "| anomaly threshold:", round(threshold, 1))
print("samples generated from the model:\n", best.sample(3)[0].round(2))
