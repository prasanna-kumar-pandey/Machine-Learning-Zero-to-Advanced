# Day 062 · K-Means Clustering — K-Means from scratch
# Run: python example_1.py

import numpy as np
from sklearn.datasets import make_blobs

def kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for it in range(iters):
        labels = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)    # assign step
        newC = np.array([X[labels == j].mean(0) if (labels == j).any() else C[j] for j in range(k)])   # update step
        if np.allclose(newC, C):
            break
        C = newC
    inertia = ((X - C[labels]) ** 2).sum()
    return labels, C, inertia, it + 1

X, y_true = make_blobs(n_samples=600, centers=4, cluster_std=0.9, random_state=3)
labels, C, inertia, iters = kmeans(X, 4)
print(f"converged in {iters} iterations, inertia = {inertia:.1f}")
print("cluster sizes:", np.bincount(labels), "| centroids:\n", C.round(2))
