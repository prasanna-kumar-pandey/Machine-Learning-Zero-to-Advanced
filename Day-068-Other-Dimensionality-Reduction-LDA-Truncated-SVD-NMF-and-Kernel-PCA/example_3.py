# Day 068 · Other Dimensionality Reduction: LDA, Truncated SVD, NMF and Kernel PCA — Kernel PCA on circles, and random projection
# Run: python example_3.py

import numpy as np
from sklearn.datasets import make_circles
from sklearn.decomposition import PCA, KernelPCA
from sklearn.linear_model import LogisticRegression
from sklearn.random_projection import GaussianRandomProjection
from sklearn.metrics import pairwise_distances

X, y = make_circles(500, factor=0.3, noise=0.05, random_state=0)
for name, red in [("PCA", PCA(1)), ("KernelPCA rbf", KernelPCA(1, kernel="rbf", gamma=10))]:
    Z = red.fit_transform(X)
    print(f"{name:<14} 1 component -> linear accuracy {LogisticRegression().fit(Z, y).score(Z, y):.3f}")
Xh = np.random.default_rng(0).normal(size=(200, 5000))
Z = GaussianRandomProjection(n_components=500, random_state=0).fit_transform(Xh)
d1, d2 = pairwise_distances(Xh)[np.triu_indices(200, 1)], pairwise_distances(Z)[np.triu_indices(200, 1)]
print("random projection 5000 -> 500 dims, distance ratio mean ± sd:", (d2 / d1).mean().round(3), "±", (d2 / d1).std().round(3))
