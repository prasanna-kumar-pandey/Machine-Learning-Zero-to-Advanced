# Day 014 · Linear Algebra for ML: Matrices, Eigenvalues and SVD — Eigenvalues of a covariance matrix (the core of PCA)
# Run: python example_2.py

import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(0, 3, 500)
data = np.column_stack([x, 0.8 * x + rng.normal(0, 1, 500)])   # correlated 2D data
C = np.cov(data, rowvar=False)
vals, vecs = np.linalg.eigh(C)                                  # eigh: for symmetric matrices
order = vals.argsort()[::-1]
vals, vecs = vals[order], vecs[:, order]
print("covariance matrix:\n", C.round(2))
print("eigenvalues (variance along each axis):", vals.round(2))
print("principal direction:", vecs[:, 0].round(3), "| explains", (vals[0] / vals.sum() * 100).round(1), "% of the variance")
v = vecs[:, 0]
print("check Av = λv:", np.allclose(C @ v, vals[0] * v))
