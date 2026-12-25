# Day 066 · Principal Component Analysis (PCA) — PCA from scratch vs sklearn
# Run: python example_1.py

import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X = StandardScaler().fit_transform(load_iris().data)
C = np.cov(X, rowvar=False)
vals, vecs = np.linalg.eigh(C)
order = np.argsort(vals)[::-1]; vals, vecs = vals[order], vecs[:, order]
Z_scratch = X @ vecs[:, :2]
print("explained variance ratio (scratch):", (vals / vals.sum()).round(4))
pca = PCA(n_components=2).fit(X)
print("explained variance ratio (sklearn):", pca.explained_variance_ratio_.round(4))
print("same projection (up to sign):", np.allclose(np.abs(Z_scratch), np.abs(pca.transform(X))))
print("PC1 loadings (how much each feature contributes):", dict(zip(load_iris().feature_names, pca.components_[0].round(3).tolist())))
