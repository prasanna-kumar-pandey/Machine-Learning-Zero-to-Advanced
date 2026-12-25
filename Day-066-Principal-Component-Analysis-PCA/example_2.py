# Day 066 · Principal Component Analysis (PCA) — How many components? Cumulative variance on digits
# Run: python example_2.py

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
pca = PCA().fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)
for target in [0.5, 0.8, 0.9, 0.95, 0.99]:
    print(f"{target:.0%} of the variance needs {np.searchsorted(cum, target) + 1} of the 64 components")
for k in [5, 10, 20, 40, 64]:
    acc = cross_val_score(make_pipeline(StandardScaler(), PCA(k), LogisticRegression(max_iter=3000)), X, y, cv=3).mean()
    print(f"k={k:<3} accuracy={acc:.4f}")
