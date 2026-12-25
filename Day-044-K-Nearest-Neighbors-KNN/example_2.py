# Day 044 · K-Nearest Neighbors (KNN) — Choosing k with cross-validation
# Run: python example_2.py

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
results = {}
for k in range(1, 40, 2):
    for w in ["uniform", "distance"]:
        pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights=w))
        results[(k, w)] = cross_val_score(pipe, X, y, cv=10).mean()
best = max(results, key=results.get)
print("best (k, weights):", best, "accuracy:", round(results[best], 4))
for k in [1, 5, 11, 25, 39]:
    print(f"k={k:<3} uniform={results[(k, 'uniform')]:.4f} distance={results[(k, 'distance')]:.4f}")
