# Day 062 · K-Means Clustering — Elbow method and silhouette score
# Run: python example_2.py

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score, davies_bouldin_score

X, _ = make_blobs(n_samples=800, centers=5, cluster_std=1.0, random_state=7)
print(f"{'k':>2} {'inertia':>9} {'silhouette':>10} {'davies-bouldin':>14}")
sil = {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    sil[k] = silhouette_score(X, km.labels_)
    print(f"{k:>2} {km.inertia_:>9.0f} {sil[k]:>10.3f} {davies_bouldin_score(X, km.labels_):>14.3f}")
print(f"The silhouette peaks at k={max(sil, key=sil.get)} (the data was generated with 5 clusters).")
