# Day 063 · Hierarchical Clustering — Clustering with a distance threshold instead of k
# Run: python example_3.py

from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import numpy as np

X = StandardScaler().fit_transform(load_iris().data)
for thr in [20, 10, 5, 3]:
    model = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, linkage="ward").fit(X)
    print(f"distance threshold {thr:>2} -> {model.n_clusters_} clusters, sizes {np.bincount(model.labels_)}")
