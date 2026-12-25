# Day 001 · What is Machine Learning? — Supervised vs unsupervised on the same data
# Run: python example_3.py

from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
import numpy as np

X, y = make_blobs(n_samples=300, centers=3, random_state=7)
sup = LogisticRegression(max_iter=500).fit(X, y)          # uses the labels y
uns = KMeans(n_clusters=3, n_init=10, random_state=7).fit(X)   # never sees y
print("Supervised accuracy:", round(sup.score(X, y), 3))
# The cluster numbers are arbitrary, so match each cluster to its majority label
mapping = {c: np.bincount(y[uns.labels_ == c]).argmax() for c in range(3)}
agree = np.mean([mapping[c] == t for c, t in zip(uns.labels_, y)])
print("Unsupervised clusters agree with the hidden labels:", round(agree, 3))
