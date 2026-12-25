# Day 044 · K-Nearest Neighbors (KNN) — KNN from scratch
# Run: python example_1.py

import numpy as np
from collections import Counter
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class KNNScratch:
    def __init__(self, k=5):
        self.k = k
    def fit(self, X, y):
        self.X, self.y = X, y
        return self
    def predict(self, Xq):
        d = np.sqrt(((Xq[:, None, :] - self.X[None, :, :]) ** 2).sum(-1))   # all distances at once
        nearest = np.argsort(d, axis=1)[:, :self.k]
        return np.array([Counter(self.y[row]).most_common(1)[0][0] for row in nearest])

from sklearn.neighbors import KNeighborsClassifier
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=7)
sc = StandardScaler().fit(X_tr)
for k in [1, 3, 5, 15, 51]:
    acc = (KNNScratch(k).fit(sc.transform(X_tr), y_tr).predict(sc.transform(X_te)) == y_te).mean()
    sk = KNeighborsClassifier(k).fit(sc.transform(X_tr), y_tr).score(sc.transform(X_te), y_te)
    print(f"k={k:<3} scratch accuracy={acc:.3f} | sklearn={sk:.3f}")
