# Day 046 · Support Vector Machines (Linear SVM) — Linear SVM from scratch with hinge loss
# Run: python example_1.py

import numpy as np
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=200, centers=2, cluster_std=1.2, random_state=6)
y = np.where(y == 0, -1, 1)
X = (X - X.mean(0)) / X.std(0)
w, b, C, lr = np.zeros(2), 0.0, 100.0, 0.01
for epoch in range(5000):
    viol = y * (X @ w + b) < 1                               # points inside the margin or on the wrong side
    w -= lr * (w / C - (y[viol, None] * X[viol]).sum(0) / len(y))   # gradient of ½||w||²/C + mean hinge
    b -= lr * (-y[viol].sum() / len(y))
pred = np.sign(X @ w + b)
print("weights:", w.round(3), "bias:", round(b, 3), "| accuracy:", (pred == y).mean())
print("margin width = 2/||w|| =", round(2 / np.linalg.norm(w), 3), "| points on or inside the margin:", int((y * (X @ w + b) <= 1.001).sum()))
from sklearn.svm import SVC
sk = SVC(kernel="linear", C=1).fit(X, y)
print("sklearn SVC weights:", sk.coef_.round(3), "| support vectors:", sk.n_support_.sum(), "-> a similar direction")
