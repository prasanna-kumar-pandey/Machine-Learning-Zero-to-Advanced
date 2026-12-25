# Day 048 · Decision Trees: How They Split — A decision tree from scratch with Gini
# Run: python example_1.py

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - (p ** 2).sum()

def best_split(X, y):
    best = (None, None, gini(y))
    for f in range(X.shape[1]):
        for t in np.unique(X[:, f]):
            left = X[:, f] <= t
            if left.all() or (~left).all():
                continue
            w = (left.mean() * gini(y[left]) + (~left).mean() * gini(y[~left]))
            if w < best[2]:
                best = (f, t, w)
    return best

def build(X, y, depth=0, max_depth=3):
    f, t, _ = best_split(X, y)
    if depth == max_depth or f is None or gini(y) == 0:
        return int(np.bincount(y).argmax())
    left = X[:, f] <= t
    return (f, t, build(X[left], y[left], depth + 1, max_depth), build(X[~left], y[~left], depth + 1, max_depth))

def predict_one(node, x):
    while isinstance(node, tuple):
        f, t, l, r = node
        node = l if x[f] <= t else r
    return node

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
tree = build(X_tr, y_tr)
print("root split: feature", tree[0], "<=", tree[1])
print("test accuracy:", np.mean([predict_one(tree, x) == t for x, t in zip(X_te, y_te)]).round(3))
