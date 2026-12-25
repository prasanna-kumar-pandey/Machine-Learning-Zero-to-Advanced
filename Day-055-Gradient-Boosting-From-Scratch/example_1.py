# Day 055 · Gradient Boosting (From Scratch) — Gradient boosting regression from scratch
# Run: python example_1.py

import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
X = np.sort(rng.uniform(0, 10, 300)).reshape(-1, 1)
y = np.sin(X.ravel()) * 3 + X.ravel() * 0.5 + rng.normal(0, 0.4, 300)
X_te = np.linspace(0, 10, 200).reshape(-1, 1); y_true = np.sin(X_te.ravel()) * 3 + X_te.ravel() * 0.5

class GradientBoostingScratch:
    def __init__(self, n=100, lr=0.1, depth=2):
        self.n, self.lr, self.depth = n, lr, depth
    def fit(self, X, y):
        self.f0 = y.mean(); F = np.full(len(y), self.f0); self.trees = []
        for _ in range(self.n):
            residual = y - F                                     # the negative gradient of ½(y−F)²
            tree = DecisionTreeRegressor(max_depth=self.depth).fit(X, residual)
            F += self.lr * tree.predict(X); self.trees.append(tree)
        return self
    def predict(self, X):
        return self.f0 + self.lr * sum(t.predict(X) for t in self.trees)

for n in [1, 10, 50, 200]:
    m = GradientBoostingScratch(n=n).fit(X, y)
    print(f"{n:>3} trees: test RMSE = {np.sqrt(np.mean((m.predict(X_te) - y_true) ** 2)):.3f}")
