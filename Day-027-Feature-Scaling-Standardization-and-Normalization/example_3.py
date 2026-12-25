# Day 027 · Feature Scaling: Standardization and Normalization — Gradient descent converges faster on scaled data
# Run: python example_3.py

import numpy as np

rng = np.random.default_rng(0)
X = np.column_stack([rng.uniform(0, 1, 500), rng.uniform(0, 1000, 500)])
y = 3 * X[:, 0] + 0.002 * X[:, 1] + rng.normal(0, 0.1, 500)

def gd(X, y, lr, steps=5000):
    Xb = np.column_stack([np.ones(len(X)), X]); w = np.zeros(3)
    for i in range(steps):
        w -= lr * 2 / len(X) * Xb.T @ (Xb @ w - y)
        if np.mean((Xb @ w - y) ** 2) < 0.011:
            return i + 1
    return f">{steps} (MSE {np.mean((Xb @ w - y) ** 2):.3f})"

Xs = (X - X.mean(0)) / X.std(0)
print("unscaled: steps to converge =", gd(X, y, lr=1e-6))
print("scaled  : steps to converge =", gd(Xs, y, lr=0.1))
