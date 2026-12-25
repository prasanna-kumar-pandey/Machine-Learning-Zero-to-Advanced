# Day 016 · Optimization: Gradient Descent and Its Variants — Batch vs mini-batch vs stochastic on linear regression
# Run: python example_3.py

import numpy as np

rng = np.random.default_rng(1)
X = rng.normal(size=(2000, 3))
y = X @ np.array([2.0, -1.0, 0.5]) + 3 + rng.normal(0, 0.1, 2000)
Xb = np.column_stack([np.ones(len(X)), X])

def train(batch_size, epochs=20, lr=0.05):
    w = np.zeros(4)
    updates = 0
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for start in range(0, len(X), batch_size):
            b = idx[start:start + batch_size]
            g = 2 / len(b) * Xb[b].T @ (Xb[b] @ w - y[b])
            w -= lr * g; updates += 1
    return w, np.mean((Xb @ w - y) ** 2), updates

for name, bs in [("batch", 2000), ("mini-batch 64", 64), ("stochastic (1)", 1)]:
    w, mse, n = train(bs, lr=0.05 if bs > 1 else 0.005)
    print(f"{name:<15} weights={w.round(3)}  MSE={mse:.4f}  updates={n}")
