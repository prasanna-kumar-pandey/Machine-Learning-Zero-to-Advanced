# Day 035 · Gradient Descent for Linear Regression (From Scratch) — A LinearRegressionGD class
# Run: python example_1.py

import numpy as np

class LinearRegressionGD:
    def __init__(self, lr=0.05, epochs=1000):
        self.lr, self.epochs = lr, epochs
    def fit(self, X, y):
        n, d = X.shape
        self.w, self.b, self.history = np.zeros(d), 0.0, []
        for _ in range(self.epochs):
            err = X @ self.w + self.b - y
            self.w -= self.lr * 2 / n * X.T @ err
            self.b -= self.lr * 2 / n * err.sum()
            self.history.append((err ** 2).mean())
        return self
    def predict(self, X):
        return X @ self.w + self.b

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 3))
y = X @ np.array([4.0, -2.0, 1.5]) + 10 + rng.normal(0, 0.5, 500)
m = LinearRegressionGD().fit(X, y)
print("weights:", m.w.round(3), "bias:", round(m.b, 3), "(the truth is [4, -2, 1.5], 10)")
print("loss at epochs 0, 10, 50, 999:", [round(float(m.history[i]), 3) for i in [0, 10, 50, 999]])
