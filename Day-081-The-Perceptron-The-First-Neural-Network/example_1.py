# Day 081 · The Perceptron: The First Neural Network — Perceptron from scratch: AND, OR and the XOR failure
# Run: python example_1.py

import numpy as np

def train_perceptron(X, y, epochs=20, lr=0.1):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        for xi, yi in zip(X, y):
            pred = int(w @ xi + b > 0)
            w += lr * (yi - pred) * xi
            b += lr * (yi - pred)
    return w, b

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for name, y in [("AND", [0, 0, 0, 1]), ("OR", [0, 1, 1, 1]), ("XOR", [0, 1, 1, 0])]:
    w, b = train_perceptron(X, np.array(y))
    pred = (X @ w + b > 0).astype(int)
    print(f"{name}: weights={w} bias={b:.1f} predictions={pred.tolist()} target={y} {'✅' if pred.tolist() == y else '❌ not linearly separable'}")
