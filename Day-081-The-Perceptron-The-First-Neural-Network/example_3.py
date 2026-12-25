# Day 081 · The Perceptron: The First Neural Network — Solving XOR with a hand-built 2-layer network
# Run: python example_3.py

import numpy as np

step = lambda z: (z > 0).astype(int)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
W1 = np.array([[1, 1], [1, 1]]); b1 = np.array([-0.5, -1.5])   # hidden neurons: OR and AND
W2 = np.array([1, -2]); b2 = -0.5                              # output: OR and not AND = XOR
hidden = step(X @ W1 + b1)
out = step(hidden @ W2 + b2)
for x, h, o in zip(X, hidden, out):
    print(f"input {x} -> hidden (OR, AND) = {h} -> XOR = {o}")
