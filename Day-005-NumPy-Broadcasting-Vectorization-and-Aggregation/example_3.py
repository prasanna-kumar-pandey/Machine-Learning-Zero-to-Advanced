# Day 005 · NumPy Broadcasting, Vectorization and Aggregation — Vectorised ML formulas: sigmoid, softmax, distances
# Run: python example_3.py

import numpy as np

z = np.array([-3.0, 0.0, 2.5])
sigmoid = 1 / (1 + np.exp(-z))
print("sigmoid:", sigmoid.round(4))

logits = np.array([[2.0, 1.0, 0.1], [1.0, 3.0, 0.2]])
exp = np.exp(logits - logits.max(axis=1, keepdims=True))    # subtract the max for numerical stability
softmax = exp / exp.sum(axis=1, keepdims=True)
print("softmax rows sum to 1:", softmax.round(3), softmax.sum(axis=1))

A = np.random.default_rng(0).normal(size=(5, 2))
B = np.random.default_rng(1).normal(size=(3, 2))
D = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))   # all pairwise distances, no loops
print("pairwise distance matrix shape:", D.shape, "| nearest B for each A:", D.argmin(axis=1))
print("ReLU:", np.maximum(0, np.array([-2, -0.5, 0, 1.5])))
