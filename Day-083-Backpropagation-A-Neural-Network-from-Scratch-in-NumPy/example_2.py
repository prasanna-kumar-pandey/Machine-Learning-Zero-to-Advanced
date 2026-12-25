# Day 083 · Backpropagation: A Neural Network from Scratch in NumPy — Gradient checking your backprop
# Run: python example_2.py

import numpy as np

rng = np.random.default_rng(1)
X = rng.normal(size=(5, 3)); Y = np.eye(2)[rng.integers(0, 2, 5)]
W1, W2 = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))

def loss(W1, W2):
    Z1 = X @ W1; A1 = np.tanh(Z1); Z2 = A1 @ W2
    P = np.exp(Z2) / np.exp(Z2).sum(1, keepdims=True)
    return -np.mean(np.sum(Y * np.log(P), 1)), (Z1, A1, P)

L, (Z1, A1, P) = loss(W1, W2)
dZ2 = (P - Y) / len(X); dW2 = A1.T @ dZ2
dW1 = X.T @ ((dZ2 @ W2.T) * (1 - A1 ** 2))                     # tanh' = 1 − tanh²
num = np.zeros_like(W1); h = 1e-6
for i in range(W1.shape[0]):
    for j in range(W1.shape[1]):
        Wp, Wm = W1.copy(), W1.copy(); Wp[i, j] += h; Wm[i, j] -= h
        num[i, j] = (loss(Wp, W2)[0] - loss(Wm, W2)[0]) / (2 * h)
rel_err = np.linalg.norm(num - dW1) / (np.linalg.norm(num) + np.linalg.norm(dW1))
print(f"relative error between backprop and numerical gradients: {rel_err:.2e}", "✅ correct" if rel_err < 1e-6 else "❌ bug")
