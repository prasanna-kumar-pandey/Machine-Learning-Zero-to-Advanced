# Day 015 · Calculus for ML: Derivatives, Gradients and the Chain Rule — The chain rule through a tiny neural network
# Run: python example_3.py

import numpy as np

# y_hat = sigmoid(w2 * relu(w1 * x)), loss = (y_hat - y)^2
x, y = 2.0, 1.0
w1, w2 = 0.5, -1.2
relu = lambda z: max(0.0, z)
sig = lambda z: 1 / (1 + np.exp(-z))

z1 = w1 * x; a1 = relu(z1); z2 = w2 * a1; yhat = sig(z2); L = (yhat - y) ** 2   # forward pass
dL_dyhat = 2 * (yhat - y)                                                          # backward pass
dyhat_dz2 = yhat * (1 - yhat)
dL_dw2 = dL_dyhat * dyhat_dz2 * a1
dL_da1 = dL_dyhat * dyhat_dz2 * w2
dL_dw1 = dL_da1 * (1.0 if z1 > 0 else 0.0) * x
print(f"loss={L:.4f}  dL/dw1={dL_dw1:.5f}  dL/dw2={dL_dw2:.5f}")

def full_loss(a, b):
    return (sig(b * relu(a * x)) - y) ** 2
h = 1e-6
print("numeric check:", round((full_loss(w1 + h, w2) - full_loss(w1 - h, w2)) / (2 * h), 5),
      round((full_loss(w1, w2 + h) - full_loss(w1, w2 - h)) / (2 * h), 5))
