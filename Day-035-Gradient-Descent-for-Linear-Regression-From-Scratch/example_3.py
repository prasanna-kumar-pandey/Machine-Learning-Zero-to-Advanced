# Day 035 · Gradient Descent for Linear Regression (From Scratch) — Visualising gradient descent on the loss surface
# Run: python example_3.py

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
x = rng.uniform(-2, 2, 80); y = 3 * x + 1 + rng.normal(0, 0.5, 80)
W, B = np.meshgrid(np.linspace(-1, 6, 120), np.linspace(-3, 5, 120))
L = ((W[..., None] * x + B[..., None] - y) ** 2).mean(axis=-1)
w, b, path = -0.5, 4.0, []
for _ in range(40):
    path.append((w, b)); err = w * x + b - y
    w -= 0.1 * 2 * (err * x).mean(); b -= 0.1 * 2 * err.mean()
path = np.array(path)
plt.contour(W, B, L, levels=30); plt.plot(path[:, 0], path[:, 1], "o-r", ms=3)
plt.xlabel("w"); plt.ylabel("b"); plt.title("Gradient descent walking down the MSE bowl")
print("final w, b:", round(w, 3), round(b, 3))
plt.show()
