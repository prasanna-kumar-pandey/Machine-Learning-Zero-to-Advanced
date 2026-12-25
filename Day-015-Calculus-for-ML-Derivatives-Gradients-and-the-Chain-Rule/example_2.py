# Day 015 · Calculus for ML: Derivatives, Gradients and the Chain Rule — Gradient of a loss function (partial derivatives)
# Run: python example_2.py

import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(0, 5, 20)
y = 2 * x + 1 + rng.normal(0, 0.3, 20)

def loss(w, b):
    return np.mean((w * x + b - y) ** 2)

def grad(w, b):
    err = w * x + b - y
    return np.array([2 * np.mean(err * x), 2 * np.mean(err)])   # [∂L/∂w, ∂L/∂b]

w, b, h = 0.5, 0.0, 1e-6
numeric = np.array([(loss(w + h, b) - loss(w - h, b)) / (2 * h), (loss(w, b + h) - loss(w, b - h)) / (2 * h)])
print("analytic gradient:", grad(w, b).round(5))
print("numeric gradient :", numeric.round(5))
print("negative gradient (the direction to move):", (-grad(w, b)).round(3), "-> increase both w and b")
