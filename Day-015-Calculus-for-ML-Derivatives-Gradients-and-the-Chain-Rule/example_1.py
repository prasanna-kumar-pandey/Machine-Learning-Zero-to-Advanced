# Day 015 · Calculus for ML: Derivatives, Gradients and the Chain Rule — Analytical vs numerical derivatives
# Run: python example_1.py

import numpy as np

def numeric_grad(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

sigmoid = lambda x: 1 / (1 + np.exp(-x))
tests = [
    ("x^3",      lambda x: x ** 3,        lambda x: 3 * x ** 2),
    ("e^x",      np.exp,                  np.exp),
    ("ln x",     np.log,                  lambda x: 1 / x),
    ("sigmoid",  sigmoid,                 lambda x: sigmoid(x) * (1 - sigmoid(x))),
    ("sin(x^2)", lambda x: np.sin(x**2),  lambda x: np.cos(x**2) * 2 * x),   # chain rule
]
x = 1.3
for name, f, df in tests:
    print(f"{name:<9} analytic={df(x):+.6f} numeric={numeric_grad(f, x):+.6f}")
