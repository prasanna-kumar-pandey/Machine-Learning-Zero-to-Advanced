# Day 016 · Optimization: Gradient Descent and Its Variants — SGD, Momentum, RMSprop and Adam on a tricky function
# Run: python example_2.py

import numpy as np

def f(p):  return 0.1 * p[0] ** 2 + 2 * p[1] ** 2          # an elongated valley
def grad(p): return np.array([0.2 * p[0], 4 * p[1]])

def run(method, steps=100, lr=0.1):
    p, v, s = np.array([-8.0, 2.0]), np.zeros(2), np.zeros(2)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        g = grad(p)
        if method == "GD":
            p -= lr * g
        elif method == "Momentum":
            v = b1 * v + g; p -= lr * v
        elif method == "RMSprop":
            s = b2 * s + (1 - b2) * g ** 2; p -= lr * g / (np.sqrt(s) + eps)
        elif method == "Adam":
            v = b1 * v + (1 - b1) * g; s = b2 * s + (1 - b2) * g ** 2
            p -= lr * (v / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps)
    return p, f(p)

for m in ["GD", "Momentum", "RMSprop", "Adam"]:
    p, val = run(m, lr=0.4 if m == "GD" else 0.1)
    print(f"{m:<9} -> point {p.round(4)}  loss {val:.6f}")
