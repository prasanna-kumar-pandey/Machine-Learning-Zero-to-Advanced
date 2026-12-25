# Day 005 · NumPy Broadcasting, Vectorization and Aggregation — Broadcasting in action
# Run: python example_1.py

import numpy as np

X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
print("X + row vector:\n", X + np.array([10, 20, 30]))
print("X + column vector:\n", X + np.array([[100], [200], [300]]))
outer = np.arange(1, 4)[:, None] * np.arange(1, 5)[None, :]
print("multiplication table by broadcasting:\n", outer)
try:
    X + np.array([1, 2])
except ValueError as e:
    print("Incompatible shapes:", e)
