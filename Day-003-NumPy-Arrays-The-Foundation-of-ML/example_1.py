# Day 003 · NumPy Arrays: The Foundation of ML — Creating arrays and inspecting them
# Run: python example_1.py

import numpy as np

a = np.array([1, 2, 3])
M = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
print(a, a.shape, a.dtype)
print(M, M.shape, M.ndim, M.dtype, M.size)
print(np.zeros((2, 3)), np.ones(3), np.full((2, 2), 7), np.eye(3), sep="\n")
print(np.arange(0, 10, 2), np.linspace(0, 1, 5))
rng = np.random.default_rng(0)
print(rng.integers(1, 7, size=5), rng.normal(0, 1, size=(2, 3)).round(2))
