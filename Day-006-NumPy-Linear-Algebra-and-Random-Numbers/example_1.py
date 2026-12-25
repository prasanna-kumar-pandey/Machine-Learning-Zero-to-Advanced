# Day 006 · NumPy Linear Algebra and Random Numbers — Matrix operations and solving equations
# Run: python example_1.py

import numpy as np

A = np.array([[2, 1], [1, 3]], dtype=float)
B = np.array([[1, 0], [2, 1]], dtype=float)
print("A @ B:\n", A @ B, "\nA * B (element-wise):\n", A * B)
print("det:", np.linalg.det(A), "| rank:", np.linalg.matrix_rank(A))
print("inverse:\n", np.linalg.inv(A), "\nA @ inv(A):\n", (A @ np.linalg.inv(A)).round(10))
# Kirchhoff circuit: 2I1 + I2 = 5, I1 + 3I2 = 10
I = np.linalg.solve(A, np.array([5, 10]))
print("currents I1, I2 =", I)
