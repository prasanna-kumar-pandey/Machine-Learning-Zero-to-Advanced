# Day 014 · Linear Algebra for ML: Matrices, Eigenvalues and SVD — Matrices as transformations
# Run: python example_1.py

import numpy as np

square = np.array([[0, 1, 1, 0], [0, 0, 1, 1]], dtype=float)       # the corners of a unit square (columns)
theta = np.radians(45)
transforms = {
    "rotate 45°": np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]),
    "scale x2, y0.5": np.diag([2, 0.5]),
    "shear": np.array([[1, 1], [0, 1]]),
    "project onto x": np.array([[1, 0], [0, 0]]),
}
for name, T in transforms.items():
    out = T @ square
    print(f"{name:<15} det={np.linalg.det(T):+.2f} rank={np.linalg.matrix_rank(T)} corners ->", out.T.round(2).tolist())
