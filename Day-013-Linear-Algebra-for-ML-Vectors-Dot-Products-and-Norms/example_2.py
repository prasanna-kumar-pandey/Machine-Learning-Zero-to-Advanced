# Day 013 · Linear Algebra for ML: Vectors, Dot Products and Norms — Norms and distances
# Run: python example_2.py

import numpy as np
from scipy.spatial import distance

x = np.array([1.0, -2.0, 3.0])
y = np.array([4.0, 0.0, -1.0])
print("L1 norm:", np.linalg.norm(x, 1), "| L2 norm:", np.linalg.norm(x).round(3), "| Linf:", np.linalg.norm(x, np.inf))
print("Euclidean :", distance.euclidean(x, y).round(3))
print("Manhattan :", distance.cityblock(x, y))
print("Minkowski p=3:", distance.minkowski(x, y, 3).round(3))
print("Cosine dist:", distance.cosine(x, y).round(3))
print("Hamming (binary):", distance.hamming([1, 0, 1, 1], [1, 1, 0, 1]))
print("unit vector:", (x / np.linalg.norm(x)).round(3))
