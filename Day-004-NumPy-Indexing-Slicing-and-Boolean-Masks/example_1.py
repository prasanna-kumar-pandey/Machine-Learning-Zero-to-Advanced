# Day 004 · NumPy Indexing, Slicing and Boolean Masks — Slicing 2D data and views vs copies
# Run: python example_1.py

import numpy as np

X = np.arange(1, 21).reshape(4, 5)
print(X)
print("row 1:", X[1], "| column 2:", X[:, 2], "| element:", X[2, 3])
print("block:\n", X[1:3, 2:5])
print("every other row reversed:\n", X[::2, ::-1])
view = X[0, :3]
view[:] = 0
print("changing the view changed X:\n", X[:2])
safe = X[1].copy(); safe[:] = -1
print("the copy didn't change X:", X[1])
