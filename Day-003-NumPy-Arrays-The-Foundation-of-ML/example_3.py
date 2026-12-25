# Day 003 · NumPy Arrays: The Foundation of ML — Reshaping and combining arrays
# Run: python example_3.py

import numpy as np

x = np.arange(12)
print(x.reshape(3, 4))
print(x.reshape(2, -1))                 # -1 means "work this dimension out for me"
img = x.reshape(2, 2, 3)                # e.g. 2 tiny 2x3 "images"
print("3D shape:", img.shape)
col = np.array([1, 2, 3])[:, np.newaxis]
print("column vector shape:", col.shape, "| transposed:", col.T.shape)
a, b = np.array([[1, 2]]), np.array([[3, 4]])
print(np.vstack([a, b]), np.hstack([a, b]), np.concatenate([a, b], axis=0).shape, sep="\n")
print("stacked into a new axis:", np.stack([a, b]).shape, "| squeeze:", np.zeros((1, 3, 1)).squeeze().shape)
