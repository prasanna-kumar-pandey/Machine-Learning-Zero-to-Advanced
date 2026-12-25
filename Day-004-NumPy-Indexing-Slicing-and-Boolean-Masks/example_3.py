# Day 004 · NumPy Indexing, Slicing and Boolean Masks — Fancy indexing, argsort and shuffling a dataset
# Run: python example_3.py

import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(8, 2)).round(2)
y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
perm = rng.permutation(len(X))              # shuffle X and y TOGETHER
X_shuf, y_shuf = X[perm], y[perm]
print("perm:", perm, "| shuffled labels:", y_shuf)

scores = np.array([0.91, 0.15, 0.77, 0.42, 0.99])
top3 = np.argsort(scores)[::-1][:3]
print("top-3 indices:", top3, "| scores:", scores[top3], "| best:", np.argmax(scores))
vals, counts = np.unique(y, return_counts=True)
print("class counts:", dict(zip(vals, counts)))
print("which labels are in {1, 2}:", np.isin(y, [1, 2]))
