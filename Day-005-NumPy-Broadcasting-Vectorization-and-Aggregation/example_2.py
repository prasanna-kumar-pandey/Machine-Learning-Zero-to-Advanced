# Day 005 · NumPy Broadcasting, Vectorization and Aggregation — Standardising features with axis and broadcasting
# Run: python example_2.py

import numpy as np

rng = np.random.default_rng(3)
X = np.column_stack([rng.normal(170, 10, 6), rng.normal(65, 12, 6), rng.normal(30000, 8000, 6)])
print("raw feature means:", X.mean(axis=0).round(1), "| stds:", X.std(axis=0).round(1))
Z = (X - X.mean(axis=0)) / X.std(axis=0)
print("standardised means:", Z.mean(axis=0).round(6), "| stds:", Z.std(axis=0).round(6))
row_norm = X / np.linalg.norm(X, axis=1, keepdims=True)
print("each row now has length 1:", np.linalg.norm(row_norm, axis=1).round(6))
print("per-sample max:", X.max(axis=1).round(0), "| overall 90th percentile:", np.percentile(X, 90).round(0))
