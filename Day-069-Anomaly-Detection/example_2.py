# Day 069 · Anomaly Detection — Isolation Forest from scratch: path lengths
# Run: python example_2.py

import numpy as np

def path_length(x, X, depth=0, max_depth=12, rng=None):
    if len(X) <= 1 or depth >= max_depth:
        return depth
    f = rng.integers(X.shape[1]); lo, hi = X[:, f].min(), X[:, f].max()
    if lo == hi:
        return depth
    split = rng.uniform(lo, hi)
    side = X[:, f] < split
    return path_length(x, X[side] if x[f] < split else X[~side], depth + 1, max_depth, rng)

rng = np.random.default_rng(0)
X = rng.normal(0, 1, (256, 2))
points = {"normal point": np.array([0.1, -0.2]), "anomaly": np.array([4.0, 4.0])}
for name, p in points.items():
    data = np.vstack([X, p])
    avg = np.mean([path_length(p, data, rng=np.random.default_rng(s)) for s in range(200)])
    print(f"{name:<13} average isolation depth = {avg:.2f}")
print("Anomalies get isolated in far fewer random splits.")
