# Day 014 · Linear Algebra for ML: Matrices, Eigenvalues and SVD — SVD for low-rank image compression
# Run: python example_3.py

import numpy as np
from sklearn.datasets import load_digits

img = load_digits().images[0].astype(float)             # an 8x8 image of a "0"
U, S, Vt = np.linalg.svd(img)
print("singular values:", S.round(1))
for k in [1, 2, 4, 8]:
    approx = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    err = np.linalg.norm(img - approx) / np.linalg.norm(img)
    stored = k * (8 + 8 + 1)
    print(f"rank {k}: relative error {err:.3f}, numbers stored {stored} instead of 64")
art = lambda m: "\n".join("".join(" .:-=+*#%@"[int(min(9, max(0, v / 16 * 9)))] for v in row) for row in m)
print(art(img)); print("rank-2 version:"); print(art(U[:, :2] @ np.diag(S[:2]) @ Vt[:2, :]))
