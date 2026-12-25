# Day 014 · Linear Algebra for ML: Matrices, Eigenvalues and SVD

_Foundations_

## Matrices as transformations
Multiplying by a matrix **rotates, scales, shears or projects** vectors. A neural layer computes `σ(Wx + b)`.

## Key ideas
| Concept | Why it matters in ML |
|---------|----------------------|
| Matrix multiplication `(m×n)(n×p)` | layers, batch predictions `X @ W` |
| Identity, inverse | solving the normal equation |
| Rank | how many independent features there are; low rank means redundancy |
| Determinant = 0 | singular matrix, can't be inverted (multicollinearity!) |
| Symmetric, positive definite | covariance matrices, kernels |
| **Eigen-decomposition** `Av = λv` | PCA, PageRank, stability of systems |
| **SVD** `A = UΣVᵀ` | PCA, compression, recommenders, pseudo-inverse |
| Trace | the sum of the eigenvalues |

## Eigenvectors
An eigenvector keeps its direction when the matrix is applied to it; it only gets scaled by λ.
For a covariance matrix, the eigenvectors are the **directions of maximum variance**. That is exactly what **PCA** finds.

## SVD
SVD works for **any** matrix. Keeping the top-k singular values gives the best rank-k approximation, which is used for compression and denoising.

## Examples

### Example 1: Matrices as transformations  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: Eigenvalues of a covariance matrix (the core of PCA)  ([`example_2.py`](example_2.py))

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(0, 3, 500)
data = np.column_stack([x, 0.8 * x + rng.normal(0, 1, 500)])   # correlated 2D data
C = np.cov(data, rowvar=False)
vals, vecs = np.linalg.eigh(C)                                  # eigh: for symmetric matrices
order = vals.argsort()[::-1]
vals, vecs = vals[order], vecs[:, order]
print("covariance matrix:\n", C.round(2))
print("eigenvalues (variance along each axis):", vals.round(2))
print("principal direction:", vecs[:, 0].round(3), "| explains", (vals[0] / vals.sum() * 100).round(1), "% of the variance")
v = vecs[:, 0]
print("check Av = λv:", np.allclose(C @ v, vals[0] * v))
```

### Example 3: SVD for low-rank image compression  ([`example_3.py`](example_3.py))

```python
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
```

## Practice

1. Show that the eigenvalues of a covariance matrix add up to its trace.
2. Compute the pseudo-inverse with SVD and compare it with `np.linalg.pinv`.
3. Make two features perfectly collinear and check the rank and determinant of XᵀX.

---

[⬅ Day 013](../Day-013-Linear-Algebra-for-ML-Vectors-Dot-Products-and-Norms/README.md) · [🏠 Home](../README.md) · [Day 015 ➡](../Day-015-Calculus-for-ML-Derivatives-Gradients-and-the-Chain-Rule/README.md)
