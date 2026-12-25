# Day 006 · NumPy Linear Algebra and Random Numbers

_Foundations_

## Linear algebra (`np.linalg`)
| Operation | Code |
|-----------|------|
| Matrix multiply | `A @ B` (or `np.dot`) |
| Transpose | `A.T` |
| Inverse | `np.linalg.inv(A)` |
| Solve Ax = b | `np.linalg.solve(A, b)` (better than computing the inverse) |
| Determinant, rank | `det`, `matrix_rank` |
| Eigenvalues | `np.linalg.eig`, `eigh` (for symmetric matrices) |
| SVD | `np.linalg.svd` |
| Norms | `np.linalg.norm(x, ord=1/2/np.inf)` |
| Least squares | `np.linalg.lstsq` |

⚠️ `A * B` multiplies **element by element**. `A @ B` is **matrix multiplication**.

## Random numbers with `np.random.default_rng(seed)`
`random, integers, normal, uniform, choice, permutation, shuffle, binomial, poisson`
These are used to initialise weights, split data, bootstrap, simulate and augment data.

## Examples

### Example 1: Matrix operations and solving equations  ([`example_1.py`](example_1.py))

```python
import numpy as np

A = np.array([[2, 1], [1, 3]], dtype=float)
B = np.array([[1, 0], [2, 1]], dtype=float)
print("A @ B:\n", A @ B, "\nA * B (element-wise):\n", A * B)
print("det:", np.linalg.det(A), "| rank:", np.linalg.matrix_rank(A))
print("inverse:\n", np.linalg.inv(A), "\nA @ inv(A):\n", (A @ np.linalg.inv(A)).round(10))
# Kirchhoff circuit: 2I1 + I2 = 5, I1 + 3I2 = 10
I = np.linalg.solve(A, np.array([5, 10]))
print("currents I1, I2 =", I)
```

### Example 2: Linear regression with the normal equation and lstsq  ([`example_2.py`](example_2.py))

```python
import numpy as np

rng = np.random.default_rng(42)
X = rng.uniform(0, 10, size=(50, 2))
y = 3 * X[:, 0] - 2 * X[:, 1] + 7 + rng.normal(0, 1, 50)
Xb = np.column_stack([np.ones(len(X)), X])                 # add a bias column
theta = np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y                # θ = (XᵀX)⁻¹ Xᵀ y
theta2, *_ = np.linalg.lstsq(Xb, y, rcond=None)            # numerically safer
print("normal equation:", theta.round(3))
print("lstsq          :", theta2.round(3), "(the true values are [7, 3, -2])")
```

### Example 3: Random sampling for ML tasks  ([`example_3.py`](example_3.py))

```python
import numpy as np

rng = np.random.default_rng(7)
W = rng.normal(0, np.sqrt(2 / 64), size=(64, 32))         # He initialisation for a neural layer
print("weights:", W.shape, "mean", W.mean().round(4), "std", W.std().round(4))
data = rng.normal(50, 10, size=1000)
boot_means = [rng.choice(data, size=len(data), replace=True).mean() for _ in range(500)]
print("bootstrap 95% CI of the mean:", np.percentile(boot_means, [2.5, 97.5]).round(2))
print("coin flips:", rng.binomial(1, 0.5, 10), "| faults per day (Poisson λ=2):", rng.poisson(2, 7))
idx = rng.choice(10, size=3, replace=False)
print("random sample of 3 indices without replacement:", idx)
```

## Practice

1. Solve a 3×3 system of equations from a circuit (nodal analysis) with `np.linalg.solve`.
2. Check that (AB)ᵀ = BᵀAᵀ for random matrices.
3. Bootstrap a 95% confidence interval for the median.

---

[⬅ Day 005](../Day-005-NumPy-Broadcasting-Vectorization-and-Aggregation/README.md) · [🏠 Home](../README.md) · [Day 007 ➡](../Day-007-Pandas-Series-and-DataFrame-Basics/README.md)
