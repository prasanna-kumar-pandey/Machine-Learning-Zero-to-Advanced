# Day 013 · Linear Algebra for ML: Vectors, Dot Products and Norms

_Foundations_

## Why linear algebra?
Each data sample is a **vector**, and a dataset is a **matrix**. A linear model computes `y = Xw + b`. Neural networks are layers of matrix multiplications. Similarity search uses dot products.

## Vectors
- **Addition** and **scalar multiplication** happen element by element.
- **Dot product**: `a · b = Σ aᵢbᵢ = |a||b|cos θ`. It measures how much two vectors point the same way.
- **Norms** (the "length" of a vector):
  - L2 (Euclidean): `√Σxᵢ²`, used in Ridge regularisation.
  - L1 (Manhattan): `Σ|xᵢ|`, used in Lasso, where it produces sparsity.
  - L∞: `max|xᵢ|`.
- **Unit vector**: `x / ||x||`.
- **Cosine similarity**: `a·b / (||a|| ||b||)`, used for text and embeddings.
- **Projection** of a onto b: `(a·b / b·b) b`. This is the idea behind PCA and least squares.
- **Orthogonal** vectors have `a · b = 0`, meaning they're unrelated.

## Distances used in ML
Euclidean, Manhattan, Minkowski, cosine distance, Hamming (for binary data), Mahalanobis (takes correlations into account).

## Examples

### Example 1: Vector operations and the meaning of a dot product  ([`example_1.py`](example_1.py))

```python
import numpy as np

a = np.array([3.0, 4.0])
b = np.array([4.0, 3.0])
c = np.array([-4.0, 3.0])
print("a + b =", a + b, "| 2a =", 2 * a)
print("a · b =", a @ b, "| a · c =", a @ c, "(0 -> perpendicular)")
for name, v in [("b", b), ("c", c), ("-a", -a)]:
    cos = a @ v / (np.linalg.norm(a) * np.linalg.norm(v))
    print(f"angle between a and {name}: {np.degrees(np.arccos(np.clip(cos, -1, 1))):6.1f}°  cosine={cos:+.2f}")
```

### Example 2: Norms and distances  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Cosine similarity for "documents" and projection  ([`example_3.py`](example_3.py))

```python
import numpy as np

vocab = ["python", "ml", "cricket", "data", "match"]
docs = {"ML blog":     np.array([3, 5, 0, 4, 0]),
        "Python book": np.array([6, 2, 0, 3, 0]),
        "IPL news":    np.array([0, 0, 7, 1, 5])}
q = np.array([1, 1, 0, 1, 0])                 # query: "python ml data"
for name, v in docs.items():
    sim = q @ v / (np.linalg.norm(q) * np.linalg.norm(v))
    print(f"{name:<12} similarity to the query = {sim:.3f}")
a, b = np.array([2.0, 3.0]), np.array([1.0, 0.0])
proj = (a @ b) / (b @ b) * b
print("projection of a onto the x-axis:", proj, "| leftover (orthogonal) part:", a - proj)
```

## Practice

1. Write `cosine_similarity(A, B)` for whole matrices without loops.
2. Show that the L1 and L2 "unit circles" have different shapes by plotting points with norm = 1.
3. Calculate the Mahalanobis distance of a point from a correlated 2D dataset.

---

[⬅ Day 012](../Day-012-Statistical-Visualization-with-Seaborn/README.md) · [🏠 Home](../README.md) · [Day 014 ➡](../Day-014-Linear-Algebra-for-ML-Matrices-Eigenvalues-and-SVD/README.md)
