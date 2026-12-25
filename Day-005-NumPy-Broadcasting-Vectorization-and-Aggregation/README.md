# Day 005 · NumPy Broadcasting, Vectorization and Aggregation

_Foundations_

## Vectorization
Write maths on **whole arrays** instead of looping in Python. `y = w * x + b` works on a million values at once.

## Broadcasting rules
When two arrays have different shapes, NumPy compares the shapes from the **right**. Two dimensions are compatible if they're equal or one of them is 1. Some examples:
- `(3, 4) + (4,)` → `(3, 4)`: the row is added to every row.
- `(3, 4) + (3, 1)` → `(3, 4)`: the column is added to every column.
- `(3, 1) + (1, 4)` → `(3, 4)`: an "outer" operation.

Broadcasting is how **standardisation** works: `(X - X.mean(axis=0)) / X.std(axis=0)`.

## Aggregations and `axis`
`sum, mean, std, var, min, max, argmin, argmax, cumsum, percentile, median`
- `axis=0` works **down the rows**, giving one value per **column** (per feature).
- `axis=1` works **across the columns**, giving one value per **row** (per sample).
- `keepdims=True` keeps the shape ready for broadcasting.

## Universal functions (ufuncs)
`np.exp, np.log, np.sqrt, np.abs, np.maximum`, and so on. They apply to every element.

## Examples

### Example 1: Broadcasting in action  ([`example_1.py`](example_1.py))

```python
import numpy as np

X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
print("X + row vector:\n", X + np.array([10, 20, 30]))
print("X + column vector:\n", X + np.array([[100], [200], [300]]))
outer = np.arange(1, 4)[:, None] * np.arange(1, 5)[None, :]
print("multiplication table by broadcasting:\n", outer)
try:
    X + np.array([1, 2])
except ValueError as e:
    print("Incompatible shapes:", e)
```

### Example 2: Standardising features with axis and broadcasting  ([`example_2.py`](example_2.py))

```python
import numpy as np

rng = np.random.default_rng(3)
X = np.column_stack([rng.normal(170, 10, 6), rng.normal(65, 12, 6), rng.normal(30000, 8000, 6)])
print("raw feature means:", X.mean(axis=0).round(1), "| stds:", X.std(axis=0).round(1))
Z = (X - X.mean(axis=0)) / X.std(axis=0)
print("standardised means:", Z.mean(axis=0).round(6), "| stds:", Z.std(axis=0).round(6))
row_norm = X / np.linalg.norm(X, axis=1, keepdims=True)
print("each row now has length 1:", np.linalg.norm(row_norm, axis=1).round(6))
print("per-sample max:", X.max(axis=1).round(0), "| overall 90th percentile:", np.percentile(X, 90).round(0))
```

### Example 3: Vectorised ML formulas: sigmoid, softmax, distances  ([`example_3.py`](example_3.py))

```python
import numpy as np

z = np.array([-3.0, 0.0, 2.5])
sigmoid = 1 / (1 + np.exp(-z))
print("sigmoid:", sigmoid.round(4))

logits = np.array([[2.0, 1.0, 0.1], [1.0, 3.0, 0.2]])
exp = np.exp(logits - logits.max(axis=1, keepdims=True))    # subtract the max for numerical stability
softmax = exp / exp.sum(axis=1, keepdims=True)
print("softmax rows sum to 1:", softmax.round(3), softmax.sum(axis=1))

A = np.random.default_rng(0).normal(size=(5, 2))
B = np.random.default_rng(1).normal(size=(3, 2))
D = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))   # all pairwise distances, no loops
print("pairwise distance matrix shape:", D.shape, "| nearest B for each A:", D.argmin(axis=1))
print("ReLU:", np.maximum(0, np.array([-2, -0.5, 0, 1.5])))
```

## Practice

1. Min-max scale each column of a matrix to the range [0, 1] without loops.
2. Calculate the mean squared error between two arrays in one line.
3. Calculate cosine similarity between every pair of rows in a matrix.

---

[⬅ Day 004](../Day-004-NumPy-Indexing-Slicing-and-Boolean-Masks/README.md) · [🏠 Home](../README.md) · [Day 006 ➡](../Day-006-NumPy-Linear-Algebra-and-Random-Numbers/README.md)
