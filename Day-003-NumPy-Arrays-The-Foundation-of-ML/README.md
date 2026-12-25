# Day 003 · NumPy Arrays: The Foundation of ML

_Foundations_

## Why NumPy?
Python lists are slow for maths. NumPy arrays are **contiguous, typed C arrays**, and their operations run in C. That makes them **10–100× faster**. Every ML library (Pandas, scikit-learn, PyTorch) is built on top of this idea.

## Creating arrays
`np.array([...])`, `np.zeros`, `np.ones`, `np.full`, `np.eye`, `np.arange`, `np.linspace`, `np.random.default_rng().random(...)`

## Important attributes
| Attribute | Meaning |
|-----------|---------|
| `a.shape` | the dimensions, e.g. `(rows, cols)` |
| `a.ndim` | the number of dimensions |
| `a.dtype` | the data type (`int64`, `float32`...) |
| `a.size` | the total number of elements |

## Shapes in ML
- A **vector** of shape `(n,)` holds one feature for every sample.
- A **matrix** `X` of shape `(n_samples, n_features)` is the standard input to models.
- A **tensor** of shape `(batch, channels, height, width)` holds images in deep learning.

## Reshaping
`reshape`, `ravel`/`flatten`, `.T`, `np.newaxis` / `expand_dims`, `squeeze`, `concatenate`, `vstack`, `hstack`, `stack`

## Examples

### Example 1: Creating arrays and inspecting them  ([`example_1.py`](example_1.py))

```python
import numpy as np

a = np.array([1, 2, 3])
M = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
print(a, a.shape, a.dtype)
print(M, M.shape, M.ndim, M.dtype, M.size)
print(np.zeros((2, 3)), np.ones(3), np.full((2, 2), 7), np.eye(3), sep="\n")
print(np.arange(0, 10, 2), np.linspace(0, 1, 5))
rng = np.random.default_rng(0)
print(rng.integers(1, 7, size=5), rng.normal(0, 1, size=(2, 3)).round(2))
```

### Example 2: Speed: Python list vs NumPy  ([`example_2.py`](example_2.py))

```python
import time
import numpy as np

n = 2_000_000
py_list = list(range(n))
arr = np.arange(n)

t = time.perf_counter(); squares = [x * x for x in py_list]; t_list = time.perf_counter() - t
t = time.perf_counter(); squares_np = arr * arr; t_np = time.perf_counter() - t
print(f"list: {t_list:.4f}s | numpy: {t_np:.4f}s | NumPy is {t_list / t_np:.0f}x faster")
print("memory per element: list ≈ 28+8 bytes, numpy int64 =", arr.itemsize, "bytes")
```

### Example 3: Reshaping and combining arrays  ([`example_3.py`](example_3.py))

```python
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
```

## Practice

1. Create a 5×5 matrix with 1s on the border and 0s inside.
2. Create 100 evenly spaced points between 0 and 2π and calculate sin for each.
3. Reshape a vector of 784 pixels into a 28×28 image and back again.

---

[⬅ Day 002](../Day-002-Setting-Up-Your-ML-Environment/README.md) · [🏠 Home](../README.md) · [Day 004 ➡](../Day-004-NumPy-Indexing-Slicing-and-Boolean-Masks/README.md)
