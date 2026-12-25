# Day 004 · NumPy Indexing, Slicing and Boolean Masks

_Foundations_

## Indexing
- `a[i]`, `a[-1]`, and `M[row, col]` (not `M[row][col]`).
- Slices: `M[1:3, :]`, `M[:, 0]`, `M[::2, ::-1]`.
- ⚠️ **A slice is a view**, so changing it changes the original. Use `.copy()` when you need an independent copy.

## Boolean masks: the most useful idea in data science
```python
mask = X[:, 0] > 5
X[mask]          # rows where feature 0 > 5
y[y == 1]        # only the positive class
```
Combine masks with `&`, `|` and `~` (always with parentheses: `(a > 1) & (a < 5)`).

## Fancy indexing
`a[[0, 3, 5]]` picks the given positions. It's used to shuffle data: `X[perm]`.

## Useful functions
`np.where(cond, x, y)`, `np.argwhere`, `np.nonzero`, `np.argmax`, `np.argsort`, `np.unique(return_counts=True)`, `np.clip`, `np.isin`

## Examples

### Example 1: Slicing 2D data and views vs copies  ([`example_1.py`](example_1.py))

```python
import numpy as np

X = np.arange(1, 21).reshape(4, 5)
print(X)
print("row 1:", X[1], "| column 2:", X[:, 2], "| element:", X[2, 3])
print("block:\n", X[1:3, 2:5])
print("every other row reversed:\n", X[::2, ::-1])
view = X[0, :3]
view[:] = 0
print("changing the view changed X:\n", X[:2])
safe = X[1].copy(); safe[:] = -1
print("the copy didn't change X:", X[1])
```

### Example 2: Boolean masks for filtering data  ([`example_2.py`](example_2.py))

```python
import numpy as np

rng = np.random.default_rng(1)
marks = rng.integers(20, 100, size=10)
names = np.array(list("ABCDEFGHIJ"))
print("marks:", marks)
print("passed:", names[marks >= 40])
print("distinction:", names[(marks >= 75) & (marks < 100)])
print("count failed:", np.sum(marks < 40), "| percent passed:", np.mean(marks >= 40) * 100)
print("grade:", np.where(marks >= 75, "A", np.where(marks >= 40, "P", "F")))
marks[marks < 40] = 40                       # grace marks using a mask
print("after grace:", marks, "| clipped:", np.clip(marks, 50, 90))
```

### Example 3: Fancy indexing, argsort and shuffling a dataset  ([`example_3.py`](example_3.py))

```python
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
```

## Practice

1. From a 10×10 random matrix, take every value greater than its own row's mean.
2. Replace the negative values in an array with 0 without using a loop.
3. Split a dataset into 80% train and 20% test using a random permutation.

---

[⬅ Day 003](../Day-003-NumPy-Arrays-The-Foundation-of-ML/README.md) · [🏠 Home](../README.md) · [Day 005 ➡](../Day-005-NumPy-Broadcasting-Vectorization-and-Aggregation/README.md)
