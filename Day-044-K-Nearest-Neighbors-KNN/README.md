# Day 044 · K-Nearest Neighbors (KNN)

_Classification_

## The idea
"Tell me who your neighbours are and I'll tell you who you are." To predict a new point, find the **k closest** training points:
- **Classification**: a majority vote among them.
- **Regression**: the average of their values.
- `weights="distance"`: closer neighbours count for more.

## Key properties
- A **lazy learner**: there's no training, it just stores the data. Prediction is slow, O(n) per query (use KD-trees or Ball trees).
- **Non-parametric**: it can learn any decision boundary shape.
- Distance metrics: Euclidean, Manhattan, Minkowski, cosine.
- ⚠️ **Scaling is essential.** ⚠️ It suffers from the **curse of dimensionality**: in high dimensions every point is far from every other.

## Choosing k
- Small k (1): noisy, overfits.
- Large k: smooth, underfits.
- Choose k with cross-validation. An odd k avoids ties in binary problems.

## Examples

### Example 1: KNN from scratch  ([`example_1.py`](example_1.py))

```python
import numpy as np
from collections import Counter
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class KNNScratch:
    def __init__(self, k=5):
        self.k = k
    def fit(self, X, y):
        self.X, self.y = X, y
        return self
    def predict(self, Xq):
        d = np.sqrt(((Xq[:, None, :] - self.X[None, :, :]) ** 2).sum(-1))   # all distances at once
        nearest = np.argsort(d, axis=1)[:, :self.k]
        return np.array([Counter(self.y[row]).most_common(1)[0][0] for row in nearest])

from sklearn.neighbors import KNeighborsClassifier
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=7)
sc = StandardScaler().fit(X_tr)
for k in [1, 3, 5, 15, 51]:
    acc = (KNNScratch(k).fit(sc.transform(X_tr), y_tr).predict(sc.transform(X_te)) == y_te).mean()
    sk = KNeighborsClassifier(k).fit(sc.transform(X_tr), y_tr).score(sc.transform(X_te), y_te)
    print(f"k={k:<3} scratch accuracy={acc:.3f} | sklearn={sk:.3f}")
```

### Example 2: Choosing k with cross-validation  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
results = {}
for k in range(1, 40, 2):
    for w in ["uniform", "distance"]:
        pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights=w))
        results[(k, w)] = cross_val_score(pipe, X, y, cv=10).mean()
best = max(results, key=results.get)
print("best (k, weights):", best, "accuracy:", round(results[best], 4))
for k in [1, 5, 11, 25, 39]:
    print(f"k={k:<3} uniform={results[(k, 'uniform')]:.4f} distance={results[(k, 'distance')]:.4f}")
```

### Example 3: The curse of dimensionality and KNN regression  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.neighbors import KNeighborsRegressor

rng = np.random.default_rng(0)
for d in [2, 10, 100, 1000]:
    P = rng.random((500, d))
    dist = np.linalg.norm(P[1:] - P[0], axis=1)
    print(f"d={d:<5} nearest/farthest distance ratio = {dist.min() / dist.max():.3f}  (close to 1 = everything is equally far)")
x = np.sort(rng.uniform(0, 10, 80)).reshape(-1, 1); y = np.sin(x).ravel() + rng.normal(0, 0.2, 80)
for k in [1, 7, 40]:
    print(f"KNN regression k={k:<3} train R² = {KNeighborsRegressor(k).fit(x, y).score(x, y):.3f}")
```

## Practice

1. Add `weights="distance"` voting to the from-scratch class.
2. Speed up KNN with `algorithm="kd_tree"` and time it on 100k points.
3. Use KNN to impute missing values (`KNNImputer`) and explain how it's related.

---

[⬅ Day 043](../Day-043-ROC-AUC-Precision-Recall-Curves-Thresholds-and-Calibration/README.md) · [🏠 Home](../README.md) · [Day 045 ➡](../Day-045-Naive-Bayes-Classifiers/README.md)
