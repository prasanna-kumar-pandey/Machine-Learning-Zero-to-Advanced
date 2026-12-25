# Day 046 · Support Vector Machines (Linear SVM)

_Classification_

## Maximum margin classifier
Among all the lines that separate the classes, an SVM picks the one with the **widest margin** (the biggest gap to the nearest points). Those nearest points are the **support vectors**; only they decide the boundary.

## Soft margin
Real data overlaps, so slack is allowed. The loss is the **hinge loss**: `max(0, 1 − y·f(x))`.
```
minimise  ½||w||² + C Σ hinge
```
- **Large C**: few violations allowed, a narrow margin, risk of overfitting.
- **Small C**: a wide margin, more violations allowed, more regularisation.

## Practical notes
- **Scale the features!**
- `LinearSVC` is fast for large or sparse data (text). `SVC(kernel="linear")` gives you support vectors.
- SVMs don't output probabilities by default (`probability=True` adds slow Platt scaling).
- `SVR` is the regression version (an ε-insensitive tube).

## Examples

### Example 1: Linear SVM from scratch with hinge loss  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=200, centers=2, cluster_std=1.2, random_state=6)
y = np.where(y == 0, -1, 1)
X = (X - X.mean(0)) / X.std(0)
w, b, C, lr = np.zeros(2), 0.0, 100.0, 0.01
for epoch in range(5000):
    viol = y * (X @ w + b) < 1                               # points inside the margin or on the wrong side
    w -= lr * (w / C - (y[viol, None] * X[viol]).sum(0) / len(y))   # gradient of ½||w||²/C + mean hinge
    b -= lr * (-y[viol].sum() / len(y))
pred = np.sign(X @ w + b)
print("weights:", w.round(3), "bias:", round(b, 3), "| accuracy:", (pred == y).mean())
print("margin width = 2/||w|| =", round(2 / np.linalg.norm(w), 3), "| points on or inside the margin:", int((y * (X @ w + b) <= 1.001).sum()))
from sklearn.svm import SVC
sk = SVC(kernel="linear", C=1).fit(X, y)
print("sklearn SVC weights:", sk.coef_.round(3), "| support vectors:", sk.n_support_.sum(), "-> a similar direction")
```

### Example 2: Support vectors and the effect of C  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.svm import SVC

X, y = make_blobs(n_samples=200, centers=2, cluster_std=2.2, random_state=0)
for C in [0.01, 0.1, 1, 100]:
    m = SVC(kernel="linear", C=C).fit(X, y)
    print(f"C={C:<6} support vectors={m.n_support_.sum():<4} margin={2 / np.linalg.norm(m.coef_):.3f} train acc={m.score(X, y):.3f}")
```

### Example 3: LinearSVC on high-dimensional data and SVR  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVR

X, y = load_digits(return_X_y=True)
print("LinearSVC on digits:", cross_val_score(make_pipeline(StandardScaler(), LinearSVC(C=0.1, max_iter=5000)), X, y, cv=5).mean().round(4))
rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 5, 100)).reshape(-1, 1); t = np.sin(x).ravel() + rng.normal(0, 0.1, 100)
for eps in [0.01, 0.1, 0.5]:
    m = SVR(kernel="rbf", C=10, epsilon=eps).fit(x, t)
    print(f"SVR epsilon={eps:<5} support vectors={len(m.support_):<3} R²={m.score(x, t):.3f}  (a wider tube needs fewer SVs)")
```

## Practice

1. Plot the SVM decision boundary with the margin lines and circle the support vectors.
2. Compare LinearSVC with logistic regression on the breast cancer data.
3. Explain why only the support vectors matter after training.

---

[⬅ Day 045](../Day-045-Naive-Bayes-Classifiers/README.md) · [🏠 Home](../README.md) · [Day 047 ➡](../Day-047-SVM-Kernels-Non-Linear-Decision-Boundaries/README.md)
