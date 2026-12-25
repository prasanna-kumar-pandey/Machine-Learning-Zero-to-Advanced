# Day 040 · Logistic Regression

_Classification_

## From regression to probability
Logistic regression computes a linear score `z = w·x + b`, then squashes it with the **sigmoid** `σ(z) = 1/(1 + e⁻ᶻ)` into a probability between 0 and 1.
- Predict class 1 if `P ≥ 0.5` (the threshold can be tuned).
- The **decision boundary** is the line (or hyperplane) where `w·x + b = 0`.

## Loss: binary cross-entropy (log loss)
`L = −mean[y log p + (1 − y) log(1 − p)]`. It's convex, and its gradient is `Xᵀ(p − y)/n`.

## Reading the weights
`eʷ` is the **odds ratio**: one unit more of a feature multiplies the odds by eʷ.

## In sklearn
`LogisticRegression(C=1.0, penalty="l2")`. **C = 1/α**, so a smaller C means stronger regularisation. Scale the features first.

## Examples

### Example 1: Logistic regression from scratch  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class LogisticRegressionScratch:
    def __init__(self, lr=0.1, epochs=2000, l2=0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    def fit(self, X, y):
        self.w, self.b = np.zeros(X.shape[1]), 0.0
        for _ in range(self.epochs):
            p = self.sigmoid(X @ self.w + self.b)
            self.w -= self.lr * (X.T @ (p - y) / len(y) + self.l2 * self.w)
            self.b -= self.lr * (p - y).mean()
        return self
    def predict_proba(self, X):
        return self.sigmoid(X @ self.w + self.b)
    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
sc = StandardScaler().fit(X_tr)
m = LogisticRegressionScratch().fit(sc.transform(X_tr), y_tr)
print("from-scratch test accuracy:", (m.predict(sc.transform(X_te)) == y_te).mean().round(4))
print("first 5 probabilities:", m.predict_proba(sc.transform(X_te[:5])).round(3), "true:", y_te[:5])
```

### Example 2: sklearn LogisticRegression and odds ratios  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 1000
hours = rng.uniform(0, 10, n); attendance = rng.uniform(40, 100, n)
logit = -9 + 0.8 * hours + 0.07 * attendance
passed = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X = np.column_stack([hours, attendance])
m = LogisticRegression().fit(X, passed)
print("weights:", m.coef_.round(3), "bias:", m.intercept_.round(3))
print(pd.Series(np.exp(m.coef_[0]), index=["hours", "attendance"]).round(3).to_string(), "<- odds multiplier per unit")
for h, a in [(2, 60), (6, 85), (9, 95)]:
    print(f"study {h}h with {a}% attendance -> P(pass) = {m.predict_proba([[h, a]])[0, 1]:.2f}")
```

### Example 3: Decision boundary and the effect of C  ([`example_3.py`](example_3.py))

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=300, n_features=2, n_redundant=0, n_informative=2, class_sep=1.0, random_state=4)
xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200), np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200))
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, C in zip(axes, [0.001, 0.1, 100]):
    m = LogisticRegression(C=C).fit(X, y)
    probs = m.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
    ax.contourf(xx, yy, probs, levels=20, cmap="RdBu", alpha=0.6); ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu", edgecolor="k", s=15)
    ax.set_title(f"C={C}  |w|={np.linalg.norm(m.coef_):.2f}  acc={m.score(X, y):.2f}")
fig.tight_layout(); print("A smaller C gives smaller weights and softer probabilities"); plt.show()
```

## Practice

1. Add L2 regularisation to the from-scratch class and compare it with sklearn's C.
2. Plot the log-loss curve during training.
3. Why is MSE a bad loss function for logistic regression?

---

[⬅ Day 039](../Day-039-The-Bias-Variance-Trade-off-and-Learning-Curves/README.md) · [🏠 Home](../README.md) · [Day 041 ➡](../Day-041-Multiclass-Classification-One-vs-Rest-and-Softmax/README.md)
