# Day 055 · Gradient Boosting (From Scratch)

_Ensembles and Model Selection_

## The idea
Each new tree fits the **residuals**, meaning the errors still left. More precisely, each tree fits the **negative gradient of the loss**, so boosting is **gradient descent in function space**.
```
F₀ = mean(y)
for m in 1..M:
    r = y − F_{m−1}(x)          (the negative gradient of MSE)
    hₘ = tree fitted to r
    Fₘ = F_{m−1} + η·hₘ         (η = learning rate, "shrinkage")
```
## Key hyperparameters
| Parameter | Effect |
|-----------|--------|
| `learning_rate` (η) | smaller means more robust but needs more trees |
| `n_estimators` | use early stopping on a validation set |
| `max_depth` (3–8) | how much interaction each tree can capture |
| `subsample` (< 1) | **stochastic** GB: adds randomness, reduces overfitting |
| `min_samples_leaf`, `max_features` | regularisation |

Use other losses for other jobs: log-loss (classification), Huber (robustness), quantile (prediction intervals).

**HistGradientBoosting** in sklearn bins the features, which makes it **much** faster and lets it handle NaN natively. It's sklearn's answer to LightGBM.

## Examples

### Example 1: Gradient boosting regression from scratch  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
X = np.sort(rng.uniform(0, 10, 300)).reshape(-1, 1)
y = np.sin(X.ravel()) * 3 + X.ravel() * 0.5 + rng.normal(0, 0.4, 300)
X_te = np.linspace(0, 10, 200).reshape(-1, 1); y_true = np.sin(X_te.ravel()) * 3 + X_te.ravel() * 0.5

class GradientBoostingScratch:
    def __init__(self, n=100, lr=0.1, depth=2):
        self.n, self.lr, self.depth = n, lr, depth
    def fit(self, X, y):
        self.f0 = y.mean(); F = np.full(len(y), self.f0); self.trees = []
        for _ in range(self.n):
            residual = y - F                                     # the negative gradient of ½(y−F)²
            tree = DecisionTreeRegressor(max_depth=self.depth).fit(X, residual)
            F += self.lr * tree.predict(X); self.trees.append(tree)
        return self
    def predict(self, X):
        return self.f0 + self.lr * sum(t.predict(X) for t in self.trees)

for n in [1, 10, 50, 200]:
    m = GradientBoostingScratch(n=n).fit(X, y)
    print(f"{n:>3} trees: test RMSE = {np.sqrt(np.mean((m.predict(X_te) - y_true) ** 2)):.3f}")
```

### Example 2: Early stopping and the learning-rate trade-off  ([`example_2.py`](example_2.py))

```python
from sklearn.datasets import make_regression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

X, y = make_regression(n_samples=3000, n_features=20, n_informative=10, noise=20, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
for lr in [1.0, 0.3, 0.1, 0.03]:
    m = GradientBoostingRegressor(learning_rate=lr, n_estimators=2000, max_depth=3, subsample=0.8,
                                  validation_fraction=0.15, n_iter_no_change=20, random_state=0).fit(X_tr, y_tr)
    print(f"learning_rate={lr:<5} trees used={m.n_estimators_:<5} test R²={m.score(X_te, y_te):.4f}")
```

### Example 3: HistGradientBoosting: fast, with native NaN and categorical support  ([`example_3.py`](example_3.py))

```python
import time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=30000, n_features=30, n_informative=12, random_state=0)
X[np.random.default_rng(0).random(X.shape) < 0.05] = np.nan
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
t = time.perf_counter()
hgb = HistGradientBoostingClassifier(max_iter=300, early_stopping=True, random_state=0).fit(X_tr, y_tr)
print(f"HistGradientBoosting: acc={hgb.score(X_te, y_te):.4f} in {time.perf_counter() - t:.1f}s (NaN handled natively)")
X_tr2 = np.nan_to_num(X_tr); X_te2 = np.nan_to_num(X_te)
t = time.perf_counter()
gb = GradientBoostingClassifier(n_estimators=100, random_state=0).fit(X_tr2[:10000], y_tr[:10000])
print(f"GradientBoosting (on a third of the data): acc={gb.score(X_te2, y_te):.4f} in {time.perf_counter() - t:.1f}s")
```

## Practice

1. Change the from-scratch version to do classification using the log-loss gradient (y − p).
2. Use `loss="quantile"` with alpha 0.1 and 0.9 to build a prediction interval.
3. Plot the staged predictions (`staged_predict`) to watch the model improve.

---

[⬅ Day 054](../Day-054-Boosting-AdaBoost/README.md) · [🏠 Home](../README.md) · [Day 056 ➡](../Day-056-XGBoost/README.md)
