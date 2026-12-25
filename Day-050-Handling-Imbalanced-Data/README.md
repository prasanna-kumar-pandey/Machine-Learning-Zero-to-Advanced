# Day 050 · Handling Imbalanced Data

_Classification_

## The problem
When 99% of the data is "normal", a model can be 99% accurate and **useless**. Fraud, faults, diseases and churn are all imbalanced problems.

## Toolbox
| Approach | Methods |
|----------|---------|
| **Use the right metrics** | precision, recall, F1, PR-AUC, MCC (**not accuracy**) |
| **Class weights** | `class_weight="balanced"` (errors on the rare class cost more) |
| **Resampling** | random oversampling, random undersampling |
| **Synthetic samples** | **SMOTE** (interpolate between minority neighbours), ADASYN |
| **Threshold moving** | lower the threshold for the rare class |
| **Algorithms** | balanced random forest, boosting, anomaly detection |
| **More data** | collect more minority examples |

⚠️ **Resample only the training data, inside the CV loop.** Never resample the test set! (The `imbalanced-learn` library's pipelines do this correctly.)

## Examples

### Example 1: Class weights and threshold moving  ([`example_1.py`](example_1.py))

```python
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score, f1_score, average_precision_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=20000, weights=[0.99, 0.01], n_informative=4, class_sep=1.2, random_state=2)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
plain = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
weighted = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_tr, y_tr)
for name, m, t in [("plain @0.5", plain, 0.5), ("plain @0.1", plain, 0.1), ("balanced @0.5", weighted, 0.5)]:
    p = (m.predict_proba(X_te)[:, 1] >= t).astype(int)
    print(f"{name:<14} precision={precision_score(y_te, p, zero_division=0):.3f} recall={recall_score(y_te, p):.3f} F1={f1_score(y_te, p):.3f}")
print("Class weights and lower thresholds catch MORE positives (recall up) but raise false alarms (precision down).")
print("PR-AUC (independent of the threshold):", round(average_precision_score(y_te, plain.predict_proba(X_te)[:, 1]), 3))
```

### Example 2: SMOTE from scratch  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.neighbors import NearestNeighbors

def smote(X_min, n_new, k=5, seed=0):
    rng = np.random.default_rng(seed)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_min)
    _, idx = nn.kneighbors(X_min)
    out = []
    for _ in range(n_new):
        i = rng.integers(len(X_min)); j = idx[i, rng.integers(1, k + 1)]
        out.append(X_min[i] + rng.random() * (X_min[j] - X_min[i]))     # a random point on the line between them
    return np.array(out)

rng = np.random.default_rng(1)
X_min = rng.normal([3, 3], 0.6, (20, 2))
synthetic = smote(X_min, 80)
print("minority before:", len(X_min), "| synthetic created:", len(synthetic))
print("original mean:", X_min.mean(0).round(2), "| synthetic mean:", synthetic.mean(0).round(2), "-> same region, new points")
```

### Example 3: Resampling correctly inside cross-validation  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, cross_validate, StratifiedKFold

class RandomOversampleClassifier(BaseEstimator, ClassifierMixin):
    """Oversamples the minority class ONLY on the data passed to fit (the training folds)."""
    def __init__(self, estimator=None, seed=0):
        self.estimator, self.seed = estimator, seed
    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        minority = np.flatnonzero(y == 1)
        extra = rng.choice(minority, size=(y == 0).sum() - len(minority), replace=True)
        idx = np.concatenate([np.arange(len(y)), extra])
        self.model_ = clone(self.estimator).fit(X[idx], y[idx]); self.classes_ = self.model_.classes_
        return self
    def predict(self, X): return self.model_.predict(X)

X, y = make_classification(n_samples=5000, weights=[0.97, 0.03], n_informative=5, random_state=3)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
hgb = HistGradientBoostingClassifier(random_state=0)
models = {"HGB plain": hgb,
          "HGB class_weight=balanced": HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
          "HGB + oversampling (CV-safe)": RandomOversampleClassifier(hgb)}
for name, m in models.items():
    s = cross_validate(m, X, y, cv=cv, scoring=["f1", "recall", "precision"])
    print(f"{name:<29} F1={s['test_f1'].mean():.3f} recall={s['test_recall'].mean():.3f} precision={s['test_precision'].mean():.3f}")
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import make_pipeline
    print("imblearn SMOTE + HGB F1:", cross_val_score(make_pipeline(SMOTE(random_state=0), hgb), X, y, cv=cv, scoring="f1").mean().round(3))
except ImportError:
    print("(pip install imbalanced-learn for the SMOTE and ADASYN pipelines)")
```

## Practice

1. Show the leakage that happens when you oversample BEFORE splitting.
2. Compare random undersampling with oversampling on the same data.
3. For a 1:1000 problem, which metric would you report to your manager?

---

[⬅ Day 049](../Day-049-Decision-Trees-Pruning-Regression-Trees-and-Visualization/README.md) · [🏠 Home](../README.md) · [Day 051 ➡](../Day-051-Ensemble-Learning-Voting-and-Averaging/README.md)
