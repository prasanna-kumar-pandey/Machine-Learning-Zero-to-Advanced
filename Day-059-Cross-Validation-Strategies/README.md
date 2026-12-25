# Day 059 · Cross-Validation Strategies

_Ensembles and Model Selection_

## Why cross-validate?
One train/test split is **noisy**: you might get a lucky or unlucky split. CV averages over several splits, so you get a more reliable estimate **and** its uncertainty.

| Strategy | Use it for |
|----------|-----------|
| **KFold** (k = 5 or 10) | general regression |
| **StratifiedKFold** | classification (keeps the class ratios) |
| **RepeatedStratifiedKFold** | small datasets, a more stable estimate |
| **GroupKFold** | several rows per patient, user or machine |
| **TimeSeriesSplit** | temporal data (expanding window, never use the future) |
| **LeaveOneOut** | very small datasets (expensive) |
| **ShuffleSplit** | random subsampling |
| **Nested CV** | an honest estimate **while also tuning** hyperparameters |

## Tools
- `cross_val_score`: one metric.
- `cross_validate`: several metrics, timings and train scores.
- `cross_val_predict`: out-of-fold predictions, for plots or stacking.

Report the result as **mean ± std** across the folds.

## Examples

### Example 1: Comparing CV strategies  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (KFold, StratifiedKFold, RepeatedStratifiedKFold, ShuffleSplit, LeaveOneOut, cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
for name, cv in [("KFold(5)", KFold(5, shuffle=True, random_state=0)), ("StratifiedKFold(10)", StratifiedKFold(10, shuffle=True, random_state=0)),
                 ("Repeated 5x3", RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)), ("ShuffleSplit", ShuffleSplit(10, test_size=0.2, random_state=0))]:
    s = cross_val_score(model, X, y, cv=cv)
    print(f"{name:<20} {s.mean():.4f} ± {s.std():.4f}  ({len(s)} fits)")
loo = cross_val_score(model, X[:150], y[:150], cv=LeaveOneOut())
print(f"LeaveOneOut (first 150 rows): {loo.mean():.4f} with {len(loo)} fits")
```

### Example 2: GroupKFold: avoiding leakage when patients repeat  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

rng = np.random.default_rng(0)
patients = np.repeat(np.arange(60), 10)                      # 10 scans per patient
patient_signature = rng.normal(size=(60, 5))[patients]       # scans from the same patient look alike
X = patient_signature + rng.normal(0, 0.3, (600, 5))
y = rng.integers(0, 2, 60)[patients]                         # the label doesn't depend on the features at all!
rf = RandomForestClassifier(n_estimators=100, random_state=0)
print("KFold (leaky)  :", cross_val_score(rf, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean().round(3), "<- memorises the patients")
print("GroupKFold     :", cross_val_score(rf, X, y, cv=GroupKFold(5), groups=patients).mean().round(3), "<- honest ≈ 0.5")
```

### Example 3: Nested cross-validation for honest tuning  ([`example_3.py`](example_3.py))

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_wine(return_X_y=True)
inner = StratifiedKFold(3, shuffle=True, random_state=1)
outer = StratifiedKFold(5, shuffle=True, random_state=2)
search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1, 1]}, cv=inner)
search.fit(X, y)
print("non-nested (optimistic) best score:", round(search.best_score_, 4))
nested = cross_val_score(search, X, y, cv=outer)
print(f"nested CV (honest) estimate: {nested.mean():.4f} ± {nested.std():.4f}")
```

## Practice

1. Use `cross_validate` to get the train and test scores and spot overfitting.
2. Plot the out-of-fold predictions vs the truth for a regression model.
3. Use TimeSeriesSplit with a gap between train and test.

---

[⬅ Day 058](../Day-058-Stacking-and-Blending/README.md) · [🏠 Home](../README.md) · [Day 060 ➡](../Day-060-Hyperparameter-Tuning-Grid-Random-Successive-Halving-and-Bayesian-Search/README.md)
