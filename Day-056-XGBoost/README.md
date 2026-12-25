# Day 056 · XGBoost

_Ensembles and Model Selection_

## eXtreme Gradient Boosting
Gradient boosting with engineering and maths upgrades:
- **Second-order** (Newton) optimisation: it uses both the gradient and the Hessian.
- Regularisation on the trees themselves: `lambda` (L2), `alpha` (L1), `gamma` (the minimum gain needed to split).
- Built-in handling of missing values (it learns which direction they should go).
- Parallel, histogram-based tree building (`tree_method="hist"`), GPU support, early stopping.

## The most important hyperparameters
| Parameter | Typical values |
|-----------|----------------|
| `n_estimators` + `early_stopping_rounds` | 100–5000 |
| `learning_rate` (eta) | 0.01–0.3 |
| `max_depth` | 3–10 |
| `subsample`, `colsample_bytree` | 0.5–1.0 |
| `min_child_weight` | 1–10 |
| `reg_lambda`, `reg_alpha`, `gamma` | 0–10 |
| `scale_pos_weight` | (#neg / #pos) for imbalanced data |

## Tuning recipe
Fix the learning rate at 0.1 → tune the depth and min_child_weight → tune the subsampling → tune the regularisation → lower the learning rate and add trees with early stopping.

## Examples

### Example 1: XGBoost classifier with early stopping  ([`example_1.py`](example_1.py))

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, stratify=y_tr, random_state=0)
model = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          early_stopping_rounds=50, eval_metric="logloss", random_state=0)
model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
print("best iteration:", model.best_iteration, "| test accuracy:", round(model.score(X_te, y_te), 4),
      "| test AUC:", round(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]), 4))
```

### Example 2: XGBoost regression with missing values and feature importance  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.datasets import load_diabetes
from sklearn.model_selection import cross_val_score

data = load_diabetes(as_frame=True)
X = data.data.copy(); X[np.random.default_rng(0).random(X.shape) < 0.1] = np.nan
reg = xgb.XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8, reg_lambda=5, random_state=0)
print("CV R² with 10% missing values (no imputation needed):", cross_val_score(reg, X, data.target, cv=5, scoring="r2").mean().round(4))
reg.fit(X, data.target)
gain = pd.Series(reg.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
print("importance by gain:\n", gain.head(5).round(1).to_string())
```

### Example 3: Imbalanced data with scale_pos_weight  ([`example_3.py`](example_3.py))

```python
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.metrics import average_precision_score, recall_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=20000, weights=[0.98, 0.02], n_informative=6, random_state=4)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
ratio = (y_tr == 0).sum() / (y_tr == 1).sum()
for spw in [1, ratio ** 0.5, ratio]:
    m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, scale_pos_weight=spw, random_state=0).fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]
    print(f"scale_pos_weight={spw:6.1f}  PR-AUC={average_precision_score(y_te, p):.3f}  recall@0.5={recall_score(y_te, p >= 0.5):.3f}")
```

## Practice

1. Tune max_depth and min_child_weight with GridSearchCV around an XGBClassifier.
2. Plot the training and validation loss curves from `model.evals_result()`.
3. Compare XGBoost with a Random Forest on 3 datasets.

---

[⬅ Day 055](../Day-055-Gradient-Boosting-From-Scratch/README.md) · [🏠 Home](../README.md) · [Day 057 ➡](../Day-057-LightGBM-and-CatBoost/README.md)
