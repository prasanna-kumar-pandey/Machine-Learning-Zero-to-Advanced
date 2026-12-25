# Day 057 · LightGBM and CatBoost

_Ensembles and Model Selection_

## LightGBM (Microsoft)
- **Leaf-wise** tree growth: it splits the leaf with the biggest loss reduction, so trees are deeper and more accurate, but it can overfit more easily. Control it with `num_leaves`.
- **Histogram binning**, **GOSS** (keeps the samples with large gradients) and **EFB** (bundles sparse features together) make it **very fast** on big data.
- **Native categorical support**, without one-hot encoding.
- Key parameters: `num_leaves` (31), `learning_rate`, `n_estimators`, `min_child_samples`, `feature_fraction`, `bagging_fraction`, `lambda_l1/l2`.

## CatBoost (Yandex)
- **The best at categorical features**: ordered target statistics avoid target leakage.
- **Symmetric (oblivious) trees**: fast prediction, and less overfitting.
- Great default settings, so it needs little tuning.

## Which one to choose?
| Situation | Choose |
|-----------|--------|
| Lots of categorical features | CatBoost |
| A very large dataset, and speed matters | LightGBM |
| General use, a mature ecosystem | XGBoost |
| No extra install | sklearn HistGradientBoosting |
Always try more than one, and compare them with CV.

## Examples

### Example 1: LightGBM with native categorical features  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)
n = 8000
df = pd.DataFrame({"city": rng.choice([f"c{i}" for i in range(40)], n), "plan": rng.choice(["basic", "pro", "max"], n),
                   "tenure": rng.integers(1, 60, n), "monthly": rng.gamma(3, 300, n)})
city_risk = {f"c{i}": rng.uniform(-1, 1) for i in range(40)}
logit = -1 + df.city.map(city_risk) * 1.5 - 0.04 * df.tenure + (df.plan == "basic") * 0.8
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
for c in ["city", "plan"]:
    df[c] = df[c].astype("category")
model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=0)
print("LightGBM CV AUC (native categoricals):", cross_val_score(model, df, y, cv=5, scoring="roc_auc").mean().round(4))
```

### Example 2: Comparing the boosting libraries  ([`example_2.py`](example_2.py))

```python
import time
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

X, y = make_classification(n_samples=20000, n_features=40, n_informative=15, random_state=0)
models = {"sklearn HistGB": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0),
          "XGBoost": xgb.XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, tree_method="hist", random_state=0),
          "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, verbose=-1, random_state=0)}
try:
    from catboost import CatBoostClassifier
    models["CatBoost"] = CatBoostClassifier(iterations=300, learning_rate=0.1, verbose=0, random_seed=0)
except ImportError:
    print("(CatBoost not installed: pip install catboost)")
for name, m in models.items():
    t = time.perf_counter()
    acc = cross_val_score(m, X, y, cv=3).mean()
    print(f"{name:<15} accuracy={acc:.4f}  time={time.perf_counter() - t:.1f}s")
```

### Example 3: LightGBM early stopping and num_leaves  ([`example_3.py`](example_3.py))

```python
import lightgbm as lgb
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

X, y = make_regression(n_samples=10000, n_features=30, n_informative=15, noise=15, random_state=1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, random_state=0)
for leaves in [7, 31, 127]:
    m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.05, num_leaves=leaves, verbose=-1, random_state=0)
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
    print(f"num_leaves={leaves:<4} best_iteration={m.best_iteration_:<5} test R²={m.score(X_te, y_te):.4f}")
```

## Practice

1. Install CatBoost and compare it with one-hot encoding + XGBoost on a categorical-heavy dataset.
2. Plot LightGBM's feature importance by gain vs by split.
3. Use LightGBM with `objective="quantile"` for a load-forecast interval.

---

[⬅ Day 056](../Day-056-XGBoost/README.md) · [🏠 Home](../README.md) · [Day 058 ➡](../Day-058-Stacking-and-Blending/README.md)
