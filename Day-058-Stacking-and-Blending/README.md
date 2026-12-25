# Day 058 · Stacking and Blending

_Ensembles and Model Selection_

## Stacking
1. Train several diverse **base models**.
2. Get their **out-of-fold** predictions on the training data (using CV, so nothing leaks).
3. Train a **meta-model** (usually a simple one, like logistic or ridge regression) on those predictions.
4. At test time, the base models predict, then the meta-model combines their predictions.

## Blending
A simpler version: train the base models on the training split, predict on a separate **holdout** split, and train the meta-model on the holdout predictions. Faster, but it uses less data.

## Tips
- **Diversity** is what makes it work: mix linear models, trees, KNN, SVMs and neural nets.
- Keep the meta-model simple to avoid overfitting.
- `passthrough=True` also gives the meta-model the original features.
- Gains are usually small (+0.5–2%) but they matter in competitions. In production, weigh that against the extra complexity.

## Examples

### Example 1: StackingClassifier in sklearn  ([`example_1.py`](example_1.py))

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
base = [("rf", RandomForestClassifier(n_estimators=200, random_state=0)),
        ("hgb", HistGradientBoostingClassifier(random_state=0)),
        ("svc", make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))),
        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(7)))]
for name, m in base:
    print(f"{name:<6} {cross_val_score(m, X, y, cv=cv).mean():.4f}")
stack = StackingClassifier(base, final_estimator=LogisticRegression(), cv=5)
print(f"STACK  {cross_val_score(stack, X, y, cv=cv).mean():.4f}")
```

### Example 2: Stacking from scratch with out-of-fold predictions  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsRegressor

X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
bases = [Ridge(alpha=0.5), RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0), KNeighborsRegressor(15)]
kf = KFold(5, shuffle=True, random_state=0)
oof = np.column_stack([cross_val_predict(b, X_tr, y_tr, cv=kf) for b in bases])     # no leakage
test_meta = np.column_stack([b.fit(X_tr, y_tr).predict(X_te) for b in bases])
meta = LinearRegression(positive=True).fit(oof, y_tr)
for b, col in zip(["ridge", "rf", "knn"], test_meta.T):
    print(f"{b:<6} test R² = {r2_score(y_te, col):.4f}")
print(f"stack  test R² = {r2_score(y_te, meta.predict(test_meta)):.4f}  | meta weights = {meta.coef_.round(3)}")
print("Stacking does NOT always win, especially on small, noisy data. Always validate it against the best single model.")
```

### Example 3: Blending with a holdout set  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=6000, n_features=25, n_informative=10, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
X_fit, X_hold, y_fit, y_hold = train_test_split(X_tr, y_tr, test_size=0.3, random_state=0)
bases = [RandomForestClassifier(n_estimators=200, random_state=0), ExtraTreesClassifier(n_estimators=200, random_state=0),
         LogisticRegression(max_iter=1000)]
hold = np.column_stack([b.fit(X_fit, y_fit).predict_proba(X_hold)[:, 1] for b in bases])
test = np.column_stack([b.predict_proba(X_te)[:, 1] for b in bases])
blender = LogisticRegression().fit(hold, y_hold)
for name, col in zip(["RF", "ET", "LR"], test.T):
    print(f"{name}: AUC {roc_auc_score(y_te, col):.4f}")
print(f"Blend: AUC {roc_auc_score(y_te, blender.predict_proba(test)[:, 1]):.4f}  | simple average: {roc_auc_score(y_te, test.mean(1)):.4f}")
```

## Practice

1. Add `passthrough=True` to the StackingClassifier and compare the scores.
2. Build a 2-level stack for regression with XGBoost as a base model.
3. When is a simple average better than a learned meta-model?

---

[⬅ Day 057](../Day-057-LightGBM-and-CatBoost/README.md) · [🏠 Home](../README.md) · [Day 059 ➡](../Day-059-Cross-Validation-Strategies/README.md)
