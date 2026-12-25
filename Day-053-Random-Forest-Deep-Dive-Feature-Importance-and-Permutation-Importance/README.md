# Day 053 · Random Forest Deep Dive: Feature Importance and Permutation Importance

_Ensembles and Model Selection_

## Impurity-based importance (`feature_importances_`)
The total decrease in impurity contributed by each feature across all the trees.
⚠️ It's **biased** towards high-cardinality and continuous features, and it's computed on the **training** data.

## Permutation importance
**Shuffle** one feature's column in the **validation** set and measure how much the score drops. If the model gets worse, the feature mattered.
✅ Model-agnostic and measured on held-out data. ⚠️ Correlated features share the importance between them, so each can look less important than it is.

## Drop-column importance
Retrain the model without each feature. It's the most accurate and the most expensive.

## Other Random Forest uses
- **Proximity**: how often two samples end up in the same leaf (a similarity measure).
- `predict_proba` gives the fraction of trees voting for each class.
- Quantile regression forests give prediction intervals.

## Examples

### Example 1: Impurity vs permutation importance with a random noise feature  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

data = load_breast_cancer(as_frame=True)
X = data.data.iloc[:, :8].copy()
rng = np.random.default_rng(0)
X["random_id"] = rng.integers(0, 10000, len(X))          # pure noise with many unique values
X_tr, X_te, y_tr, y_te = train_test_split(X, data.target, random_state=0)
rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
perm = permutation_importance(rf, X_te, y_te, n_repeats=20, random_state=0)
df = pd.DataFrame({"impurity": rf.feature_importances_, "permutation": perm.importances_mean}, index=X.columns)
print(df.sort_values("permutation", ascending=False).round(4))
print("\nNote: the noise feature 'random_id' gets some impurity importance but ~0 permutation importance.")
```

### Example 2: Permutation importance from scratch  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

data = load_diabetes()
X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, random_state=0)
model = RandomForestRegressor(n_estimators=200, random_state=0).fit(X_tr, y_tr)
base = r2_score(y_te, model.predict(X_te))
rng = np.random.default_rng(0)
drops = {}
for j, name in enumerate(data.feature_names):
    scores = []
    for _ in range(10):
        Xp = X_te.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
        scores.append(base - r2_score(y_te, model.predict(Xp)))
    drops[name] = np.mean(scores)
for name, d in sorted(drops.items(), key=lambda kv: -kv[1])[:5]:
    print(f"{name:<5} R² drop when shuffled = {d:.4f}")
```

### Example 3: Drop-column importance and correlated features  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(1)
n = 1000
temp = rng.normal(30, 5, n)
temp_copy = temp + rng.normal(0, 0.3, n)                  # an almost-duplicate sensor
hour = rng.uniform(0, 24, n)
load = 5 * temp + 30 * np.sin(hour / 24 * 2 * np.pi) + rng.normal(0, 5, n)
X = np.column_stack([temp, temp_copy, hour]); names = ["temp", "temp_copy", "hour"]
rf = RandomForestRegressor(n_estimators=200, random_state=0)
base = cross_val_score(rf, X, load, cv=3).mean()
perm = permutation_importance(rf.fit(X, load), X, load, n_repeats=5, random_state=0).importances_mean
for j, nm in enumerate(names):
    drop = base - cross_val_score(rf, np.delete(X, j, axis=1), load, cv=3).mean()
    print(f"{nm:<10} permutation={perm[j]:.3f}  drop-column={drop:.4f}")
print("Each temperature sensor looks unimportant when dropped, because the other one covers for it.")
```

## Practice

1. Plot the permutation importances with their standard deviations as error bars.
2. Group correlated features together and permute them as a group.
3. Use Random Forest proximity to find the most similar wines to a given wine.

---

[⬅ Day 052](../Day-052-Bagging-and-Random-Forest/README.md) · [🏠 Home](../README.md) · [Day 054 ➡](../Day-054-Boosting-AdaBoost/README.md)
