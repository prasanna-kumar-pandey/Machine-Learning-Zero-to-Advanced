# Day 032 · Scikit-learn API, Pipelines and ColumnTransformer

_Data Preprocessing_

## The consistent sklearn API
| Object | Methods |
|--------|---------|
| **Estimator** | `fit(X, y)` |
| **Predictor** | `predict(X)`, `predict_proba(X)`, `score(X, y)` |
| **Transformer** | `fit(X)`, `transform(X)`, `fit_transform(X)` |
| Learned attributes | end in an underscore: `coef_`, `mean_`, `feature_importances_` |
| Hyperparameters | `get_params()`, `set_params()` |

## Pipelines: the professional way to do ML
`Pipeline([("impute", ...), ("scale", ...), ("model", ...)])`
- **No leakage**: every step is fitted on the training folds only.
- One object to `fit`, `predict`, tune, save and deploy.
- Tune any step's settings with `step__param` names: `model__C`.

## ColumnTransformer
Applies **different preprocessing to different columns**: numeric columns are imputed and scaled, categorical ones are imputed and one-hot encoded.

## Custom transformers
Subclass `BaseEstimator` and `TransformerMixin`, or use `FunctionTransformer`.

## Examples

### Example 1: A full preprocessing pipeline for mixed data  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(0)
n = 800
df = pd.DataFrame({"age": rng.integers(18, 70, n).astype(float), "income": rng.gamma(3, 15, n),
                   "city": rng.choice(["Delhi", "Pune", "KKR", None], n), "plan": rng.choice(["basic", "pro"], n)})
df.loc[rng.random(n) < 0.1, "income"] = np.nan
y = ((df.age < 30) & (df.plan == "basic") | (rng.random(n) < 0.1)).astype(int)

num_cols, cat_cols = ["age", "income"], ["city", "plan"]
pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
model = Pipeline([("pre", pre), ("clf", LogisticRegression())])
X_tr, X_te, y_tr, y_te = train_test_split(df, y, stratify=y, random_state=0)
model.fit(X_tr, y_tr)
print("test accuracy:", round(model.score(X_te, y_te), 3))
print("features going into the model:", list(model[:-1].get_feature_names_out()))
```

### Example 2: A custom transformer class  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip each feature to the [low, high] percentiles learned on the training data."""
    def __init__(self, low=1, high=99):
        self.low, self.high = low, high
    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.percentile(X, [self.low, self.high], axis=0)
        return self
    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 3))
y = X[:, 0] * 2 + rng.normal(size=300)
X[::25] *= 40                       # sensor glitches corrupt 4% of the rows AFTER y was measured
for name, pipe in [("Ridge", Ridge()), ("Clipper(5, 95) + Ridge", make_pipeline(OutlierClipper(5, 95), Ridge()))]:
    print(f"{name:<23} CV R² = {cross_val_score(pipe, X, y, cv=5).mean():.3f}")
print("parameters of the custom step:", OutlierClipper(low=5).get_params())
```

### Example 3: Inspecting, tuning and reusing a pipeline  ([`example_3.py`](example_3.py))

```python
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_wine(return_X_y=True)
pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA()), ("svm", SVC())])
grid = GridSearchCV(pipe, {"pca__n_components": [2, 5, 10], "svm__C": [0.1, 1, 10]}, cv=5).fit(X, y)
print("best params:", grid.best_params_, "| CV accuracy:", round(grid.best_score_, 3))
best = grid.best_estimator_
print("steps:", [name for name, _ in best.steps])
print("explained variance of the chosen PCA:", best.named_steps["pca"].explained_variance_ratio_.sum().round(3))
print("predict the first 3 wines:", best.predict(X[:3]))
```

## Practice

1. Add a feature-selection step to the mixed-data pipeline and tune its `k`.
2. Write a custom transformer that adds a log of each feature.
3. Use `set_output(transform="pandas")` to get DataFrames out of a ColumnTransformer.

---

[⬅ Day 031](../Day-031-Train-Validation-Test-Splits-and-Data-Leakage/README.md) · [🏠 Home](../README.md) · [Day 033 ➡](../Day-033-Simple-Linear-Regression/README.md)
