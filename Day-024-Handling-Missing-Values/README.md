# Day 024 · Handling Missing Values

_Data Preprocessing_

## Types of missingness
- **MCAR** (missing completely at random): it's safe to drop rows or impute.
- **MAR** (missing at random): missingness depends on other observed features, so impute using those features.
- **MNAR** (missing not at random): the missingness itself carries information (for example, high earners hide their income), so **add a missing-indicator feature**.

## Strategies
| Method | When to use it |
|--------|----------------|
| Drop rows | very few missing rows (under ~5%) |
| Drop column | mostly missing (over 60–70%) |
| Mean / median | numeric (prefer the median when the data is skewed) |
| Most frequent / "Missing" | categorical |
| Forward / back fill, interpolation | time series |
| **KNNImputer** | similar rows have similar values |
| **IterativeImputer** (MICE) | model each feature from the others |
| Missing indicator | when missingness might be informative |

⚠️ **Fit the imputer on the training data only**, then transform the test data. Otherwise you leak information.

Tree models such as HistGradientBoosting, XGBoost and LightGBM can handle NaN natively.

## Examples

### Example 1: SimpleImputer strategies and missing indicators  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

df = pd.DataFrame({"age": [25, np.nan, 35, 41, np.nan, 29],
                   "income": [30, 45, np.nan, 120, 52, np.nan],
                   "city": ["KKR", "DEL", np.nan, "DEL", "DEL", "AMB"]})
print("missing per column:\n", df.isna().sum().to_string())
num = SimpleImputer(strategy="median", add_indicator=True)
out = num.fit_transform(df[["age", "income"]])
print(pd.DataFrame(out, columns=["age", "income", "age_was_missing", "income_was_missing"]))
cat = SimpleImputer(strategy="most_frequent")
print("city:", cat.fit_transform(df[["city"]]).ravel())
```

### Example 2: KNN and iterative imputation compared  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer

X = load_diabetes().data
rng = np.random.default_rng(0)
mask = rng.random(X.shape) < 0.15               # hide 15% of the values
X_missing = X.copy(); X_missing[mask] = np.nan
for name, imp in [("mean", SimpleImputer()), ("median", SimpleImputer(strategy="median")),
                  ("KNN (k=5)", KNNImputer(n_neighbors=5)), ("Iterative", IterativeImputer(random_state=0))]:
    filled = imp.fit_transform(X_missing)
    rmse = np.sqrt(np.mean((filled[mask] - X[mask]) ** 2))
    print(f"{name:<10} RMSE on the hidden values: {rmse:.5f}")
```

### Example 3: Leakage-free imputation inside a pipeline  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

X, y = load_breast_cancer(return_X_y=True)
X = X.copy(); X[np.random.default_rng(1).random(X.shape) < 0.2] = np.nan
pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
print("impute + logistic regression CV accuracy:", cross_val_score(pipe, X, y, cv=5).mean().round(4))
print("HistGradientBoosting (handles NaN natively):", cross_val_score(HistGradientBoostingClassifier(), X, y, cv=5).mean().round(4))
```

## Practice

1. Compare how the choice of imputation method affects a model's accuracy.
2. Interpolate the gaps in an hourly load time series.
3. Find a case where a missing indicator improves the model.

---

[⬅ Day 023](../Day-023-Exploratory-Data-Analysis-EDA-Workflow/README.md) · [🏠 Home](../README.md) · [Day 025 ➡](../Day-025-Outlier-Detection-and-Treatment/README.md)
