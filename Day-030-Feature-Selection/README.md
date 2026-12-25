# Day 030 · Feature Selection

_Data Preprocessing_

## Why select features?
Fewer features mean **less overfitting**, faster training, easier interpretation and cheaper data collection.

## Three families
| Family | Methods | Notes |
|--------|---------|-------|
| **Filter** | VarianceThreshold, correlation, chi², ANOVA F-test, mutual information | fast and model-agnostic |
| **Wrapper** | RFE, RFECV, Sequential forward/backward selection | uses a model; slower but accurate |
| **Embedded** | L1 (Lasso) coefficients, tree importances, `SelectFromModel` | selection happens during training |

## Tips
- Remove near-constant features and duplicates first.
- Drop one of each highly correlated pair (|r| > 0.9).
- **Select inside the CV pipeline.** Choosing features on the whole dataset leaks information and inflates your scores.
- Permutation importance is more reliable than impurity-based importance.

## Examples

### Example 1: Filter methods: variance, ANOVA F, chi² and mutual information  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, chi2, mutual_info_classif

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X2 = X.assign(constant=1.0)
print("VarianceThreshold removed:", list(X2.columns[~VarianceThreshold(0.0).fit(X2).get_support()]))
scores = pd.DataFrame({"F": f_classif(X, y)[0], "chi2": chi2(X, y)[0],
                       "MI": mutual_info_classif(X, y, random_state=0)}, index=X.columns)
print(scores.rank(ascending=False).mean(axis=1).sort_values().head(6).index.tolist(), "<- top features by average rank")
best = SelectKBest(f_classif, k=5).fit(X, y)
print("SelectKBest(k=5):", list(X.columns[best.get_support()]))
```

### Example 2: Wrapper methods: RFE and sequential selection  ([`example_2.py`](example_2.py))

```python
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import RFECV, SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np

data = load_breast_cancer()
X = StandardScaler().fit_transform(data.data); y = data.target
rfe = RFECV(LogisticRegression(max_iter=2000), step=2, cv=5).fit(X, y)
print("RFECV chose", rfe.n_features_, "features:", data.feature_names[rfe.support_].tolist()[:6], "...")
sfs = SequentialFeatureSelector(LogisticRegression(max_iter=2000), n_features_to_select=4, direction="forward", cv=3).fit(X, y)
print("Forward selection (4):", data.feature_names[sfs.get_support()].tolist())
```

### Example 3: Embedded selection and the leakage trap  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))            # pure noise features
y = rng.integers(0, 2, 100)                 # random labels: the true accuracy is 50%
leaky = SelectKBest(f_classif, k=20).fit(X, y).transform(X)        # WRONG: selected using every row
print("selection BEFORE CV (leakage): accuracy =", cross_val_score(LogisticRegression(), leaky, y, cv=5).mean().round(3))
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
print("selection INSIDE the pipeline (honest): accuracy =", cross_val_score(pipe, X, y, cv=5).mean().round(3))
l1 = SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=0.1))
from sklearn.datasets import load_breast_cancer
Xb, yb = load_breast_cancer(return_X_y=True)
from sklearn.preprocessing import StandardScaler
print("L1 kept", l1.fit(StandardScaler().fit_transform(Xb), yb).get_support().sum(), "of 30 breast cancer features")
```

## Practice

1. Plot how accuracy changes as you vary k in SelectKBest from 1 to 30.
2. Compare Random Forest importance with permutation importance on the same data.
3. Explain why Example 3's leaky approach gets far more than 50% accuracy on noise.

---

[⬅ Day 029](../Day-029-Feature-Engineering/README.md) · [🏠 Home](../README.md) · [Day 031 ➡](../Day-031-Train-Validation-Test-Splits-and-Data-Leakage/README.md)
