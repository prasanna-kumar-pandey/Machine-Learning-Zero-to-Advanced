# Day 103 · Common Machine Learning Mistakes (and How to Avoid Them)

_MLOps and Career_

| # | Mistake | Fix |
|---|---------|-----|
| 1 | Preprocessing (scaling, imputing, selecting) **before** the split | pipelines + CV |
| 2 | Tuning on the test set | validation or CV for tuning; touch the test set once |
| 3 | Shuffling time series | time-based splits |
| 4 | The same entity (patient, user) in train and test | GroupKFold |
| 5 | Using accuracy on imbalanced data | precision, recall, F1, PR-AUC |
| 6 | Features that aren't available at prediction time | ask "would I know this when I predict?" |
| 7 | Not scaling for KNN, SVM, PCA or neural nets | StandardScaler in the pipeline |
| 8 | Label-encoding nominal features for linear models | one-hot encoding |
| 9 | Ignoring the baseline | always compare with a Dummy model or naive forecast |
| 10 | Trusting one train/test split | CV with mean ± std |
| 11 | Data snooping in EDA (choosing features on all the data) | do the EDA on the training data only |
| 12 | Forgetting `model.eval()` and `no_grad` in PyTorch | always switch modes |
| 13 | Not setting seeds, and not saving the pipeline | reproducibility checklist |
| 14 | Optimising the wrong metric | align it with the business cost |
| 15 | Assuming the deployed model stays good | monitor drift, plan for retraining |
| 16 | Over-engineering (deep learning on 500 rows) | start simple |
| 17 | Ignoring error analysis | look at the worst predictions |
| 18 | Duplicate rows across splits | de-duplicate before splitting |
| 19 | Extrapolating with trees | know your model's limits; use linear models or features |
| 20 | Not checking the data for quality issues | validate the schema, ranges and units |

## Examples

### Example 1: Mistakes 1 and 2: scaling before splitting, and tuning on the test set  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=300, n_features=50, n_informative=3, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
best_k, best_score = None, 0
for k in range(1, 40):                                        # ❌ choosing k by looking at the TEST score
    s = make_pipeline(StandardScaler(), KNeighborsClassifier(k)).fit(X_tr, y_tr).score(X_te, y_te)
    if s > best_score: best_k, best_score = k, s
print(f"❌ tuned on the test set: k={best_k}, 'test' accuracy {best_score:.3f} (optimistic!)")
grid = GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": range(1, 40)}, cv=5).fit(X_tr, y_tr)
print(f"✅ tuned with CV on train: k={grid.best_params_['kneighborsclassifier__n_neighbors']}, honest test accuracy {grid.score(X_te, y_te):.3f}")
```

### Example 2: Mistakes 3 and 18: shuffled time series and duplicates across splits  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
t = np.arange(2000)
y = np.cumsum(rng.normal(0, 1, 2000)) + 50                    # a random-walk price
X = np.column_stack([t, np.sin(t / 50)])
rf = RandomForestRegressor(n_estimators=100, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)  # ❌ shuffled
print(f"❌ shuffled split R² = {rf.fit(Xtr, ytr).score(Xte, yte):.3f} (it interpolates between neighbouring days)")
print(f"✅ time split R²     = {rf.fit(X[:1600], y[:1600]).score(X[1600:], y[1600:]):.3f} (real forecasting is HARD)")
df = pd.DataFrame(rng.normal(size=(500, 5))); df = pd.concat([df, df.sample(200, random_state=0)])   # 200 duplicated rows
tr, te = train_test_split(df, random_state=0)
print("duplicate rows shared between train and test:", len(pd.merge(tr.drop_duplicates(), te.drop_duplicates())))
```

### Example 3: Mistakes 12 and 19: forgetting eval(), and trees can't extrapolate  ([`example_3.py`](example_3.py))

```python
import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.Dropout(0.5), torch.nn.Linear(32, 1))
x = torch.randn(1, 4)
print("❌ train mode, same input, different outputs:", [round(net(x).item(), 3) for _ in range(3)])
net.eval()
with torch.no_grad():
    print("✅ eval mode, deterministic:", [round(net(x).item(), 3) for _ in range(3)])

X = np.arange(0, 100).reshape(-1, 1); y = 3 * X.ravel() + 10
future = np.array([[150], [200]])
print("Random Forest predictions for x = 150, 200:", RandomForestRegressor(random_state=0).fit(X, y).predict(future).round(0), "<- stuck at the training max")
print("Linear model predictions for x = 150, 200:", LinearRegression().fit(X, y).predict(future).round(0), "<- the true values are 460 and 610")
```

## Practice

1. Audit one of your old projects for these 20 mistakes.
2. Create a "leakage checklist" for your team.
3. Explain mistake 6 with an example from electricity billing or fraud detection.

---

[⬅ Day 102](../Day-102-Machine-Learning-Interview-Questions-with-Answers/README.md) · [🏠 Home](../README.md)
