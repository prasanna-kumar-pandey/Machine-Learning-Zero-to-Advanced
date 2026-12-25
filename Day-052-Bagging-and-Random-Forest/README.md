# Day 052 · Bagging and Random Forest

_Ensembles and Model Selection_

## Bagging (Bootstrap AGGregatING)
1. Draw B **bootstrap samples** (sampling with replacement, each the same size as the data).
2. Train one high-variance model (a deep tree) on each.
3. Average the predictions (regression) or take a vote (classification).

Each bootstrap sample contains about 63% of the unique rows. The other ~37% are **out-of-bag (OOB)** rows, which give you a free validation set.

## Random Forest = bagging + random feature subsets
At **each split**, only consider a random subset of the features (`max_features`, default √d for classification). This **de-correlates the trees**, so averaging helps more.

## Key hyperparameters
`n_estimators` (more is better, with diminishing returns), `max_features`, `max_depth`, `min_samples_leaf`, `class_weight`, `n_jobs=-1`

## Strengths
Excellent default performance, hard to overfit by adding trees, handles non-linearity and mixed data without scaling, gives OOB scores and feature importances. Weaknesses: it's large and slow to predict, and it can't extrapolate beyond the training range.

## Examples

### Example 1: Bagging from scratch vs a single tree  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(n_samples=2000, n_features=20, n_informative=8, flip_y=0.05, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
rng = np.random.default_rng(0)
single = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
print("single deep tree:", round(single.score(X_te, y_te), 3))
votes = []
for b in range(1, 101):
    idx = rng.integers(0, len(X_tr), len(X_tr))                   # bootstrap sample
    votes.append(DecisionTreeClassifier(random_state=b).fit(X_tr[idx], y_tr[idx]).predict(X_te))
    if b in (1, 5, 25, 100):
        print(f"bagging {b:>3} trees: {((np.mean(votes, axis=0) > 0.5) == y_te).mean():.3f}")
print("unique rows in one bootstrap sample:", round(len(np.unique(rng.integers(0, 1000, 1000))) / 1000, 3), "(theory 0.632)")
```

### Example 2: Random Forest vs bagging vs one tree  ([`example_2.py`](example_2.py))

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
models = {"Decision tree": DecisionTreeClassifier(random_state=0),
          "Bagging (all features)": BaggingClassifier(DecisionTreeClassifier(), n_estimators=200, random_state=0),
          "Random Forest (sqrt features)": RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1),
          "Extra Trees (random splits)": ExtraTreesClassifier(n_estimators=200, random_state=0, n_jobs=-1)}
for name, m in models.items():
    print(f"{name:<30} {cross_val_score(m, X, y, cv=5).mean():.4f}")
```

### Example 3: The number of trees and the OOB score  ([`example_3.py`](example_3.py))

```python
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier

X, y = load_wine(return_X_y=True)
for n in [5, 20, 50, 200, 500]:
    rf = RandomForestClassifier(n_estimators=n, oob_score=True, random_state=0, n_jobs=-1).fit(X, y)
    print(f"trees={n:<4} OOB accuracy={rf.oob_score_:.4f}")
for mf in [1, "sqrt", 0.5, None]:
    rf = RandomForestClassifier(n_estimators=300, max_features=mf, oob_score=True, random_state=0, n_jobs=-1).fit(X, y)
    print(f"max_features={str(mf):<5} OOB={rf.oob_score_:.4f}")
```

## Practice

1. Build a RandomForestRegressor for the diabetes data and compare it with Ridge.
2. Show that a Random Forest can't extrapolate: train on x in [0, 10] and predict at x = 20.
3. Measure how long training and prediction take as `n_estimators` grows.

---

[⬅ Day 051](../Day-051-Ensemble-Learning-Voting-and-Averaging/README.md) · [🏠 Home](../README.md) · [Day 053 ➡](../Day-053-Random-Forest-Deep-Dive-Feature-Importance-and-Permutation-Importance/README.md)
