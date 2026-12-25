# Day 051 · Ensemble Learning: Voting and Averaging

_Ensembles and Model Selection_

## The wisdom of crowds
If several models make **different** (uncorrelated) mistakes, combining them cancels the errors out. Ensembles win most Kaggle competitions on tabular data.

## Types of ensembles
| Type | How it works | Reduces |
|------|--------------|---------|
| **Voting / averaging** | different models vote | variance |
| **Bagging** | the same model on bootstrap samples (Random Forest) | variance |
| **Boosting** | models trained in sequence, each fixing the last one's errors | bias (and variance) |
| **Stacking** | a meta-model learns how best to combine the base models | both |

## Voting
- **Hard voting**: a majority vote on the predicted labels.
- **Soft voting**: average the **probabilities** (usually better, but it needs calibrated `predict_proba`).
- Diversity matters more than individual strength: mix linear, tree-based and distance-based models.

## Examples

### Example 1: Why ensembles work: the maths of a majority vote  ([`example_1.py`](example_1.py))

```python
from math import comb

def majority_accuracy(n_models, p):
    """P(the majority is correct) when each independent model is correct with probability p."""
    return sum(comb(n_models, k) * p ** k * (1 - p) ** (n_models - k) for k in range(n_models // 2 + 1, n_models + 1))

for n in [1, 3, 11, 51, 101]:
    print(f"{n:>3} independent models at 60% accuracy each -> ensemble {majority_accuracy(n, 0.6):.3f}")
print("The catch: real models make CORRELATED mistakes, so the gain is smaller. Diversity is the key.")
```

### Example 2: Hard vs soft voting  ([`example_2.py`](example_2.py))

```python
from sklearn.datasets import make_moons
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

X, y = make_moons(n_samples=1000, noise=0.35, random_state=0)
models = [("lr", LogisticRegression()), ("knn", KNeighborsClassifier(15)), ("svc", SVC(probability=True, random_state=0)),
          ("tree", DecisionTreeClassifier(max_depth=5, random_state=0))]
for name, m in models:
    print(f"{name:<5} {cross_val_score(m, X, y, cv=5).mean():.4f}")
for voting in ["hard", "soft"]:
    print(f"{voting} voting: {cross_val_score(VotingClassifier(models, voting=voting), X, y, cv=5).mean():.4f}")
```

### Example 3: Averaging regressors  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import VotingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
regs = [("ridge", Ridge()), ("knn", make_pipeline(StandardScaler(), KNeighborsRegressor(20))),
        ("rf", RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0))]
for name, m in regs + [("average of all 3", VotingRegressor(regs))]:
    print(f"{name:<17} R² = {cross_val_score(m, X, y, cv=5, scoring='r2').mean():.4f}")
```

## Practice

1. Give the voting models weights with `weights=[2, 1, 1, 1]` and see how the score changes.
2. Measure the correlation between the errors of two models.
3. Build an ensemble of 5 KNNs with different k values. Does it help? Why or why not?

---

[⬅ Day 050](../Day-050-Handling-Imbalanced-Data/README.md) · [🏠 Home](../README.md) · [Day 052 ➡](../Day-052-Bagging-and-Random-Forest/README.md)
