# Day 048 · Decision Trees: How They Split

_Classification_

## The idea
A tree asks yes/no questions (`petal_length ≤ 2.45?`) and splits the data recursively until the leaves are pure (or a stopping rule kicks in).

## Choosing a split: impurity
| Criterion | Formula | Used by |
|-----------|---------|---------|
| **Gini** | 1 − Σpₖ² | CART (sklearn's default) |
| **Entropy** | −Σpₖ log pₖ | ID3 / C4.5 |
| MSE / variance | Σ(y − ȳ)² | regression trees |

**Information gain** = the parent's impurity − the weighted impurity of the children. The tree picks the feature and threshold that **maximise** it (a greedy search).

## Pros and cons
✅ Interpretable, handles mixed features, **no scaling needed**, captures non-linearity and interactions, built-in feature importance.
❌ **Overfits easily** (high variance), is unstable (small changes in the data give a different tree), and has step-shaped boundaries that are axis-aligned.

## Examples

### Example 1: A decision tree from scratch with Gini  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - (p ** 2).sum()

def best_split(X, y):
    best = (None, None, gini(y))
    for f in range(X.shape[1]):
        for t in np.unique(X[:, f]):
            left = X[:, f] <= t
            if left.all() or (~left).all():
                continue
            w = (left.mean() * gini(y[left]) + (~left).mean() * gini(y[~left]))
            if w < best[2]:
                best = (f, t, w)
    return best

def build(X, y, depth=0, max_depth=3):
    f, t, _ = best_split(X, y)
    if depth == max_depth or f is None or gini(y) == 0:
        return int(np.bincount(y).argmax())
    left = X[:, f] <= t
    return (f, t, build(X[left], y[left], depth + 1, max_depth), build(X[~left], y[~left], depth + 1, max_depth))

def predict_one(node, x):
    while isinstance(node, tuple):
        f, t, l, r = node
        node = l if x[f] <= t else r
    return node

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
tree = build(X_tr, y_tr)
print("root split: feature", tree[0], "<=", tree[1])
print("test accuracy:", np.mean([predict_one(tree, x) == t for x, t in zip(X_te, y_te)]).round(3))
```

### Example 2: Gini vs entropy and reading a tree  ([`example_2.py`](example_2.py))

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import cross_val_score

iris = load_iris()
for crit in ["gini", "entropy", "log_loss"]:
    print(crit, cross_val_score(DecisionTreeClassifier(criterion=crit, max_depth=3, random_state=0), iris.data, iris.target, cv=5).mean().round(4))
tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(iris.data, iris.target)
print(export_text(tree, feature_names=list(iris.feature_names)))
print("feature importances:", dict(zip(iris.feature_names, tree.feature_importances_.round(3).tolist())))
```

### Example 3: Trees overfit: depth vs train and test accuracy  ([`example_3.py`](example_3.py))

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
for d in [1, 2, 3, 5, 8, None]:
    t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_tr, y_tr)
    print(f"max_depth={str(d):<5} leaves={t.get_n_leaves():<3} train={t.score(X_tr, y_tr):.3f} test={t.score(X_te, y_te):.3f}")
```

## Practice

1. Add entropy as an option to the from-scratch tree.
2. Write `predict` for regression trees (the mean of each leaf).
3. Retrain a tree on 5 bootstrap samples and look at how unstable it is.

---

[⬅ Day 047](../Day-047-SVM-Kernels-Non-Linear-Decision-Boundaries/README.md) · [🏠 Home](../README.md) · [Day 049 ➡](../Day-049-Decision-Trees-Pruning-Regression-Trees-and-Visualization/README.md)
