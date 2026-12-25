# Day 049 · Decision Trees: Pruning, Regression Trees and Visualization

_Classification_

## Controlling overfitting (pre-pruning)
`max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`, `min_impurity_decrease`, `max_features`

## Post-pruning: cost-complexity pruning (ccp_alpha)
Grow a full tree, then remove the branches whose improvement in impurity isn't worth the extra leaves. `cost_complexity_pruning_path` gives you the candidate alphas; choose one with CV.

## Regression trees
Each leaf predicts the **mean** of its samples, and splits minimise MSE. The predictions are **piecewise constant** (step functions).

## Visualisation
`plot_tree`, `export_text`, `export_graphviz`, and the dtreeviz library.

## Trees are the building blocks of
Random Forests, Gradient Boosting, XGBoost, LightGBM, CatBoost, and Isolation Forest.

## Examples

### Example 1: Cost-complexity pruning with CV  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X_tr, y_tr)
alphas = path.ccp_alphas[::2]
scores = [cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=0), X_tr, y_tr, cv=5).mean() for a in alphas]
best = alphas[int(np.argmax(scores))]
full = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
pruned = DecisionTreeClassifier(ccp_alpha=best, random_state=0).fit(X_tr, y_tr)
print(f"full tree:   {full.get_n_leaves()} leaves, test acc {full.score(X_te, y_te):.3f}")
print(f"pruned tree: {pruned.get_n_leaves()} leaves, test acc {pruned.score(X_te, y_te):.3f} (ccp_alpha={best:.4f})")
```

### Example 2: Regression trees make step functions  ([`example_2.py`](example_2.py))

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
hour = np.sort(rng.uniform(0, 24, 300)).reshape(-1, 1)
load = 300 + 120 * np.sin((hour.ravel() - 7) / 24 * 2 * np.pi) + rng.normal(0, 20, 300)
grid = np.linspace(0, 24, 500).reshape(-1, 1)
plt.scatter(hour, load, s=8, alpha=0.4, label="data")
for d in [2, 4, 10]:
    m = DecisionTreeRegressor(max_depth=d).fit(hour, load)
    plt.plot(grid, m.predict(grid), label=f"depth {d} (R²={m.score(hour, load):.2f})")
    print(f"depth {d}: {m.get_n_leaves()} constant steps")
plt.legend(); plt.xlabel("hour"); plt.ylabel("MW"); plt.title("A regression tree predicts with step functions"); plt.show()
```

### Example 3: Plotting a tree  ([`example_3.py`](example_3.py))

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier, plot_tree

wine = load_wine()
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(wine.data, wine.target)
plt.figure(figsize=(14, 6))
plot_tree(tree, feature_names=wine.feature_names, class_names=list(wine.target_names), filled=True, rounded=True, fontsize=8)
plt.title("Wine classifier: each box shows the rule, gini, samples and class counts")
print("depth:", tree.get_depth(), "| leaves:", tree.get_n_leaves(), "| accuracy:", round(tree.score(wine.data, wine.target), 3))
plt.show()
```

## Practice

1. Tune `min_samples_leaf` and `max_depth` together with GridSearchCV.
2. Turn a fitted tree into Python if/else code automatically from `tree_`.
3. Compare the shapes of a regression tree's predictions and KNN regression's predictions.

---

[⬅ Day 048](../Day-048-Decision-Trees-How-They-Split/README.md) · [🏠 Home](../README.md) · [Day 050 ➡](../Day-050-Handling-Imbalanced-Data/README.md)
