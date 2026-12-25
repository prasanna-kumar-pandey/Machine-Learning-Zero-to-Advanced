# Day 049 · Decision Trees: Pruning, Regression Trees and Visualization — Cost-complexity pruning with CV
# Run: python example_1.py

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
