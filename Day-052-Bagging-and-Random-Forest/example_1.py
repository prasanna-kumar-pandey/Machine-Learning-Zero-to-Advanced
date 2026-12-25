# Day 052 · Bagging and Random Forest — Bagging from scratch vs a single tree
# Run: python example_1.py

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
