# Day 054 · Boosting: AdaBoost — sklearn AdaBoost: learning rate and base depth
# Run: python example_2.py

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
for depth in [1, 2]:
    for lr in [0.1, 0.5, 1.0]:
        m = AdaBoostClassifier(DecisionTreeClassifier(max_depth=depth), n_estimators=200, learning_rate=lr, random_state=0)
        print(f"base depth={depth} learning_rate={lr:<4} CV accuracy={cross_val_score(m, X, y, cv=5).mean():.4f}")
