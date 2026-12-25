# Day 052 · Bagging and Random Forest — Random Forest vs bagging vs one tree
# Run: python example_2.py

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
