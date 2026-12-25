# Day 102 · Machine Learning Interview Questions (with Answers) — Proving key answers: bias-variance, L1 vs L2, bagging vs boosting
# Run: python example_1.py

import numpy as np
from sklearn.datasets import make_regression, make_classification
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, y, coef = make_regression(n_samples=200, n_features=30, n_informative=5, noise=10, coef=True, random_state=0)
print("Q13 L1 vs L2: zero coefficients -> Lasso:", int((Lasso(alpha=1).fit(X, y).coef_ == 0).sum()), "| Ridge:", int((Ridge(alpha=1).fit(X, y).coef_ == 0).sum()), "(true zeros: 25)")
Xc, yc = make_classification(n_samples=1500, n_features=20, n_informative=6, flip_y=0.05, random_state=0)
for name, m in [("single deep tree (high variance)", DecisionTreeClassifier(random_state=0)), ("stump (high bias)", DecisionTreeClassifier(max_depth=1)),
                ("bagging -> Random Forest", RandomForestClassifier(random_state=0)), ("boosting -> GBM", GradientBoostingClassifier(random_state=0))]:
    print(f"Q2/Q18 {name:<33} CV accuracy = {cross_val_score(m, Xc, yc, cv=5).mean():.3f}")
