# Day 037 · Regularization: Ridge, Lasso and ElasticNet — Lasso finds the truly useful features
# Run: python example_3.py

import numpy as np
from sklearn.linear_model import LassoCV, LinearRegression

rng = np.random.default_rng(0)
n, d = 100, 50
X = rng.normal(size=(n, d))
true_w = np.zeros(d); true_w[[3, 17, 42]] = [5, -3, 2]
y = X @ true_w + rng.normal(0, 1, n)
lasso = LassoCV(cv=5).fit(X, y)
ols = LinearRegression().fit(X, y)
print("Lasso nonzero features:", np.flatnonzero(np.abs(lasso.coef_) > 0.1), "values:", lasso.coef_[np.abs(lasso.coef_) > 0.1].round(2))
print("OLS gives", (np.abs(ols.coef_) > 0.1).sum(), "'important' features (mostly noise)")
