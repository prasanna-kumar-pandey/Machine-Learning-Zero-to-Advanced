# Day 035 · Gradient Descent for Linear Regression (From Scratch) — Comparing with the closed form and SGDRegressor
# Run: python example_2.py

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
X = StandardScaler().fit_transform(X)
ols = LinearRegression().fit(X, y)
w, b = np.zeros(X.shape[1]), 0.0
for _ in range(20000):
    err = X @ w + b - y
    w -= 0.05 * 2 / len(y) * X.T @ err; b -= 0.05 * 2 / len(y) * err.sum()
sgd = SGDRegressor(max_iter=2000, tol=1e-6, eta0=0.01, random_state=0).fit(X, y)
print("OLS coef[:4]:", ols.coef_[:4].round(2))
print("GD  coef[:4]:", w[:4].round(2))
print("SGD coef[:4]:", sgd.coef_[:4].round(2))
print("R²: OLS", round(ols.score(X, y), 4), "| GD", round(1 - ((X @ w + b - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(), 4), "| SGD", round(sgd.score(X, y), 4))
