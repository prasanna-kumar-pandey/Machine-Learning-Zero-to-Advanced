# Day 036 · Polynomial Regression and Overfitting — More data tames a complex model
# Run: python example_3.py

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(3)
X_test = rng.uniform(0, 1, (2000, 1)); y_test = np.sin(2 * np.pi * X_test.ravel())
for n in [15, 50, 200, 2000]:
    X = rng.uniform(0, 1, (n, 1)); y = np.sin(2 * np.pi * X.ravel()) + rng.normal(0, 0.25, n)
    m = make_pipeline(PolynomialFeatures(12), LinearRegression()).fit(X, y)
    print(f"n={n:<5} degree-12 test MSE = {mean_squared_error(y_test, m.predict(X_test)):.4f}")
