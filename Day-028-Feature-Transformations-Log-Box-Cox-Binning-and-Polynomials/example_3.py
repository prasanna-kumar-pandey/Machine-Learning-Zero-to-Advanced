# Day 028 · Feature Transformations: Log, Box-Cox, Binning and Polynomials — Polynomial features let a linear model fit curves
# Run: python example_3.py

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(1)
X = rng.uniform(-3, 3, (200, 1))
y = 0.5 * X.ravel() ** 3 - X.ravel() ** 2 + 2 + rng.normal(0, 1, 200)
for d in [1, 2, 3, 6]:
    m = make_pipeline(PolynomialFeatures(degree=d), LinearRegression()).fit(X, y)
    print(f"degree {d}: R² = {m.score(X, y):.4f}")
pf = PolynomialFeatures(degree=2, include_bias=False).fit(np.zeros((1, 2)))
print("features made from [a, b]:", pf.get_feature_names_out(["a", "b"]))
