# Day 036 · Polynomial Regression and Overfitting — Degree vs train and test error
# Run: python example_1.py

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(0)
X = np.sort(rng.uniform(0, 1, 40)).reshape(-1, 1)
y = np.sin(2 * np.pi * X.ravel()) + rng.normal(0, 0.25, 40)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=1)
print(f"{'degree':>6} {'train MSE':>10} {'test MSE':>10}")
for d in [1, 3, 5, 9, 15]:
    m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(X_tr, y_tr)
    tr, te = mean_squared_error(y_tr, m.predict(X_tr)), mean_squared_error(y_te, m.predict(X_te))
    flag = "underfit" if d == 1 else "overfit!" if te > 3 * tr and d > 5 else ""
    print(f"{d:>6} {tr:>10.4f} {te:>10.4f}  {flag}")
