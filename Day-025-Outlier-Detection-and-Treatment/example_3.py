# Day 025 · Outlier Detection and Treatment — The effect of outliers on linear regression vs robust regression
# Run: python example_3.py

import numpy as np
from sklearn.linear_model import LinearRegression, HuberRegressor, RANSACRegressor

rng = np.random.default_rng(2)
X = rng.uniform(0, 10, (50, 1))
y = 3 * X.ravel() + 5 + rng.normal(0, 1, 50)
y[:4] = [80, 90, 85, 95]                         # sensor glitches
for name, m in [("OLS", LinearRegression()), ("Huber", HuberRegressor()), ("RANSAC", RANSACRegressor(random_state=0))]:
    m.fit(X, y)
    est = m.estimator_ if name == "RANSAC" else m
    print(f"{name:<7} slope={est.coef_[0]:.2f} intercept={est.intercept_:.2f}  (truth: 3, 5)")
