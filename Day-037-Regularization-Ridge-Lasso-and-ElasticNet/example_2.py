# Day 037 · Regularization: Ridge, Lasso and ElasticNet — Choosing alpha with cross-validation
# Run: python example_2.py

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

X, y = load_diabetes(return_X_y=True)
alphas = np.logspace(-3, 3, 30)
models = {"OLS": LinearRegression(), "RidgeCV": RidgeCV(alphas=alphas),
          "LassoCV": LassoCV(alphas=alphas, max_iter=20000), "ElasticNetCV": ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], max_iter=20000)}
for name, m in models.items():
    pipe = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), m)   # 65 features -> overfit risk
    score = cross_val_score(pipe, X, y, cv=5, scoring="r2").mean()
    alpha = pipe.fit(X, y)[-1].alpha_ if name != "OLS" else "-"
    print(f"{name:<13} CV R² = {score:.3f}  chosen alpha = {alpha if isinstance(alpha, str) else round(alpha, 3)}")
