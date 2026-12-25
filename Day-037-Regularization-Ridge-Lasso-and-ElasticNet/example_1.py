# Day 037 · Regularization: Ridge, Lasso and ElasticNet — Ridge and Lasso coefficient paths
# Run: python example_1.py

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True, as_frame=True)
Xs = StandardScaler().fit_transform(X)
rows = {}
for a in [0.01, 1, 10, 100]:
    rows[f"Ridge α={a}"] = Ridge(alpha=a).fit(Xs, y).coef_
    rows[f"Lasso α={a}"] = Lasso(alpha=a, max_iter=10000).fit(Xs, y).coef_
df = pd.DataFrame(rows, index=X.columns).T.round(1)
print(df[["bmi", "bp", "s1", "s2", "s5", "age"]])
print("\nNumber of zero coefficients:", {k: int((v == 0).sum()) for k, v in rows.items() if "Lasso" in k})
