# Day 034 · Multiple Linear Regression and Its Assumptions — Multiple regression with sklearn and standardised coefficients
# Run: python example_1.py

import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
scaler = StandardScaler().fit(X_tr)
m = LinearRegression().fit(scaler.transform(X_tr), y_tr)
print("test R²:", round(m.score(scaler.transform(X_te), y_te), 3))
coefs = pd.Series(m.coef_, index=X.columns).sort_values(key=abs, ascending=False)
print("standardised coefficients (effect per 1 SD change):\n", coefs.round(1).to_string())
