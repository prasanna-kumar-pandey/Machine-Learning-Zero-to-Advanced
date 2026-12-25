# Day 058 · Stacking and Blending — Stacking from scratch with out-of-fold predictions
# Run: python example_2.py

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsRegressor

X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
bases = [Ridge(alpha=0.5), RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0), KNeighborsRegressor(15)]
kf = KFold(5, shuffle=True, random_state=0)
oof = np.column_stack([cross_val_predict(b, X_tr, y_tr, cv=kf) for b in bases])     # no leakage
test_meta = np.column_stack([b.fit(X_tr, y_tr).predict(X_te) for b in bases])
meta = LinearRegression(positive=True).fit(oof, y_tr)
for b, col in zip(["ridge", "rf", "knn"], test_meta.T):
    print(f"{b:<6} test R² = {r2_score(y_te, col):.4f}")
print(f"stack  test R² = {r2_score(y_te, meta.predict(test_meta)):.4f}  | meta weights = {meta.coef_.round(3)}")
print("Stacking does NOT always win, especially on small, noisy data. Always validate it against the best single model.")
