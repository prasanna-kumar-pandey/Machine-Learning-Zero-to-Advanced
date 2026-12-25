# Day 056 · XGBoost — XGBoost regression with missing values and feature importance
# Run: python example_2.py

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.datasets import load_diabetes
from sklearn.model_selection import cross_val_score

data = load_diabetes(as_frame=True)
X = data.data.copy(); X[np.random.default_rng(0).random(X.shape) < 0.1] = np.nan
reg = xgb.XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8, reg_lambda=5, random_state=0)
print("CV R² with 10% missing values (no imputation needed):", cross_val_score(reg, X, data.target, cv=5, scoring="r2").mean().round(4))
reg.fit(X, data.target)
gain = pd.Series(reg.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
print("importance by gain:\n", gain.head(5).round(1).to_string())
