# Day 038 · Regression Metrics — Always compare against a baseline
# Run: python example_3.py

from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_validate

X, y = load_diabetes(return_X_y=True)
for name, m in [("baseline (mean)", DummyRegressor()), ("baseline (median)", DummyRegressor(strategy="median")),
                ("Ridge", Ridge()), ("RandomForest", RandomForestRegressor(random_state=0))]:
    s = cross_validate(m, X, y, cv=5, scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"])
    print(f"{name:<18} MAE={-s['test_neg_mean_absolute_error'].mean():6.1f}  RMSE={-s['test_neg_root_mean_squared_error'].mean():6.1f}  R²={s['test_r2'].mean():6.3f}")
