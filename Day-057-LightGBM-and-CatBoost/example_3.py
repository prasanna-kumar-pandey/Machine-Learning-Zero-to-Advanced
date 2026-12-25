# Day 057 · LightGBM and CatBoost — LightGBM early stopping and num_leaves
# Run: python example_3.py

import lightgbm as lgb
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

X, y = make_regression(n_samples=10000, n_features=30, n_informative=15, noise=15, random_state=1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, random_state=0)
for leaves in [7, 31, 127]:
    m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.05, num_leaves=leaves, verbose=-1, random_state=0)
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
    print(f"num_leaves={leaves:<4} best_iteration={m.best_iteration_:<5} test R²={m.score(X_te, y_te):.4f}")
