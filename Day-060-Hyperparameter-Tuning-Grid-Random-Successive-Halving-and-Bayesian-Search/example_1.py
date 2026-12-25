# Day 060 · Hyperparameter Tuning: Grid, Random, Successive Halving and Bayesian Search — Grid vs random search
# Run: python example_1.py

import time
from scipy.stats import loguniform, randint
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

X, y = load_digits(return_X_y=True)
rf = RandomForestClassifier(random_state=0, n_jobs=-1)
t = time.perf_counter()
grid = GridSearchCV(rf, {"n_estimators": [50, 150], "max_depth": [5, 15, None], "max_features": ["sqrt", 0.3]}, cv=3).fit(X, y)
print(f"Grid:   {len(grid.cv_results_['params'])} fits x3  best={grid.best_score_:.4f} {grid.best_params_}  ({time.perf_counter() - t:.1f}s)")
t = time.perf_counter()
rnd = RandomizedSearchCV(rf, {"n_estimators": randint(50, 300), "max_depth": [5, 10, 15, 20, None], "max_features": loguniform(0.05, 0.8),
                              "min_samples_leaf": randint(1, 5)}, n_iter=12, cv=3, random_state=0).fit(X, y)
best = {k: round(float(v), 3) if isinstance(v, float) else v for k, v in rnd.best_params_.items()}
print(f"Random: 12 fits x3  best={rnd.best_score_:.4f} {best}  ({time.perf_counter() - t:.1f}s)")
