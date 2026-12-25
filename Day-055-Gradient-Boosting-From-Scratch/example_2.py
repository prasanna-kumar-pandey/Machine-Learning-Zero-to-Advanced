# Day 055 · Gradient Boosting (From Scratch) — Early stopping and the learning-rate trade-off
# Run: python example_2.py

from sklearn.datasets import make_regression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

X, y = make_regression(n_samples=3000, n_features=20, n_informative=10, noise=20, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
for lr in [1.0, 0.3, 0.1, 0.03]:
    m = GradientBoostingRegressor(learning_rate=lr, n_estimators=2000, max_depth=3, subsample=0.8,
                                  validation_fraction=0.15, n_iter_no_change=20, random_state=0).fit(X_tr, y_tr)
    print(f"learning_rate={lr:<5} trees used={m.n_estimators_:<5} test R²={m.score(X_te, y_te):.4f}")
