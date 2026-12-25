# Day 056 · XGBoost — XGBoost classifier with early stopping
# Run: python example_1.py

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, stratify=y_tr, random_state=0)
model = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          early_stopping_rounds=50, eval_metric="logloss", random_state=0)
model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
print("best iteration:", model.best_iteration, "| test accuracy:", round(model.score(X_te, y_te), 4),
      "| test AUC:", round(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]), 4))
