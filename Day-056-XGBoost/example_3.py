# Day 056 · XGBoost — Imbalanced data with scale_pos_weight
# Run: python example_3.py

import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.metrics import average_precision_score, recall_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=20000, weights=[0.98, 0.02], n_informative=6, random_state=4)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
ratio = (y_tr == 0).sum() / (y_tr == 1).sum()
for spw in [1, ratio ** 0.5, ratio]:
    m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, scale_pos_weight=spw, random_state=0).fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]
    print(f"scale_pos_weight={spw:6.1f}  PR-AUC={average_precision_score(y_te, p):.3f}  recall@0.5={recall_score(y_te, p >= 0.5):.3f}")
