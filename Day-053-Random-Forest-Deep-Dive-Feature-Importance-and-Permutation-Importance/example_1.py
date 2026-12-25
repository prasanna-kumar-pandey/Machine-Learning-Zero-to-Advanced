# Day 053 · Random Forest Deep Dive: Feature Importance and Permutation Importance — Impurity vs permutation importance with a random noise feature
# Run: python example_1.py

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

data = load_breast_cancer(as_frame=True)
X = data.data.iloc[:, :8].copy()
rng = np.random.default_rng(0)
X["random_id"] = rng.integers(0, 10000, len(X))          # pure noise with many unique values
X_tr, X_te, y_tr, y_te = train_test_split(X, data.target, random_state=0)
rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
perm = permutation_importance(rf, X_te, y_te, n_repeats=20, random_state=0)
df = pd.DataFrame({"impurity": rf.feature_importances_, "permutation": perm.importances_mean}, index=X.columns)
print(df.sort_values("permutation", ascending=False).round(4))
print("\nNote: the noise feature 'random_id' gets some impurity importance but ~0 permutation importance.")
