# Day 103 · Common Machine Learning Mistakes (and How to Avoid Them) — Mistakes 1 and 2: scaling before splitting, and tuning on the test set
# Run: python example_1.py

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=300, n_features=50, n_informative=3, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
best_k, best_score = None, 0
for k in range(1, 40):                                        # ❌ choosing k by looking at the TEST score
    s = make_pipeline(StandardScaler(), KNeighborsClassifier(k)).fit(X_tr, y_tr).score(X_te, y_te)
    if s > best_score: best_k, best_score = k, s
print(f"❌ tuned on the test set: k={best_k}, 'test' accuracy {best_score:.3f} (optimistic!)")
grid = GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": range(1, 40)}, cv=5).fit(X_tr, y_tr)
print(f"✅ tuned with CV on train: k={grid.best_params_['kneighborsclassifier__n_neighbors']}, honest test accuracy {grid.score(X_te, y_te):.3f}")
