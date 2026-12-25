# Day 024 · Handling Missing Values — KNN and iterative imputation compared
# Run: python example_2.py

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer

X = load_diabetes().data
rng = np.random.default_rng(0)
mask = rng.random(X.shape) < 0.15               # hide 15% of the values
X_missing = X.copy(); X_missing[mask] = np.nan
for name, imp in [("mean", SimpleImputer()), ("median", SimpleImputer(strategy="median")),
                  ("KNN (k=5)", KNNImputer(n_neighbors=5)), ("Iterative", IterativeImputer(random_state=0))]:
    filled = imp.fit_transform(X_missing)
    rmse = np.sqrt(np.mean((filled[mask] - X[mask]) ** 2))
    print(f"{name:<10} RMSE on the hidden values: {rmse:.5f}")
