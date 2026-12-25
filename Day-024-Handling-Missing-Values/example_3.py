# Day 024 · Handling Missing Values — Leakage-free imputation inside a pipeline
# Run: python example_3.py

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

X, y = load_breast_cancer(return_X_y=True)
X = X.copy(); X[np.random.default_rng(1).random(X.shape) < 0.2] = np.nan
pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
print("impute + logistic regression CV accuracy:", cross_val_score(pipe, X, y, cv=5).mean().round(4))
print("HistGradientBoosting (handles NaN natively):", cross_val_score(HistGradientBoostingClassifier(), X, y, cv=5).mean().round(4))
