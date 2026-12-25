# Day 030 · Feature Selection — Wrapper methods: RFE and sequential selection
# Run: python example_2.py

from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import RFECV, SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np

data = load_breast_cancer()
X = StandardScaler().fit_transform(data.data); y = data.target
rfe = RFECV(LogisticRegression(max_iter=2000), step=2, cv=5).fit(X, y)
print("RFECV chose", rfe.n_features_, "features:", data.feature_names[rfe.support_].tolist()[:6], "...")
sfs = SequentialFeatureSelector(LogisticRegression(max_iter=2000), n_features_to_select=4, direction="forward", cv=3).fit(X, y)
print("Forward selection (4):", data.feature_names[sfs.get_support()].tolist())
