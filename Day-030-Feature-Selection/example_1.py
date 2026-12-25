# Day 030 · Feature Selection — Filter methods: variance, ANOVA F, chi² and mutual information
# Run: python example_1.py

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, chi2, mutual_info_classif

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X2 = X.assign(constant=1.0)
print("VarianceThreshold removed:", list(X2.columns[~VarianceThreshold(0.0).fit(X2).get_support()]))
scores = pd.DataFrame({"F": f_classif(X, y)[0], "chi2": chi2(X, y)[0],
                       "MI": mutual_info_classif(X, y, random_state=0)}, index=X.columns)
print(scores.rank(ascending=False).mean(axis=1).sort_values().head(6).index.tolist(), "<- top features by average rank")
best = SelectKBest(f_classif, k=5).fit(X, y)
print("SelectKBest(k=5):", list(X.columns[best.get_support()]))
