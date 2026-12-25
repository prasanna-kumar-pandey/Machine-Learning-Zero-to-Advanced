# Day 101 · How to Approach Any ML Problem: The Complete Checklist — A quick model-comparison harness for any tabular dataset
# Run: python example_3.py

import time
import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_wine(return_X_y=True)
candidates = {"LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
              "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
              "SVM": make_pipeline(StandardScaler(), SVC()),
              "RandomForest": RandomForestClassifier(random_state=0),
              "HistGB": HistGradientBoostingClassifier(random_state=0)}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
print(f"{'model':<13}{'accuracy':>10}{'± std':>8}{'f1_macro':>10}{'fit s':>7}")
for name, m in candidates.items():
    r = cross_validate(m, X, y, cv=cv, scoring=["accuracy", "f1_macro"])
    print(f"{name:<13}{r['test_accuracy'].mean():>10.4f}{r['test_accuracy'].std():>8.4f}{r['test_f1_macro'].mean():>10.4f}{r['fit_time'].mean():>7.3f}")
