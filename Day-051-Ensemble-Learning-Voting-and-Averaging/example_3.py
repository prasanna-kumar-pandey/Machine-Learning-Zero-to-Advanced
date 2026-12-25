# Day 051 · Ensemble Learning: Voting and Averaging — Averaging regressors
# Run: python example_3.py

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import VotingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
regs = [("ridge", Ridge()), ("knn", make_pipeline(StandardScaler(), KNeighborsRegressor(20))),
        ("rf", RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0))]
for name, m in regs + [("average of all 3", VotingRegressor(regs))]:
    print(f"{name:<17} R² = {cross_val_score(m, X, y, cv=5, scoring='r2').mean():.4f}")
