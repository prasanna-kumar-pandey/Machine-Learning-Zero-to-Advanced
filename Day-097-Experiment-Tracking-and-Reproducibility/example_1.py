# Day 097 · Experiment Tracking and Reproducibility — A tiny experiment tracker you can use today
# Run: python example_1.py

import hashlib
import json
import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

class Tracker:
    def __init__(self): self.runs = []
    def log(self, **kw): self.runs.append({"time": time.strftime("%H:%M:%S"), **kw})
    def table(self): return pd.DataFrame(self.runs)

X, y = load_wine(return_X_y=True)
data_hash = hashlib.md5(X.tobytes()).hexdigest()[:8]
tracker = Tracker()
for n_estimators in [10, 100]:
    for max_depth in [2, None]:
        params = {"n_estimators": n_estimators, "max_depth": max_depth}
        t = time.perf_counter()
        scores = cross_val_score(RandomForestClassifier(**params, random_state=42), X, y, cv=5)
        tracker.log(**params, cv_mean=round(scores.mean(), 4), cv_std=round(scores.std(), 4), seconds=round(time.perf_counter() - t, 2), data=data_hash)
df = tracker.table().astype({"max_depth": object})
print(df.sort_values("cv_mean", ascending=False).to_string(index=False))
print("\nbest run:", json.dumps(df.loc[df.cv_mean.idxmax()].to_dict(), default=str))
