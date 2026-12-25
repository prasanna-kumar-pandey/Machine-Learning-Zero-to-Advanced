# Day 032 · Scikit-learn API, Pipelines and ColumnTransformer — A full preprocessing pipeline for mixed data
# Run: python example_1.py

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(0)
n = 800
df = pd.DataFrame({"age": rng.integers(18, 70, n).astype(float), "income": rng.gamma(3, 15, n),
                   "city": rng.choice(["Delhi", "Pune", "KKR", None], n), "plan": rng.choice(["basic", "pro"], n)})
df.loc[rng.random(n) < 0.1, "income"] = np.nan
y = ((df.age < 30) & (df.plan == "basic") | (rng.random(n) < 0.1)).astype(int)

num_cols, cat_cols = ["age", "income"], ["city", "plan"]
pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
model = Pipeline([("pre", pre), ("clf", LogisticRegression())])
X_tr, X_te, y_tr, y_te = train_test_split(df, y, stratify=y, random_state=0)
model.fit(X_tr, y_tr)
print("test accuracy:", round(model.score(X_te, y_te), 3))
print("features going into the model:", list(model[:-1].get_feature_names_out()))
