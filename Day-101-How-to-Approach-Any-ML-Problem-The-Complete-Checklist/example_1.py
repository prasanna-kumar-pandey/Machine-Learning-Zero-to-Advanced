# Day 101 · How to Approach Any ML Problem: The Complete Checklist — The full workflow in one script, start to finish
# Run: python example_1.py

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd

rng = np.random.default_rng(0)
n = 3000
df = pd.DataFrame({"tenure": rng.integers(1, 72, n), "monthly": rng.normal(700, 200, n).round(0),
                   "contract": rng.choice(["monthly", "yearly", "2-year"], n, p=[0.55, 0.3, 0.15]),
                   "complaints": rng.poisson(0.6, n), "autopay": rng.choice(["yes", "no"], n)})
df.loc[rng.random(n) < 0.05, "monthly"] = np.nan
logit = -1.2 - 0.04 * df.tenure + 0.002 * df.monthly.fillna(700) + 0.7 * df.complaints + (df.contract == "monthly") * 1.2 - (df.autopay == "yes") * 0.5
df["churn"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

X, y = df.drop(columns="churn"), df.churn                                    # 1. frame: churn (binary), metric: ROC-AUC + recall
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, test_size=0.2, random_state=0)   # 2. split FIRST
print(f"churn rate {y.mean():.1%} | train {len(X_tr)} | test {len(X_te)}")
pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["tenure", "monthly", "complaints"]),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), ["contract", "autopay"])])          # 3-5. preprocessing pipeline
cv = StratifiedKFold(5, shuffle=True, random_state=0)
models = {"baseline": DummyClassifier(strategy="prior"), "logistic": LogisticRegression(class_weight="balanced"),
          "boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=0)}
for name, m in models.items():                                                                   # 6-7. compare with CV
    print(f"{name:<9} CV ROC-AUC = {cross_val_score(make_pipeline(pre, m), X_tr, y_tr, cv=cv, scoring='roc_auc').mean():.3f}")
best = make_pipeline(pre, models["logistic"]).fit(X_tr, y_tr)
p = best.predict_proba(X_te)[:, 1]                                                                # 8. final, one-time test
print(f"\nTEST ROC-AUC = {roc_auc_score(y_te, p):.3f}")
print(classification_report(y_te, p >= 0.5, digits=3))
