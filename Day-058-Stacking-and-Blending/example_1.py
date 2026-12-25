# Day 058 · Stacking and Blending — StackingClassifier in sklearn
# Run: python example_1.py

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
base = [("rf", RandomForestClassifier(n_estimators=200, random_state=0)),
        ("hgb", HistGradientBoostingClassifier(random_state=0)),
        ("svc", make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))),
        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(7)))]
for name, m in base:
    print(f"{name:<6} {cross_val_score(m, X, y, cv=cv).mean():.4f}")
stack = StackingClassifier(base, final_estimator=LogisticRegression(), cv=5)
print(f"STACK  {cross_val_score(stack, X, y, cv=cv).mean():.4f}")
