# Day 059 · Cross-Validation Strategies — Nested cross-validation for honest tuning
# Run: python example_3.py

from sklearn.datasets import load_wine
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_wine(return_X_y=True)
inner = StratifiedKFold(3, shuffle=True, random_state=1)
outer = StratifiedKFold(5, shuffle=True, random_state=2)
search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1, 1]}, cv=inner)
search.fit(X, y)
print("non-nested (optimistic) best score:", round(search.best_score_, 4))
nested = cross_val_score(search, X, y, cv=outer)
print(f"nested CV (honest) estimate: {nested.mean():.4f} ± {nested.std():.4f}")
