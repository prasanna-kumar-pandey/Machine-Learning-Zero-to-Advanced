# Day 027 · Feature Scaling: Standardization and Normalization — Why KNN needs scaling
# Run: python example_2.py

from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)
print("feature ranges:", X.min(axis=0).round(1)[:5], "...", X.max(axis=0).round(0)[[4, 12]])
for name, model in [("KNN raw", KNeighborsClassifier()), ("KNN scaled", make_pipeline(StandardScaler(), KNeighborsClassifier())),
                    ("Tree raw", DecisionTreeClassifier(random_state=0)), ("Tree scaled", make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=0)))]:
    print(f"{name:<12} accuracy = {cross_val_score(model, X, y, cv=5).mean():.3f}")
