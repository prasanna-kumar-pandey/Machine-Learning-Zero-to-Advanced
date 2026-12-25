# Day 041 · Multiclass Classification: One-vs-Rest and Softmax — OvR vs OvO vs multinomial in sklearn
# Run: python example_2.py

from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
base = LogisticRegression(max_iter=2000)
for name, model in [("multinomial (softmax)", base), ("one-vs-rest", OneVsRestClassifier(base)), ("one-vs-one", OneVsOneClassifier(base))]:
    pipe = make_pipeline(StandardScaler(), model)
    n_models = 1 if "softmax" in name else (10 if "rest" in name else 45)
    print(f"{name:<22} models={n_models:<3} accuracy={cross_val_score(pipe, X, y, cv=5).mean():.4f}")
