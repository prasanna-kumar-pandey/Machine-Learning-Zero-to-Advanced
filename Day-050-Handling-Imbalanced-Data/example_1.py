# Day 050 · Handling Imbalanced Data — Class weights and threshold moving
# Run: python example_1.py

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score, f1_score, average_precision_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=20000, weights=[0.99, 0.01], n_informative=4, class_sep=1.2, random_state=2)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
plain = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
weighted = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_tr, y_tr)
for name, m, t in [("plain @0.5", plain, 0.5), ("plain @0.1", plain, 0.1), ("balanced @0.5", weighted, 0.5)]:
    p = (m.predict_proba(X_te)[:, 1] >= t).astype(int)
    print(f"{name:<14} precision={precision_score(y_te, p, zero_division=0):.3f} recall={recall_score(y_te, p):.3f} F1={f1_score(y_te, p):.3f}")
print("Class weights and lower thresholds catch MORE positives (recall up) but raise false alarms (precision down).")
print("PR-AUC (independent of the threshold):", round(average_precision_score(y_te, plain.predict_proba(X_te)[:, 1]), 3))
