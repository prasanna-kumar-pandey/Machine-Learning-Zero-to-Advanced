# Day 042 · Classification Metrics: Confusion Matrix, Precision, Recall and F1 — The accuracy trap on imbalanced data
# Run: python example_2.py

import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, f1_score, balanced_accuracy_score, matthews_corrcoef
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=5000, weights=[0.98, 0.02], class_sep=1.5, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
for name, m in [("always 'no fault'", DummyClassifier(strategy="most_frequent")),
                ("logistic regression", LogisticRegression(class_weight="balanced"))]:
    p = m.fit(X_tr, y_tr).predict(X_te)
    print(f"{name:<21} acc={accuracy_score(y_te, p):.3f} recall={recall_score(y_te, p):.3f} "
          f"F1={f1_score(y_te, p):.3f} bal_acc={balanced_accuracy_score(y_te, p):.3f} MCC={matthews_corrcoef(y_te, p):.3f}")
print("Very high accuracy while catching ZERO faults!")
