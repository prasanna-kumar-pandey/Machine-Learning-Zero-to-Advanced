# Day 071 · Semi-Supervised and Self-Training — Self-training classifier
# Run: python example_2.py

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
rng = np.random.default_rng(1)
for frac in [0.02, 0.05, 0.2]:
    y_part = y_tr.copy(); y_part[rng.random(len(y_tr)) > frac] = -1
    known = y_part != -1
    base = make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))
    sup = base.fit(X_tr[known], y_tr[known]).score(X_te, y_te)
    st = SelfTrainingClassifier(make_pipeline(StandardScaler(), SVC(probability=True, random_state=0)), threshold=0.9).fit(X_tr, y_part)
    print(f"labels={known.sum():>3} supervised only={sup:.3f} self-training={st.score(X_te, y_te):.3f}")
