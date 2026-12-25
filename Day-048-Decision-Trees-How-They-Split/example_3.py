# Day 048 · Decision Trees: How They Split — Trees overfit: depth vs train and test accuracy
# Run: python example_3.py

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
for d in [1, 2, 3, 5, 8, None]:
    t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_tr, y_tr)
    print(f"max_depth={str(d):<5} leaves={t.get_n_leaves():<3} train={t.score(X_tr, y_tr):.3f} test={t.score(X_te, y_te):.3f}")
