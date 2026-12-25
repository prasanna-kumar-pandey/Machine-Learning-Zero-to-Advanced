# Day 061 · Model Interpretability and Explainable AI — The shap library (if installed) and a global surrogate tree
# Run: python example_3.py

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

data = load_breast_cancer()
X, y = data.data, data.target
black_box = RandomForestClassifier(n_estimators=200, random_state=0).fit(X, y)
surrogate = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, black_box.predict(X))
print("surrogate fidelity (agrees with the forest):", (surrogate.predict(X) == black_box.predict(X)).mean().round(3))
print(export_text(surrogate, feature_names=list(data.feature_names), max_depth=2))
try:
    import shap
    sv = shap.TreeExplainer(black_box).shap_values(X[:100])
    sv = sv[1] if isinstance(sv, list) else sv[..., 1]
    top = np.argsort(np.abs(sv).mean(0))[::-1][:5]
    print("SHAP global importance:", [data.feature_names[i] for i in top])
except ImportError:
    print("pip install shap  -> for TreeExplainer, summary plots and force plots")
