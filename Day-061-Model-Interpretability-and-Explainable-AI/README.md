# Day 061 · Model Interpretability and Explainable AI

_Ensembles and Model Selection_

## Why explain models?
To build trust, debug, satisfy regulations (loans, healthcare), detect bias, and get scientific insight.

## Global explanations (the model as a whole)
| Method | Shows |
|--------|-------|
| Coefficients (linear models) | the direction and size of each feature's effect |
| Feature / permutation importance | which features matter |
| **Partial dependence plots (PDP)** | the average effect of one feature on predictions |
| Global surrogate | approximate a black box with a small tree |

## Local explanations (one prediction)
| Method | Shows |
|--------|-------|
| **ICE curves** | how one sample's prediction changes as a feature changes |
| **SHAP** (SHapley values) | each feature's contribution to *this* prediction (from game theory); they add up exactly to the prediction |
| **LIME** | a local linear approximation |
| Counterfactuals | "if the income were ₹10k higher, the loan would be approved" |

SHAP: `prediction = base value + Σ SHAP values`. Use `TreeExplainer` for tree models (it's fast and exact).

## Examples

### Example 1: Partial dependence and ICE plots  ([`example_1.py`](example_1.py))

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import PartialDependenceDisplay, partial_dependence

data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data, data.target
model = HistGradientBoostingRegressor(random_state=0).fit(X, y)
pd_res = partial_dependence(model, X, ["bmi"], grid_resolution=8, method="brute")
for v, p in zip(pd_res["grid_values"][0], pd_res["average"][0]):
    print(f"bmi={v:5.1f} -> average predicted progression {p:6.1f}")
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
PartialDependenceDisplay.from_estimator(model, X, ["bmi", "bp", "s5"], kind="both", subsample=60, ax=ax, random_state=0)
fig.suptitle("PDP (thick line) + ICE (thin lines)"); fig.tight_layout(); plt.show()
```

### Example 2: SHAP values from scratch (exact Shapley for a small model)  ([`example_2.py`](example_2.py))

```python
import itertools
import math
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor

data = load_diabetes()
feats = [2, 3, 8, 0]                                    # bmi, bp, s5, age
X = data.data[:, feats]; names = [data.feature_names[i] for i in feats]
model = RandomForestRegressor(n_estimators=100, random_state=0).fit(X, data.target)
background = X.mean(axis=0)
x = X[0]

def value(subset):
    z = background.copy(); z[list(subset)] = x[list(subset)]
    return model.predict(z.reshape(1, -1))[0]

M = len(feats); phi = np.zeros(M)
for i in range(M):
    others = [j for j in range(M) if j != i]
    for r in range(M):
        for S in itertools.combinations(others, r):
            weight = math.factorial(len(S)) * math.factorial(M - len(S) - 1) / math.factorial(M)
            phi[i] += weight * (value(S + (i,)) - value(S))
print("base value (everything at its average):", round(value(()), 2))
for n, p in sorted(zip(names, phi), key=lambda t: -abs(t[1])):
    print(f"  {n:<4} contributes {p:+7.2f}")
print("base + sum(SHAP) =", round(value(()) + phi.sum(), 2), "| actual prediction =", round(value(tuple(range(M))), 2))
```

### Example 3: The shap library (if installed) and a global surrogate tree  ([`example_3.py`](example_3.py))

```python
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
```

## Practice

1. Explain 3 individual predictions with your from-scratch SHAP function.
2. Draw a 2D partial dependence plot for (bmi, bp).
3. Explain why a PDP can mislead when features are strongly correlated.

---

[⬅ Day 060](../Day-060-Hyperparameter-Tuning-Grid-Random-Successive-Halving-and-Bayesian-Search/README.md) · [🏠 Home](../README.md) · [Day 062 ➡](../Day-062-K-Means-Clustering/README.md)
