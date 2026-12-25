# Day 027 · Feature Scaling: Standardization and Normalization

_Data Preprocessing_

## Why scale?
Features measured in different units (salary in lakhs, age in years) distort:
- **distance-based models**: KNN, K-Means, SVM
- **gradient descent**: it converges slowly, with a zig-zag path
- **regularisation**: the penalty becomes unfair across features
- **PCA**: the feature with the biggest variance dominates

**Tree models don't need scaling** (Decision Tree, Random Forest, XGBoost).

## Scalers
| Scaler | Formula | Use it when |
|--------|---------|-------------|
| **StandardScaler** | (x − μ)/σ | the default; roughly normal data |
| **MinMaxScaler** | (x − min)/(max − min) → [0, 1] | neural nets, images, bounded features |
| **RobustScaler** | (x − median)/IQR | there are outliers |
| MaxAbsScaler | x / max\|x\| | sparse data |
| **Normalizer** | each **row** scaled to length 1 | text vectors, cosine similarity |

⚠️ Call `fit` on the **training data only**, then `transform` both the training and test data.

## Examples

### Example 1: The scalers compared on data with an outlier  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler

x = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [100.0]])
out = {"raw": x.ravel()}
for s in [StandardScaler(), MinMaxScaler(), RobustScaler(), MaxAbsScaler()]:
    out[type(s).__name__] = s.fit_transform(x).ravel().round(3)
print(pd.DataFrame(out))
print("MinMax squashes the normal points close to 0 because of the outlier; RobustScaler keeps them spread out.")
```

### Example 2: Why KNN needs scaling  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Gradient descent converges faster on scaled data  ([`example_3.py`](example_3.py))

```python
import numpy as np

rng = np.random.default_rng(0)
X = np.column_stack([rng.uniform(0, 1, 500), rng.uniform(0, 1000, 500)])
y = 3 * X[:, 0] + 0.002 * X[:, 1] + rng.normal(0, 0.1, 500)

def gd(X, y, lr, steps=5000):
    Xb = np.column_stack([np.ones(len(X)), X]); w = np.zeros(3)
    for i in range(steps):
        w -= lr * 2 / len(X) * Xb.T @ (Xb @ w - y)
        if np.mean((Xb @ w - y) ** 2) < 0.011:
            return i + 1
    return f">{steps} (MSE {np.mean((Xb @ w - y) ** 2):.3f})"

Xs = (X - X.mean(0)) / X.std(0)
print("unscaled: steps to converge =", gd(X, y, lr=1e-6))
print("scaled  : steps to converge =", gd(Xs, y, lr=0.1))
```

## Practice

1. Show the leakage that happens when you scale *before* splitting, by comparing test scores.
2. Scale the pixel values of the digits dataset to [0, 1].
3. Which models in scikit-learn don't need scaling? Make a list.

---

[⬅ Day 026](../Day-026-Encoding-Categorical-Variables/README.md) · [🏠 Home](../README.md) · [Day 028 ➡](../Day-028-Feature-Transformations-Log-Box-Cox-Binning-and-Polynomials/README.md)
