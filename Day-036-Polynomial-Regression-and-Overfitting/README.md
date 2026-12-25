# Day 036 · Polynomial Regression and Overfitting

_Regression_

## Polynomial regression
Add the powers of the features (x, x², x³…) and fit a **linear** model on them. It's linear in the **parameters**, but it can fit curves.

## The overfitting story
| Degree | Train error | Test error | Diagnosis |
|--------|-------------|------------|-----------|
| Too low (1) | high | high | **underfitting** (high bias) |
| Just right | low | low | good generalisation |
| Too high (15) | very low | **high** | **overfitting** (high variance): it memorises the noise |

## How to fight overfitting
More data, a simpler model, **regularisation**, cross-validation to choose the complexity, feature selection, early stopping, ensembles.

## Examples

### Example 1: Degree vs train and test error  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(0)
X = np.sort(rng.uniform(0, 1, 40)).reshape(-1, 1)
y = np.sin(2 * np.pi * X.ravel()) + rng.normal(0, 0.25, 40)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=1)
print(f"{'degree':>6} {'train MSE':>10} {'test MSE':>10}")
for d in [1, 3, 5, 9, 15]:
    m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(X_tr, y_tr)
    tr, te = mean_squared_error(y_tr, m.predict(X_tr)), mean_squared_error(y_te, m.predict(X_te))
    flag = "underfit" if d == 1 else "overfit!" if te > 3 * tr and d > 5 else ""
    print(f"{d:>6} {tr:>10.4f} {te:>10.4f}  {flag}")
```

### Example 2: Seeing underfitting and overfitting  ([`example_2.py`](example_2.py))

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(0)
X = np.sort(rng.uniform(0, 1, 20)).reshape(-1, 1)
y = np.sin(2 * np.pi * X.ravel()) + rng.normal(0, 0.2, 20)
grid = np.linspace(0, 1, 300).reshape(-1, 1)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
for ax, d, title in zip(axes, [1, 4, 15], ["underfit (degree 1)", "good fit (degree 4)", "overfit (degree 15)"]):
    m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(X, y)
    ax.scatter(X, y); ax.plot(grid, np.clip(m.predict(grid), -2, 2), "r"); ax.plot(grid, np.sin(2 * np.pi * grid), "g--", alpha=0.5)
    ax.set_title(title); ax.set_ylim(-2, 2)
fig.tight_layout(); print("green = truth, red = model"); plt.show()
```

### Example 3: More data tames a complex model  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(3)
X_test = rng.uniform(0, 1, (2000, 1)); y_test = np.sin(2 * np.pi * X_test.ravel())
for n in [15, 50, 200, 2000]:
    X = rng.uniform(0, 1, (n, 1)); y = np.sin(2 * np.pi * X.ravel()) + rng.normal(0, 0.25, n)
    m = make_pipeline(PolynomialFeatures(12), LinearRegression()).fit(X, y)
    print(f"n={n:<5} degree-12 test MSE = {mean_squared_error(y_test, m.predict(X_test)):.4f}")
```

## Practice

1. Use 5-fold CV to choose the best polynomial degree automatically.
2. Fit a degree-2 model of electricity load vs temperature (a U-shape: heating and cooling).
3. Explain why polynomial features explode in high dimensions.

---

[⬅ Day 035](../Day-035-Gradient-Descent-for-Linear-Regression-From-Scratch/README.md) · [🏠 Home](../README.md) · [Day 037 ➡](../Day-037-Regularization-Ridge-Lasso-and-ElasticNet/README.md)
