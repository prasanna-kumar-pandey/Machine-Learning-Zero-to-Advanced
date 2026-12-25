# Day 037 · Regularization: Ridge, Lasso and ElasticNet

_Regression_

## The idea
Add a **penalty on large weights** to the loss, so the model stays simple:
| Model | Loss | Effect |
|-------|------|--------|
| **Ridge (L2)** | MSE + α Σwᵢ² | shrinks every weight smoothly; handles multicollinearity |
| **Lasso (L1)** | MSE + α Σ\|wᵢ\| | pushes some weights to **exactly 0**, so it selects features |
| **ElasticNet** | MSE + α[ρ Σ\|w\| + (1−ρ) Σw²] | mixes the two; good with correlated groups of features |

## α (lambda): the regularisation strength
- α = 0 gives plain OLS (it may overfit).
- A huge α makes every weight close to 0 (it underfits).
- Choose α with cross-validation: `RidgeCV`, `LassoCV`, `ElasticNetCV`.

⚠️ **Always scale the features** before regularising, because the penalty depends on each feature's scale.

Bayesian view: Ridge = a Gaussian prior on the weights, Lasso = a Laplace prior (MAP estimation).

## Examples

### Example 1: Ridge and Lasso coefficient paths  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True, as_frame=True)
Xs = StandardScaler().fit_transform(X)
rows = {}
for a in [0.01, 1, 10, 100]:
    rows[f"Ridge α={a}"] = Ridge(alpha=a).fit(Xs, y).coef_
    rows[f"Lasso α={a}"] = Lasso(alpha=a, max_iter=10000).fit(Xs, y).coef_
df = pd.DataFrame(rows, index=X.columns).T.round(1)
print(df[["bmi", "bp", "s1", "s2", "s5", "age"]])
print("\nNumber of zero coefficients:", {k: int((v == 0).sum()) for k, v in rows.items() if "Lasso" in k})
```

### Example 2: Choosing alpha with cross-validation  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

X, y = load_diabetes(return_X_y=True)
alphas = np.logspace(-3, 3, 30)
models = {"OLS": LinearRegression(), "RidgeCV": RidgeCV(alphas=alphas),
          "LassoCV": LassoCV(alphas=alphas, max_iter=20000), "ElasticNetCV": ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], max_iter=20000)}
for name, m in models.items():
    pipe = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), m)   # 65 features -> overfit risk
    score = cross_val_score(pipe, X, y, cv=5, scoring="r2").mean()
    alpha = pipe.fit(X, y)[-1].alpha_ if name != "OLS" else "-"
    print(f"{name:<13} CV R² = {score:.3f}  chosen alpha = {alpha if isinstance(alpha, str) else round(alpha, 3)}")
```

### Example 3: Lasso finds the truly useful features  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.linear_model import LassoCV, LinearRegression

rng = np.random.default_rng(0)
n, d = 100, 50
X = rng.normal(size=(n, d))
true_w = np.zeros(d); true_w[[3, 17, 42]] = [5, -3, 2]
y = X @ true_w + rng.normal(0, 1, n)
lasso = LassoCV(cv=5).fit(X, y)
ols = LinearRegression().fit(X, y)
print("Lasso nonzero features:", np.flatnonzero(np.abs(lasso.coef_) > 0.1), "values:", lasso.coef_[np.abs(lasso.coef_) > 0.1].round(2))
print("OLS gives", (np.abs(ols.coef_) > 0.1).sum(), "'important' features (mostly noise)")
```

## Practice

1. Plot the full coefficient path of Lasso as α changes (`lasso_path`).
2. Write Ridge regression from scratch: w = (XᵀX + αI)⁻¹Xᵀy.
3. When would you choose ElasticNet over Lasso?

---

[⬅ Day 036](../Day-036-Polynomial-Regression-and-Overfitting/README.md) · [🏠 Home](../README.md) · [Day 038 ➡](../Day-038-Regression-Metrics/README.md)
