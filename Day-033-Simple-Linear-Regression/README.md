# Day 033 · Simple Linear Regression

_Regression_

## The model
`ŷ = w·x + b`: a straight line through the data.

## Finding the best line: Ordinary Least Squares (OLS)
Minimise the **sum of squared errors** `Σ(yᵢ − ŷᵢ)²`. The closed-form solution:
```
w = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)²       b = ȳ − w·x̄
```
## How to read it
- **w (the slope)**: how much y changes for a 1-unit increase in x.
- **b (the intercept)**: y when x = 0.
- **R²**: the fraction of the variance in y that the model explains (1 is perfect, 0 is no better than predicting the mean).

## Residuals
`residual = y − ŷ`. A good model has residuals that look like **random noise**, with no pattern left in them.

## Examples

### Example 1: Linear regression from scratch  ([`example_1.py`](example_1.py))

```python
import numpy as np

class SimpleLinearRegression:
    def fit(self, x, y):
        xm, ym = x.mean(), y.mean()
        self.w = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
        self.b = ym - self.w * xm
        return self
    def predict(self, x):
        return self.w * x + self.b
    def r2(self, x, y):
        return 1 - ((y - self.predict(x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()

rng = np.random.default_rng(0)
temp = rng.uniform(15, 45, 60)                                 # °C
load = 120 + 6.5 * temp + rng.normal(0, 15, 60)                # MW (more AC load on hot days)
m = SimpleLinearRegression().fit(temp, load)
print(f"load = {m.w:.2f} × temp + {m.b:.2f}   R² = {m.r2(temp, load):.3f}")
print("predicted load at 40°C:", m.predict(40).round(1), "MW")
```

### Example 2: The same thing with scikit-learn, plus a residual plot  ([`example_2.py`](example_2.py))

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
temp = rng.uniform(15, 45, 60).reshape(-1, 1)                  # sklearn wants 2D X
load = 120 + 6.5 * temp.ravel() + rng.normal(0, 15, 60)
model = LinearRegression().fit(temp, load)
print("coef:", model.coef_.round(3), "intercept:", model.intercept_.round(3), "R²:", round(model.score(temp, load), 3))
pred = model.predict(temp)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
a1.scatter(temp, load, alpha=0.6); xs = np.linspace(15, 45, 2).reshape(-1, 1); a1.plot(xs, model.predict(xs), "r")
a1.set(title="Fitted line", xlabel="temperature °C", ylabel="load MW")
a2.scatter(pred, load - pred); a2.axhline(0, color="r"); a2.set(title="Residuals look random = good", xlabel="predicted", ylabel="residual")
fig.tight_layout(); plt.show()
```

### Example 3: When a straight line is wrong: patterns in the residuals  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(1)
x = rng.uniform(0, 10, 100).reshape(-1, 1)
y = 2 + 0.8 * x.ravel() ** 2 + rng.normal(0, 3, 100)         # the truth is a curve
m = LinearRegression().fit(x, y)
res = y - m.predict(x)
order = np.argsort(x.ravel())
chunks = np.array_split(res[order], 5)
print("R² =", round(m.score(x, y), 3), "(looks OK...)")
print("mean residual by x-range:", [round(float(c.mean()), 1) for c in chunks])
print("-> residuals are + at the ends and − in the middle: a U-shape means the model is missing a curve")
```

## Practice

1. Derive the OLS formulas by setting the derivatives of the SSE to zero.
2. Fit price vs area for a small dataset of houses you make up.
3. Calculate R² by hand and compare it with `model.score`.

---

[⬅ Day 032](../Day-032-Scikit-learn-API-Pipelines-and-ColumnTransformer/README.md) · [🏠 Home](../README.md) · [Day 034 ➡](../Day-034-Multiple-Linear-Regression-and-Its-Assumptions/README.md)
