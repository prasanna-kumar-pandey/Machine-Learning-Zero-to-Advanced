# Day 035 · Gradient Descent for Linear Regression (From Scratch)

_Regression_

## Why not always use the closed form?
`(XᵀX)⁻¹` costs **O(n_features³)**, needs all the data in memory, and doesn't exist for most other models. Gradient descent scales to **millions** of rows and features and is how almost all ML is trained.

## The algorithm
```
ŷ = Xw + b
L = (1/n) Σ (ŷ − y)²                  (MSE)
∂L/∂w = (2/n) Xᵀ(ŷ − y)
∂L/∂b = (2/n) Σ(ŷ − y)
w ← w − η ∂L/∂w,   b ← b − η ∂L/∂b
```
## Practical tips
- **Scale the features** first, or it converges very slowly.
- Plot the **loss curve**: it should fall smoothly. If it oscillates, lower the learning rate.
- Use mini-batches for big data. `SGDRegressor` does this in sklearn.

## Examples

### Example 1: A LinearRegressionGD class  ([`example_1.py`](example_1.py))

```python
import numpy as np

class LinearRegressionGD:
    def __init__(self, lr=0.05, epochs=1000):
        self.lr, self.epochs = lr, epochs
    def fit(self, X, y):
        n, d = X.shape
        self.w, self.b, self.history = np.zeros(d), 0.0, []
        for _ in range(self.epochs):
            err = X @ self.w + self.b - y
            self.w -= self.lr * 2 / n * X.T @ err
            self.b -= self.lr * 2 / n * err.sum()
            self.history.append((err ** 2).mean())
        return self
    def predict(self, X):
        return X @ self.w + self.b

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 3))
y = X @ np.array([4.0, -2.0, 1.5]) + 10 + rng.normal(0, 0.5, 500)
m = LinearRegressionGD().fit(X, y)
print("weights:", m.w.round(3), "bias:", round(m.b, 3), "(the truth is [4, -2, 1.5], 10)")
print("loss at epochs 0, 10, 50, 999:", [round(float(m.history[i]), 3) for i in [0, 10, 50, 999]])
```

### Example 2: Comparing with the closed form and SGDRegressor  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
X = StandardScaler().fit_transform(X)
ols = LinearRegression().fit(X, y)
w, b = np.zeros(X.shape[1]), 0.0
for _ in range(20000):
    err = X @ w + b - y
    w -= 0.05 * 2 / len(y) * X.T @ err; b -= 0.05 * 2 / len(y) * err.sum()
sgd = SGDRegressor(max_iter=2000, tol=1e-6, eta0=0.01, random_state=0).fit(X, y)
print("OLS coef[:4]:", ols.coef_[:4].round(2))
print("GD  coef[:4]:", w[:4].round(2))
print("SGD coef[:4]:", sgd.coef_[:4].round(2))
print("R²: OLS", round(ols.score(X, y), 4), "| GD", round(1 - ((X @ w + b - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(), 4), "| SGD", round(sgd.score(X, y), 4))
```

### Example 3: Visualising gradient descent on the loss surface  ([`example_3.py`](example_3.py))

```python
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
x = rng.uniform(-2, 2, 80); y = 3 * x + 1 + rng.normal(0, 0.5, 80)
W, B = np.meshgrid(np.linspace(-1, 6, 120), np.linspace(-3, 5, 120))
L = ((W[..., None] * x + B[..., None] - y) ** 2).mean(axis=-1)
w, b, path = -0.5, 4.0, []
for _ in range(40):
    path.append((w, b)); err = w * x + b - y
    w -= 0.1 * 2 * (err * x).mean(); b -= 0.1 * 2 * err.mean()
path = np.array(path)
plt.contour(W, B, L, levels=30); plt.plot(path[:, 0], path[:, 1], "o-r", ms=3)
plt.xlabel("w"); plt.ylabel("b"); plt.title("Gradient descent walking down the MSE bowl")
print("final w, b:", round(w, 3), round(b, 3))
plt.show()
```

## Practice

1. Add mini-batches and early stopping to `LinearRegressionGD`.
2. Plot the loss curves for 4 different learning rates.
3. Implement gradient descent with momentum and compare how fast it converges.

---

[⬅ Day 034](../Day-034-Multiple-Linear-Regression-and-Its-Assumptions/README.md) · [🏠 Home](../README.md) · [Day 036 ➡](../Day-036-Polynomial-Regression-and-Overfitting/README.md)
