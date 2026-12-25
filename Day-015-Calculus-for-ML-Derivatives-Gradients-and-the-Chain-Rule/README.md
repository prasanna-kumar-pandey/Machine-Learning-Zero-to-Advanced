# Day 015 · Calculus for ML: Derivatives, Gradients and the Chain Rule

_Foundations_

## Why calculus?
Training means **minimising a loss**. To minimise something, we need to know which direction lowers the loss, and that's what **derivatives** tell us.

## The essentials
| Concept | Meaning |
|---------|---------|
| Derivative `f'(x)` | the slope: how fast f changes when x changes |
| Partial derivative `∂f/∂w` | the slope along one variable, with the others fixed |
| **Gradient** `∇f` | the vector of all partial derivatives; it points **uphill** |
| **Chain rule** `d/dx f(g(x)) = f'(g(x))·g'(x)` | the basis of **backpropagation** |
| Second derivative / Hessian | curvature: convex or concave |

## Derivatives you'll need
- `d/dx xⁿ = n xⁿ⁻¹`, `d/dx eˣ = eˣ`, `d/dx ln x = 1/x`
- Sigmoid: `σ'(x) = σ(x)(1 − σ(x))`
- ReLU: `1 if x > 0 else 0`
- MSE: `d/dw (1/n)Σ(wx − y)² = (2/n)Σ(wx − y)x`

## Numerical check
`f'(x) ≈ (f(x+h) − f(x−h)) / 2h`, the **gradient check** used to debug ML code.

## Examples

### Example 1: Analytical vs numerical derivatives  ([`example_1.py`](example_1.py))

```python
import numpy as np

def numeric_grad(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

sigmoid = lambda x: 1 / (1 + np.exp(-x))
tests = [
    ("x^3",      lambda x: x ** 3,        lambda x: 3 * x ** 2),
    ("e^x",      np.exp,                  np.exp),
    ("ln x",     np.log,                  lambda x: 1 / x),
    ("sigmoid",  sigmoid,                 lambda x: sigmoid(x) * (1 - sigmoid(x))),
    ("sin(x^2)", lambda x: np.sin(x**2),  lambda x: np.cos(x**2) * 2 * x),   # chain rule
]
x = 1.3
for name, f, df in tests:
    print(f"{name:<9} analytic={df(x):+.6f} numeric={numeric_grad(f, x):+.6f}")
```

### Example 2: Gradient of a loss function (partial derivatives)  ([`example_2.py`](example_2.py))

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(0, 5, 20)
y = 2 * x + 1 + rng.normal(0, 0.3, 20)

def loss(w, b):
    return np.mean((w * x + b - y) ** 2)

def grad(w, b):
    err = w * x + b - y
    return np.array([2 * np.mean(err * x), 2 * np.mean(err)])   # [∂L/∂w, ∂L/∂b]

w, b, h = 0.5, 0.0, 1e-6
numeric = np.array([(loss(w + h, b) - loss(w - h, b)) / (2 * h), (loss(w, b + h) - loss(w, b - h)) / (2 * h)])
print("analytic gradient:", grad(w, b).round(5))
print("numeric gradient :", numeric.round(5))
print("negative gradient (the direction to move):", (-grad(w, b)).round(3), "-> increase both w and b")
```

### Example 3: The chain rule through a tiny neural network  ([`example_3.py`](example_3.py))

```python
import numpy as np

# y_hat = sigmoid(w2 * relu(w1 * x)), loss = (y_hat - y)^2
x, y = 2.0, 1.0
w1, w2 = 0.5, -1.2
relu = lambda z: max(0.0, z)
sig = lambda z: 1 / (1 + np.exp(-z))

z1 = w1 * x; a1 = relu(z1); z2 = w2 * a1; yhat = sig(z2); L = (yhat - y) ** 2   # forward pass
dL_dyhat = 2 * (yhat - y)                                                          # backward pass
dyhat_dz2 = yhat * (1 - yhat)
dL_dw2 = dL_dyhat * dyhat_dz2 * a1
dL_da1 = dL_dyhat * dyhat_dz2 * w2
dL_dw1 = dL_da1 * (1.0 if z1 > 0 else 0.0) * x
print(f"loss={L:.4f}  dL/dw1={dL_dw1:.5f}  dL/dw2={dL_dw2:.5f}")

def full_loss(a, b):
    return (sig(b * relu(a * x)) - y) ** 2
h = 1e-6
print("numeric check:", round((full_loss(w1 + h, w2) - full_loss(w1 - h, w2)) / (2 * h), 5),
      round((full_loss(w1, w2 + h) - full_loss(w1, w2 - h)) / (2 * h), 5))
```

## Practice

1. Derive the gradient of the binary cross-entropy loss with respect to w for logistic regression.
2. Write a gradient checker that works for a vector of parameters.
3. Plot a function together with its derivative and mark where the derivative is 0.

---

[⬅ Day 014](../Day-014-Linear-Algebra-for-ML-Matrices-Eigenvalues-and-SVD/README.md) · [🏠 Home](../README.md) · [Day 016 ➡](../Day-016-Optimization-Gradient-Descent-and-Its-Variants/README.md)
