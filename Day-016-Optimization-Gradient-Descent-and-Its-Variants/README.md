# Day 016 · Optimization: Gradient Descent and Its Variants

_Foundations_

## Gradient descent
```
repeat:  θ = θ − η · ∇L(θ)
```
- **η (the learning rate)**: too small is slow, too large makes it diverge or oscillate.
- **Convex** functions (MSE in linear regression) have one global minimum. Neural networks are **non-convex**, with many local minima and saddle points.

## Variants
| Method | Idea |
|--------|------|
| Batch GD | the gradient uses all the data: stable but slow |
| **SGD** | one sample at a time: noisy but fast, and can escape local minima |
| **Mini-batch** | 32–512 samples: the standard choice |
| **Momentum** | `v = βv + ∇L; θ −= ηv`, like a rolling ball that speeds through valleys |
| **RMSprop** | divides by a running average of squared gradients, so each parameter gets its own step size |
| **Adam** | momentum + RMSprop + bias correction: the default for deep learning |

## Learning-rate schedules
Step decay, exponential decay, cosine annealing, warm-up.

## Convergence checks
Watch for the loss to plateau, the gradient norm to get close to 0, or the validation loss to start rising (stop early).

## Examples

### Example 1: The effect of the learning rate  ([`example_1.py`](example_1.py))

```python
import numpy as np

f = lambda x: (x - 3) ** 2 + 1
df = lambda x: 2 * (x - 3)
for lr in [0.01, 0.1, 0.5, 0.9, 1.05]:
    x, path = -4.0, []
    for _ in range(30):
        x -= lr * df(x)
        path.append(x)
    status = "diverged 💥" if abs(x) > 100 else ("converged ✅" if abs(x - 3) < 1e-3 else "still slow 🐢")
    print(f"lr={lr:<5} final x={x:10.4f}  f(x)={f(x):12.4f}  {status}  first steps={np.round(path[:3], 2)}")
```

### Example 2: SGD, Momentum, RMSprop and Adam on a tricky function  ([`example_2.py`](example_2.py))

```python
import numpy as np

def f(p):  return 0.1 * p[0] ** 2 + 2 * p[1] ** 2          # an elongated valley
def grad(p): return np.array([0.2 * p[0], 4 * p[1]])

def run(method, steps=100, lr=0.1):
    p, v, s = np.array([-8.0, 2.0]), np.zeros(2), np.zeros(2)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        g = grad(p)
        if method == "GD":
            p -= lr * g
        elif method == "Momentum":
            v = b1 * v + g; p -= lr * v
        elif method == "RMSprop":
            s = b2 * s + (1 - b2) * g ** 2; p -= lr * g / (np.sqrt(s) + eps)
        elif method == "Adam":
            v = b1 * v + (1 - b1) * g; s = b2 * s + (1 - b2) * g ** 2
            p -= lr * (v / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps)
    return p, f(p)

for m in ["GD", "Momentum", "RMSprop", "Adam"]:
    p, val = run(m, lr=0.4 if m == "GD" else 0.1)
    print(f"{m:<9} -> point {p.round(4)}  loss {val:.6f}")
```

### Example 3: Batch vs mini-batch vs stochastic on linear regression  ([`example_3.py`](example_3.py))

```python
import numpy as np

rng = np.random.default_rng(1)
X = rng.normal(size=(2000, 3))
y = X @ np.array([2.0, -1.0, 0.5]) + 3 + rng.normal(0, 0.1, 2000)
Xb = np.column_stack([np.ones(len(X)), X])

def train(batch_size, epochs=20, lr=0.05):
    w = np.zeros(4)
    updates = 0
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for start in range(0, len(X), batch_size):
            b = idx[start:start + batch_size]
            g = 2 / len(b) * Xb[b].T @ (Xb[b] @ w - y[b])
            w -= lr * g; updates += 1
    return w, np.mean((Xb @ w - y) ** 2), updates

for name, bs in [("batch", 2000), ("mini-batch 64", 64), ("stochastic (1)", 1)]:
    w, mse, n = train(bs, lr=0.05 if bs > 1 else 0.005)
    print(f"{name:<15} weights={w.round(3)}  MSE={mse:.4f}  updates={n}")
```

## Practice

1. Add a learning-rate decay schedule to plain GD and compare how fast it converges.
2. Minimise the Rosenbrock function `(1-x)² + 100(y-x²)²` with Adam.
3. Show how momentum helps escape a small local minimum in a 1D function.

---

[⬅ Day 015](../Day-015-Calculus-for-ML-Derivatives-Gradients-and-the-Chain-Rule/README.md) · [🏠 Home](../README.md) · [Day 017 ➡](../Day-017-Probability-for-ML-Rules-Conditional-Probability-and-Bayes/README.md)
