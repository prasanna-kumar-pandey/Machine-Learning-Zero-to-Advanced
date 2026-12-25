# Day 047 · SVM Kernels: Non-Linear Decision Boundaries

_Classification_

## The kernel trick
Map the data into a **higher-dimensional space** where it becomes linearly separable, without ever computing that space. You only compute `K(x, x')`, a similarity between two points.

| Kernel | Formula | Use |
|--------|---------|-----|
| Linear | x·x' | text, many features |
| Polynomial | (γx·x' + r)^d | interactions |
| **RBF (Gaussian)** | exp(−γ\|\|x − x'\|\|²) | the **default**; flexible |
| Sigmoid | tanh(γx·x' + r) | rarely used |

## RBF hyperparameters
- **γ (gamma)**: how far one point's influence reaches. A **large γ** gives wiggly boundaries (overfitting); a small γ gives smooth ones.
- **C**: the trade-off between margin and errors.
- Tune both together on a log grid: C ∈ {0.1 … 1000}, γ ∈ {0.001 … 10}.

## Limits
Training is O(n²) to O(n³), so it's slow beyond about 50k samples. Use LinearSVC or kernel approximation (`Nystroem`, `RBFSampler`) for big data.

## Examples

### Example 1: The kernel trick made visible  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import make_circles
from sklearn.svm import SVC

X, y = make_circles(n_samples=400, factor=0.4, noise=0.08, random_state=0)
print("linear SVM on circles:", SVC(kernel="linear").fit(X, y).score(X, y))
Z = np.column_stack([X, (X ** 2).sum(1)])          # add a 3rd feature: r² = x² + y²
print("linear SVM after adding r²:", SVC(kernel="linear").fit(Z, y).score(Z, y), "-> separable in 3D!")
print("RBF kernel (does that implicitly):", SVC(kernel="rbf").fit(X, y).score(X, y))
```

### Example 2: The effect of gamma and C on the decision boundary  ([`example_2.py`](example_2.py))

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = make_moons(n_samples=300, noise=0.25, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
xx, yy = np.meshgrid(np.linspace(-1.5, 2.5, 200), np.linspace(-1, 1.5, 200))
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (g, C) in zip(axes, [(0.1, 1), (1, 1), (50, 100)]):
    m = SVC(gamma=g, C=C).fit(X_tr, y_tr)
    ax.contourf(xx, yy, m.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape), alpha=0.3, cmap="coolwarm")
    ax.scatter(X_tr[:, 0], X_tr[:, 1], c=y_tr, cmap="coolwarm", s=12)
    ax.set_title(f"γ={g}, C={C}: train {m.score(X_tr, y_tr):.2f} / test {m.score(X_te, y_te):.2f}")
    print(f"gamma={g:<4} C={C:<4} train={m.score(X_tr, y_tr):.3f} test={m.score(X_te, y_te):.3f} SVs={m.n_support_.sum()}")
fig.tight_layout(); plt.show()
```

### Example 3: Tuning an RBF SVM, and a kernel approximation for speed  ([`example_3.py`](example_3.py))

```python
import time
from sklearn.datasets import load_digits
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
grid = GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": [1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1]}, cv=5).fit(X, y)
print("best:", grid.best_params_, "accuracy:", round(grid.best_score_, 4))
t = time.perf_counter()
approx = make_pipeline(StandardScaler(), Nystroem(gamma=0.01, n_components=400, random_state=0), SGDClassifier(random_state=0))
print("Nystroem + linear:", cross_val_score(approx, X, y, cv=5).mean().round(4), f"({time.perf_counter() - t:.1f}s)")
```

## Practice

1. Try the polynomial kernel with degrees 2–5 on the moons data.
2. Write the RBF kernel matrix by hand for 5 points.
3. Compare the training time of an RBF SVM and Nystroem as n grows.

---

[⬅ Day 046](../Day-046-Support-Vector-Machines-Linear-SVM/README.md) · [🏠 Home](../README.md) · [Day 048 ➡](../Day-048-Decision-Trees-How-They-Split/README.md)
