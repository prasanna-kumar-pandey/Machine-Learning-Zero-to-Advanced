# Day 039 · The Bias-Variance Trade-off and Learning Curves

_Regression_

## Expected error = Bias² + Variance + Irreducible noise
- **Bias**: error from wrong assumptions (a model that's too simple). It **underfits**.
- **Variance**: sensitivity to the particular training set (a model that's too complex). It **overfits**.
- **Noise**: randomness in the data that no model can remove.

## Diagnosing with learning curves (score vs training-set size)
| Pattern | Problem | Fix |
|---------|---------|-----|
| Train and validation both low, close together | **high bias** | a more complex model, more features, less regularisation |
| Train high, validation much lower, big gap | **high variance** | more data, regularisation, simpler model, dropout, ensembles |
| Both high and close | 🎉 a good model | |

## Validation curves (score vs a hyperparameter)
These show the sweet spot of model complexity (tree depth, polynomial degree, α, k).

## Examples

### Example 1: Measuring bias and variance by simulation  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
f = lambda x: np.sin(3 * x)
x_test = np.linspace(-1, 1, 50)
for name, make in [("Linear (simple)", LinearRegression), ("Tree depth=2", lambda: DecisionTreeRegressor(max_depth=2)),
                   ("Tree depth=None", DecisionTreeRegressor)]:
    preds = []
    for _ in range(200):                                  # 200 different training sets
        x = rng.uniform(-1, 1, 40); y = f(x) + rng.normal(0, 0.3, 40)
        preds.append(make().fit(x.reshape(-1, 1), y).predict(x_test.reshape(-1, 1)))
    preds = np.array(preds)
    bias2 = ((preds.mean(axis=0) - f(x_test)) ** 2).mean()
    var = preds.var(axis=0).mean()
    print(f"{name:<16} bias²={bias2:.4f}  variance={var:.4f}  total={bias2 + var + 0.09:.4f}")
```

### Example 2: Learning curves  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import learning_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
for name, model in [("GaussianNB (high bias)", GaussianNB()), ("SVC rbf", SVC(gamma=0.001))]:
    sizes, tr, va = learning_curve(model, X, y, cv=5, train_sizes=np.linspace(0.1, 1, 5))
    print(name)
    for s, t, v in zip(sizes, tr.mean(1), va.mean(1)):
        print(f"   n={s:<5} train={t:.3f}  validation={v:.3f}  gap={t - v:.3f}")
```

### Example 3: A validation curve to find the sweet spot  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import validation_curve
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
depths = [1, 2, 3, 4, 6, 8, 12, 20]
tr, va = validation_curve(DecisionTreeClassifier(random_state=0), X, y, param_name="max_depth", param_range=depths, cv=5)
for d, t, v in zip(depths, tr.mean(1), va.mean(1)):
    print(f"max_depth={d:<3} train={t:.3f} val={v:.3f} {'█' * int((v - 0.85) * 200)}")
print("best depth:", depths[int(np.argmax(va.mean(1)))])
```

## Practice

1. Plot the learning curves from Example 2 with matplotlib.
2. Make a validation curve for k in KNN (k = 1 to 50).
3. For each pattern of train/validation scores, write down the action you would take.

---

[⬅ Day 038](../Day-038-Regression-Metrics/README.md) · [🏠 Home](../README.md) · [Day 040 ➡](../Day-040-Logistic-Regression/README.md)
