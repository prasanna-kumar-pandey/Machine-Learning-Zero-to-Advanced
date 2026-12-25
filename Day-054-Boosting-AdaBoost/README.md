# Day 054 · Boosting: AdaBoost

_Ensembles and Model Selection_

## The boosting idea
Train **weak learners in sequence**. Each new one focuses on the mistakes of the ones before. The final model is a **weighted sum**.

## AdaBoost (Adaptive Boosting)
1. Start with equal sample weights.
2. Train a weak learner (usually a **stump**, a tree of depth 1).
3. Compute its weighted error ε and its **say**: `α = ½ ln((1 − ε)/ε)`.
4. **Increase the weights** of the misclassified samples: `w ← w · e^{α}`. Decrease the weights of the correct ones. Normalise.
5. Repeat. Prediction: `sign(Σ αₜ hₜ(x))`.

## Notes
- Turns weak learners (barely better than random) into a strong one.
- Sensitive to **noise and outliers**, because they get huge weights.
- Hyperparameters: `n_estimators`, `learning_rate`, and the depth of the base estimator.

## Examples

### Example 1: AdaBoost from scratch with stumps  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(n_samples=1500, n_features=10, n_informative=5, random_state=0)
y = np.where(y == 0, -1, 1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
w = np.full(len(y_tr), 1 / len(y_tr))
stumps, alphas = [], []
for t in range(1, 101):
    stump = DecisionTreeClassifier(max_depth=1).fit(X_tr, y_tr, sample_weight=w)
    pred = stump.predict(X_tr)
    err = w[pred != y_tr].sum()
    alpha = 0.5 * np.log((1 - err) / (err + 1e-10))
    w *= np.exp(-alpha * y_tr * pred); w /= w.sum()            # mistakes get heavier
    stumps.append(stump); alphas.append(alpha)
    if t in (1, 5, 20, 100):
        F = sum(a * s.predict(X_te) for a, s in zip(alphas, stumps))
        print(f"{t:>3} stumps: test accuracy = {(np.sign(F) == y_te).mean():.3f}  (this stump's error {err:.3f}, say {alpha:.3f})")
```

### Example 2: sklearn AdaBoost: learning rate and base depth  ([`example_2.py`](example_2.py))

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
for depth in [1, 2]:
    for lr in [0.1, 0.5, 1.0]:
        m = AdaBoostClassifier(DecisionTreeClassifier(max_depth=depth), n_estimators=200, learning_rate=lr, random_state=0)
        print(f"base depth={depth} learning_rate={lr:<4} CV accuracy={cross_val_score(m, X, y, cv=5).mean():.4f}")
```

### Example 3: AdaBoost is sensitive to label noise  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=3000, n_informative=6, random_state=1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
rng = np.random.default_rng(0)
for noise in [0.0, 0.1, 0.25]:
    y_noisy = y_tr.copy(); flip = rng.random(len(y_tr)) < noise; y_noisy[flip] = 1 - y_noisy[flip]
    ada = AdaBoostClassifier(n_estimators=300, random_state=0).fit(X_tr, y_noisy).score(X_te, y_te)
    rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(X_tr, y_noisy).score(X_te, y_te)
    print(f"label noise {noise:.0%}: AdaBoost={ada:.3f}  RandomForest={rf:.3f}")
```

## Practice

1. Plot how the training error and test error change with the number of stumps.
2. Show which samples end up with the highest weights. Are they outliers?
3. Implement AdaBoost.R2 for regression (or try `AdaBoostRegressor`).

---

[⬅ Day 053](../Day-053-Random-Forest-Deep-Dive-Feature-Importance-and-Permutation-Importance/README.md) · [🏠 Home](../README.md) · [Day 055 ➡](../Day-055-Gradient-Boosting-From-Scratch/README.md)
