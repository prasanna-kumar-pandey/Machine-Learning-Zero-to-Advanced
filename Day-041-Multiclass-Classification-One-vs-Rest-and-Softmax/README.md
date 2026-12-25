# Day 041 · Multiclass Classification: One-vs-Rest and Softmax

_Classification_

## Strategies for more than 2 classes
| Strategy | How it works |
|----------|--------------|
| **One-vs-Rest (OvR)** | K binary models ("is it class k?"); pick the most confident |
| **One-vs-One (OvO)** | K(K−1)/2 models, one for each pair; majority vote (SVMs use this) |
| **Softmax (multinomial)** | one model with K outputs; `P(k) = e^{z_k} / Σ e^{z_j}` |

## Softmax regression
- K weight vectors (a weight **matrix** W of shape d × K).
- Loss: **categorical cross-entropy** `−Σ yₖ log pₖ`, with one-hot y.
- Gradient: `Xᵀ(P − Y)/n`. It looks exactly like the binary case!
- This is the **output layer of every neural network classifier**.

**Multi-label** classification is different: one sample can have **several** labels (a movie that's both action and comedy). It uses one sigmoid per label.

## Examples

### Example 1: Softmax regression from scratch on iris  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=1)
sc = StandardScaler().fit(X_tr); X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)
K = 3
Y = np.eye(K)[y_tr]                            # one-hot labels
W, b = np.zeros((X.shape[1], K)), np.zeros(K)
for epoch in range(1000):
    P = softmax(X_tr @ W + b)
    W -= 0.1 * X_tr.T @ (P - Y) / len(Y); b -= 0.1 * (P - Y).mean(axis=0)
    if epoch % 250 == 0:
        print(f"epoch {epoch}: cross-entropy = {-np.mean(np.log(P[np.arange(len(y_tr)), y_tr])):.4f}")
pred = softmax(X_te @ W + b).argmax(axis=1)
print("test accuracy:", (pred == y_te).mean().round(3))
print("probabilities for the first test flower:", softmax(X_te[:1] @ W + b).round(3))
```

### Example 2: OvR vs OvO vs multinomial in sklearn  ([`example_2.py`](example_2.py))

```python
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
base = LogisticRegression(max_iter=2000)
for name, model in [("multinomial (softmax)", base), ("one-vs-rest", OneVsRestClassifier(base)), ("one-vs-one", OneVsOneClassifier(base))]:
    pipe = make_pipeline(StandardScaler(), model)
    n_models = 1 if "softmax" in name else (10 if "rest" in name else 45)
    print(f"{name:<22} models={n_models:<3} accuracy={cross_val_score(pipe, X, y, cv=5).mean():.4f}")
```

### Example 3: Multi-label classification  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import hamming_loss

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 6))
action = (X[:, 0] + X[:, 1] > 0).astype(int)
comedy = (X[:, 2] - X[:, 3] > 0.5).astype(int)
romance = (X[:, 4] > 0.8).astype(int)
Y = np.column_stack([action, comedy, romance])           # a movie can have several genres
model = MultiOutputClassifier(LogisticRegression()).fit(X[:400], Y[:400])
pred = model.predict(X[400:])
print("example predictions [action, comedy, romance]:\n", pred[:5])
print("exact-match accuracy:", (pred == Y[400:]).all(axis=1).mean(), "| hamming loss:", round(hamming_loss(Y[400:], pred), 3))
```

## Practice

1. Show that softmax with 2 classes is the same as a sigmoid.
2. Use the from-scratch softmax on the wine dataset.
3. Give an example of a multi-label problem in electrical engineering.

---

[⬅ Day 040](../Day-040-Logistic-Regression/README.md) · [🏠 Home](../README.md) · [Day 042 ➡](../Day-042-Classification-Metrics-Confusion-Matrix-Precision-Recall-and-F1/README.md)
