# Day 081 · The Perceptron: The First Neural Network

_Deep Learning_

## The artificial neuron
`output = activation(w · x + b)`

The **perceptron** (invented in 1958) uses a step function and learns with a simple rule:
```
if wrong:  w ← w + η · (y − ŷ) · x
```
## What one neuron can do
- It can learn any **linearly separable** function: AND, OR, NOT.
- It **cannot learn XOR**. This limitation, highlighted in the 1969 *Perceptrons* book, contributed to the first "AI winter".
- **The fix**: stack neurons in **layers** with non-linear activations, which gives the **multi-layer perceptron (MLP)**.

## The biological analogy
Inputs ≈ dendrites, weights ≈ synapse strengths, activation ≈ the neuron firing. (The analogy is loose; modern deep learning is mostly maths and engineering.)

## Examples

### Example 1: Perceptron from scratch: AND, OR and the XOR failure  ([`example_1.py`](example_1.py))

```python
import numpy as np

def train_perceptron(X, y, epochs=20, lr=0.1):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        for xi, yi in zip(X, y):
            pred = int(w @ xi + b > 0)
            w += lr * (yi - pred) * xi
            b += lr * (yi - pred)
    return w, b

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for name, y in [("AND", [0, 0, 0, 1]), ("OR", [0, 1, 1, 1]), ("XOR", [0, 1, 1, 0])]:
    w, b = train_perceptron(X, np.array(y))
    pred = (X @ w + b > 0).astype(int)
    print(f"{name}: weights={w} bias={b:.1f} predictions={pred.tolist()} target={y} {'✅' if pred.tolist() == y else '❌ not linearly separable'}")
```

### Example 2: sklearn Perceptron on real data  ([`example_2.py`](example_2.py))

```python
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.linear_model import Perceptron
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
print("Perceptron on breast cancer:", cross_val_score(make_pipeline(StandardScaler(), Perceptron(random_state=0)), X, y, cv=5).mean().round(4))
Xm, ym = make_moons(1000, noise=0.2, random_state=0)
print("Perceptron on moons (non-linear):", cross_val_score(Perceptron(random_state=0), Xm, ym, cv=5).mean().round(4))
print("MLP with one hidden layer on moons:", cross_val_score(MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=0), Xm, ym, cv=5).mean().round(4))
```

### Example 3: Solving XOR with a hand-built 2-layer network  ([`example_3.py`](example_3.py))

```python
import numpy as np

step = lambda z: (z > 0).astype(int)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
W1 = np.array([[1, 1], [1, 1]]); b1 = np.array([-0.5, -1.5])   # hidden neurons: OR and AND
W2 = np.array([1, -2]); b2 = -0.5                              # output: OR and not AND = XOR
hidden = step(X @ W1 + b1)
out = step(hidden @ W2 + b2)
for x, h, o in zip(X, hidden, out):
    print(f"input {x} -> hidden (OR, AND) = {h} -> XOR = {o}")
```

## Practice

1. Train the perceptron on NAND, then build XOR from NAND gates.
2. Plot the perceptron's decision line for AND.
3. Count how many epochs the perceptron needs to converge on linearly separable blobs.

---

[⬅ Day 080](../Day-080-Online-and-Incremental-Learning/README.md) · [🏠 Home](../README.md) · [Day 082 ➡](../Day-082-Neural-Networks-Layers-Activations-and-the-Forward-Pass/README.md)
