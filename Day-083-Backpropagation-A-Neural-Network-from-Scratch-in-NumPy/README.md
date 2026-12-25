# Day 083 · Backpropagation: A Neural Network from Scratch in NumPy

_Deep Learning_

## Training = forward pass → loss → backward pass → update
**Backpropagation** applies the **chain rule** layer by layer, from the output back to the input, to get `∂L/∂W` for every weight. It does this efficiently by reusing the intermediate results.

## For a 2-layer network with softmax and cross-entropy
```
Forward:  Z1 = XW1 + b1, A1 = ReLU(Z1), Z2 = A1W2 + b2, P = softmax(Z2)
Backward: dZ2 = (P − Y)/n
          dW2 = A1ᵀ dZ2,   db2 = Σ dZ2
          dA1 = dZ2 W2ᵀ
          dZ1 = dA1 ⊙ (Z1 > 0)
          dW1 = Xᵀ dZ1,    db1 = Σ dZ1
Update:   W -= lr · dW
```
## Weight initialisation matters
- **Xavier/Glorot** for tanh/sigmoid.
- **He** (`√(2/n_in)`) for ReLU.
- Zeros make every neuron the same (they never learn different things), and huge values make the network explode.

Use **gradient checking** (comparing with numerical gradients) to verify your backprop code.

## Examples

### Example 1: A 2-layer MLP class from scratch  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

class MLPScratch:
    def __init__(self, n_in, n_hidden, n_out, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)); self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)); self.b2 = np.zeros(n_out)
    def forward(self, X):
        self.X = X; self.Z1 = X @ self.W1 + self.b1; self.A1 = np.maximum(0, self.Z1)
        Z2 = self.A1 @ self.W2 + self.b2
        E = np.exp(Z2 - Z2.max(1, keepdims=True)); self.P = E / E.sum(1, keepdims=True)
        return self.P
    def backward(self, Y, lr):
        n = len(Y)
        dZ2 = (self.P - Y) / n
        dW2, db2 = self.A1.T @ dZ2, dZ2.sum(0)
        dZ1 = (dZ2 @ self.W2.T) * (self.Z1 > 0)
        dW1, db1 = self.X.T @ dZ1, dZ1.sum(0)
        for p, g in [(self.W1, dW1), (self.b1, db1), (self.W2, dW2), (self.b2, db2)]:
            p -= lr * g

X, y = load_digits(return_X_y=True); X = X / 16.0
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
Y_tr = np.eye(10)[y_tr]
net = MLPScratch(64, 64, 10)
rng = np.random.default_rng(0)
for epoch in range(1, 41):
    for idx in np.array_split(rng.permutation(len(X_tr)), len(X_tr) // 32):     # mini-batches of 32
        net.forward(X_tr[idx]); net.backward(Y_tr[idx], lr=0.1)
    if epoch % 10 == 0:
        loss = -np.mean(np.log(net.forward(X_tr)[np.arange(len(y_tr)), y_tr] + 1e-12))
        acc = (net.forward(X_te).argmax(1) == y_te).mean()
        print(f"epoch {epoch}: train loss={loss:.4f}  test accuracy={acc:.4f}")
```

### Example 2: Gradient checking your backprop  ([`example_2.py`](example_2.py))

```python
import numpy as np

rng = np.random.default_rng(1)
X = rng.normal(size=(5, 3)); Y = np.eye(2)[rng.integers(0, 2, 5)]
W1, W2 = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))

def loss(W1, W2):
    Z1 = X @ W1; A1 = np.tanh(Z1); Z2 = A1 @ W2
    P = np.exp(Z2) / np.exp(Z2).sum(1, keepdims=True)
    return -np.mean(np.sum(Y * np.log(P), 1)), (Z1, A1, P)

L, (Z1, A1, P) = loss(W1, W2)
dZ2 = (P - Y) / len(X); dW2 = A1.T @ dZ2
dW1 = X.T @ ((dZ2 @ W2.T) * (1 - A1 ** 2))                     # tanh' = 1 − tanh²
num = np.zeros_like(W1); h = 1e-6
for i in range(W1.shape[0]):
    for j in range(W1.shape[1]):
        Wp, Wm = W1.copy(), W1.copy(); Wp[i, j] += h; Wm[i, j] -= h
        num[i, j] = (loss(Wp, W2)[0] - loss(Wm, W2)[0]) / (2 * h)
rel_err = np.linalg.norm(num - dW1) / (np.linalg.norm(num) + np.linalg.norm(dW1))
print(f"relative error between backprop and numerical gradients: {rel_err:.2e}", "✅ correct" if rel_err < 1e-6 else "❌ bug")
```

### Example 3: Why weight initialisation matters  ([`example_3.py`](example_3.py))

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 256))
for name, scale in [("too small (0.01)", lambda n: 0.01), ("too large (1.0)", lambda n: 1.0), ("He init sqrt(2/n)", lambda n: np.sqrt(2 / n))]:
    h = X
    stds = []
    for layer in range(10):
        W = rng.normal(0, scale(256), (256, 256))
        h = np.maximum(0, h @ W)
        stds.append(h.std())
    print(f"{name:<18} activation std per layer: {np.array(stds)[[0, 3, 6, 9]].round(4)}")
print("Too small -> the signal vanishes to 0. Too large -> it explodes. He init keeps it stable.")
```

## Practice

1. Add a second hidden layer to MLPScratch.
2. Add L2 weight decay to the backward pass.
3. Implement a sigmoid output with binary cross-entropy for a 2-class problem.

---

[⬅ Day 082](../Day-082-Neural-Networks-Layers-Activations-and-the-Forward-Pass/README.md) · [🏠 Home](../README.md) · [Day 084 ➡](../Day-084-Loss-Functions-and-Optimizers-for-Neural-Networks/README.md)
