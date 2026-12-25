# Day 082 · Neural Networks: Layers, Activations and the Forward Pass

_Deep Learning_

## A multi-layer perceptron (MLP)
```
h₁ = f(W₁x + b₁)       hidden layer 1
h₂ = f(W₂h₁ + b₂)      hidden layer 2
ŷ  = g(W₃h₂ + b₃)      output layer
```
**Universal approximation theorem**: one hidden layer with enough neurons can approximate any continuous function. In practice, **deeper** networks learn more efficiently.

## Activation functions
| Activation | Formula | Notes |
|------------|---------|-------|
| Sigmoid | 1/(1 + e⁻ˣ) | output layer for binary tasks; **vanishing gradients** when used in hidden layers |
| Tanh | (eˣ − e⁻ˣ)/(eˣ + e⁻ˣ) | zero-centred, but still saturates |
| **ReLU** | max(0, x) | the default for hidden layers; fast; "dying ReLU" problem |
| Leaky ReLU / ELU | small slope for x < 0 | fix dying ReLUs |
| **GELU / SiLU (Swish)** | smooth ReLU-like curves | used in transformers |
| **Softmax** | eˣⁱ/Σeˣʲ | multi-class output |
| Linear | x | regression output |

## Counting parameters
A layer with `n_in` inputs and `n_out` outputs has `n_in × n_out + n_out` parameters.

## Examples

### Example 1: The activation functions and their gradients  ([`example_1.py`](example_1.py))

```python
import numpy as np

z = np.array([-5.0, -1.0, 0.0, 1.0, 5.0])
sig = 1 / (1 + np.exp(-z))
acts = {
    "sigmoid": (sig, sig * (1 - sig)),
    "tanh": (np.tanh(z), 1 - np.tanh(z) ** 2),
    "relu": (np.maximum(0, z), (z > 0).astype(float)),
    "leaky_relu": (np.where(z > 0, z, 0.01 * z), np.where(z > 0, 1, 0.01)),
    "gelu": (0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3))), None),
}
print("z =", z)
for name, (val, grad) in acts.items():
    print(f"{name:<11} f(z)={np.round(val, 3)}", f"f'(z)={np.round(grad, 3)}" if grad is not None else "")
print("At z = ±5 the sigmoid's gradient is about 0.007: that's the vanishing-gradient problem")
```

### Example 2: A forward pass by hand and the parameter count  ([`example_2.py`](example_2.py))

```python
import numpy as np

rng = np.random.default_rng(0)
layers = [4, 16, 8, 3]                                   # iris: 4 features -> 3 classes
params = [(rng.normal(0, np.sqrt(2 / i), (i, o)), np.zeros(o)) for i, o in zip(layers, layers[1:])]
print("parameters per layer:", [W.size + b.size for W, b in params], "| total:", sum(W.size + b.size for W, b in params))

def forward(X):
    h = X
    for i, (W, b) in enumerate(params):
        z = h @ W + b
        if i < len(params) - 1:
            h = np.maximum(0, z)                          # ReLU in the hidden layers
        else:
            e = np.exp(z - z.max(1, keepdims=True)); h = e / e.sum(1, keepdims=True)   # softmax output
        print(f"  layer {i + 1}: {tuple(z.shape)}")
    return h

X = rng.normal(size=(2, 4))
probs = forward(X)
print("output probabilities (untrained):\n", probs.round(3), "\nrows sum to", probs.sum(1))
```

### Example 3: How depth and width change what a network can fit  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.neural_network import MLPRegressor

rng = np.random.default_rng(1)
X = np.linspace(-3, 3, 400).reshape(-1, 1)
y = np.sin(2 * X).ravel() + 0.3 * np.cos(7 * X).ravel()
for hidden in [(2,), (8,), (64,), (16, 16), (32, 32, 32)]:
    m = MLPRegressor(hidden_layer_sizes=hidden, activation="tanh", max_iter=5000, random_state=0).fit(X, y)
    n_params = sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_)
    print(f"hidden={str(hidden):<14} params={n_params:<5} R²={m.score(X, y):.4f}")
```

## Practice

1. Plot every activation function and its derivative between −5 and 5.
2. Count the parameters of a 784-256-128-10 MNIST network.
3. Explain why a network without non-linear activations is just one linear model.

---

[⬅ Day 081](../Day-081-The-Perceptron-The-First-Neural-Network/README.md) · [🏠 Home](../README.md) · [Day 083 ➡](../Day-083-Backpropagation-A-Neural-Network-from-Scratch-in-NumPy/README.md)
