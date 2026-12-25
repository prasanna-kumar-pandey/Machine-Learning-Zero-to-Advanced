# Day 085 · Regularization in Deep Learning

_Deep Learning_

## Fighting overfitting in neural networks
| Technique | How it works |
|-----------|--------------|
| **Weight decay (L2)** | penalises large weights (`weight_decay` in AdamW) |
| **Dropout** | randomly zeroes neurons during training (p = 0.1–0.5), creating an implicit ensemble. Turn it off at inference with `model.eval()` |
| **Batch normalisation** | normalises each layer's inputs: faster, more stable training, plus some regularisation |
| Layer normalisation | the same idea per sample; used in transformers and RNNs |
| **Early stopping** | stop when the validation loss stops improving and keep the best weights |
| **Data augmentation** | more varied training data |
| Label smoothing | targets like 0.9/0.1 instead of 1/0 |
| Smaller model / fewer epochs | less capacity to memorise |
| Gradient clipping | prevents exploding gradients (essential for RNNs) |

**Always** switch between `model.train()` and `model.eval()`, because dropout and batchnorm behave differently in each mode.

## Examples

### Example 1: Dropout and weight decay against overfitting  ([`example_1.py`](example_1.py))

```python
import numpy as np
import torch
import torch.nn as nn

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(-3, 3, 30)); y = np.sin(x) + rng.normal(0, 0.3, 30)      # only 30 noisy points
x_grid = np.linspace(-3, 3, 300)
X, Y, XG, YG = [torch.tensor(a, dtype=torch.float32).unsqueeze(1) for a in (x, y, x_grid, np.sin(x_grid))]

def run(dropout, weight_decay):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(1, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=weight_decay)
    for _ in range(3000):
        net.train(); opt.zero_grad(); nn.functional.mse_loss(net(X), Y).backward(); opt.step()
    net.eval()                                         # turns dropout OFF for evaluation
    with torch.no_grad():
        return nn.functional.mse_loss(net(X), Y).item(), nn.functional.mse_loss(net(XG), YG).item()

for d, wd in [(0.0, 0.0), (0.3, 0.0), (0.0, 1e-2), (0.3, 1e-2)]:
    tr, te = run(d, wd)
    print(f"dropout={d} weight_decay={wd:<5} train MSE={tr:.4f}  error vs the true curve={te:.4f}")
print("Without regularisation the net memorises the noise (tiny train error, big true error).")
```

### Example 2: Early stopping that keeps the best weights  ([`example_2.py`](example_2.py))

```python
import copy
import torch
import torch.nn as nn
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

X, y = make_regression(n_samples=400, n_features=20, noise=25, random_state=0)
y = (y - y.mean()) / y.std()
X_tr, X_val, y_tr, y_val = [torch.tensor(a, dtype=torch.float32) for a in train_test_split(X, y, random_state=0)]
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
best, best_state, patience, wait = float("inf"), None, 20, 0
for epoch in range(1, 1001):
    net.train(); opt.zero_grad(); nn.functional.mse_loss(net(X_tr).squeeze(1), y_tr).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        val = nn.functional.mse_loss(net(X_val).squeeze(1), y_val).item()
    if val < best - 1e-4:
        best, best_state, wait = val, copy.deepcopy(net.state_dict()), 0
    else:
        wait += 1
        if wait >= patience:
            print(f"early stop at epoch {epoch}; the best validation MSE was {best:.4f}")
            break
net.load_state_dict(best_state)
```

### Example 3: Batch normalisation speeds up training  ([`example_3.py`](example_3.py))

```python
import torch
import torch.nn as nn
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y)          # deliberately NOT scaled
def make(bn):
    layers = []
    for i, o in [(64, 128), (128, 128), (128, 128)]:
        layers += [nn.Linear(i, o)] + ([nn.BatchNorm1d(o)] if bn else []) + [nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(128, 10))
for bn in [False, True]:
    torch.manual_seed(0); net = make(bn); opt = torch.optim.SGD(net.parameters(), lr=0.05)
    for epoch in range(1, 6):
        net.train()
        for idx in torch.randperm(len(X)).split(64):
            opt.zero_grad(); nn.functional.cross_entropy(net(X[idx]), y[idx]).backward(); opt.step()
        if epoch in (2, 5):
            net.eval(); acc = (net(X).argmax(1) == y).float().mean().item()
            print(f"BatchNorm={bn!s:<5} epoch {epoch:>2}: accuracy={acc:.3f}")
```

## Practice

1. Implement dropout from scratch, including the 1/(1 − p) scaling.
2. Add label smoothing (`CrossEntropyLoss(label_smoothing=0.1)`) and compare.
3. Show that forgetting `model.eval()` gives different predictions every time.

---

[⬅ Day 084](../Day-084-Loss-Functions-and-Optimizers-for-Neural-Networks/README.md) · [🏠 Home](../README.md) · [Day 086 ➡](../Day-086-PyTorch-Fundamentals-Tensors-and-Autograd/README.md)
