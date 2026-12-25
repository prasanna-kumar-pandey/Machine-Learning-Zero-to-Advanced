# Day 087 · PyTorch: Building and Training a Neural Network

_Deep Learning_

## The standard building blocks
```python
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 10))
    def forward(self, x):
        return self.layers(x)
```
## Data
- `Dataset`: implements `__len__` and `__getitem__`. `TensorDataset` is a quick version for tensors.
- `DataLoader(ds, batch_size=64, shuffle=True)` gives you batches.

## The training loop (memorise this!)
```python
for epoch in range(E):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        ...  # validation
```
## Saving and loading
`torch.save(model.state_dict(), "model.pt")`, then `model.load_state_dict(torch.load("model.pt"))`.

Higher-level wrappers: PyTorch Lightning and `skorch` (sklearn-style).

## Examples

### Example 1: A complete classification pipeline on digits  ([`example_1.py`](example_1.py))

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
sc = StandardScaler().fit(X_tr)
to_ds = lambda X, y: TensorDataset(torch.tensor(sc.transform(X), dtype=torch.float32), torch.tensor(y))
train_dl = DataLoader(to_ds(X_tr, y_tr), batch_size=64, shuffle=True)
test_dl = DataLoader(to_ds(X_te, y_te), batch_size=256)

class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
    def forward(self, x):
        return self.net(x)

model, loss_fn = DigitNet(), nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(1, 21):
    model.train(); total = 0
    for xb, yb in train_dl:
        opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step(); total += loss.item() * len(xb)
    if epoch % 5 == 0:
        model.eval(); correct = 0
        with torch.no_grad():
            for xb, yb in test_dl:
                correct += (model(xb).argmax(1) == yb).sum().item()
        print(f"epoch {epoch}: train loss={total / len(train_dl.dataset):.4f} test accuracy={correct / len(test_dl.dataset):.4f}")
```

### Example 2: A custom Dataset, regression, and saving and loading  ([`example_2.py`](example_2.py))

```python
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class LoadDataset(Dataset):
    """Hourly electricity load: features = (hour sin, hour cos, temperature, weekday) -> load."""
    def __init__(self, n=3000, seed=0):
        rng = np.random.default_rng(seed)
        h = rng.integers(0, 24, n); temp = rng.normal(30, 5, n); wd = rng.integers(0, 2, n)
        self.X = np.column_stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), (temp - 30) / 5, wd]).astype(np.float32)
        self.y = (300 + 60 * np.sin(2 * np.pi * (h - 7) / 24) + 4 * temp + 25 * wd + rng.normal(0, 8, n)).astype(np.float32) / 100
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return torch.from_numpy(self.X[i]), torch.tensor(self.y[i])

torch.manual_seed(0)
ds = LoadDataset(); train, val = torch.utils.data.random_split(ds, [2500, 500])
model = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for epoch in range(30):
    for xb, yb in DataLoader(train, batch_size=64, shuffle=True):
        opt.zero_grad(); nn.functional.mse_loss(model(xb).squeeze(1), yb).backward(); opt.step()
with torch.no_grad():
    Xv = torch.stack([v[0] for v in val]); yv = torch.stack([v[1] for v in val])
    mae = (model(Xv).squeeze(1) - yv).abs().mean().item() * 100
print(f"validation MAE = {mae:.2f} MW")
torch.save(model.state_dict(), "load_model.pt")
clone = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
clone.load_state_dict(torch.load("load_model.pt"))
print("reloaded model gives the same predictions:", torch.allclose(clone(Xv), model(Xv)))
os.remove("load_model.pt")
```

### Example 3: A reusable training function with a history  ([`example_3.py`](example_3.py))

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def fit(model, train_dl, val_dl, loss_fn, epochs=30, lr=1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = []
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = sum(loss_fn(model(xb), yb).item() * len(xb) for xb, yb in val_dl) / len(val_dl.dataset)
            va = sum(((model(xb) > 0).float() == yb).sum().item() for xb, yb in val_dl) / len(val_dl.dataset)
        history.append((vl, va))
    return history

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_va, y_tr, y_va = train_test_split(StandardScaler().fit_transform(X), y, random_state=0)
mk = lambda X, y: TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32).unsqueeze(1))
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(30, 32), nn.ReLU(), nn.Linear(32, 1))
h = fit(model, DataLoader(mk(X_tr, y_tr), 32, shuffle=True), DataLoader(mk(X_va, y_va), 256), nn.BCEWithLogitsLoss())
for e in [0, 9, 19, 29]:
    print(f"epoch {e + 1:>2}: val loss={h[e][0]:.4f} val accuracy={h[e][1]:.4f}")
```

## Practice

1. Add early stopping and a learning-rate scheduler to `fit()`.
2. Train on a GPU in Google Colab and compare the speed.
3. Wrap the model in `skorch.NeuralNetClassifier` and run GridSearchCV over it.

---

[⬅ Day 086](../Day-086-PyTorch-Fundamentals-Tensors-and-Autograd/README.md) · [🏠 Home](../README.md) · [Day 088 ➡](../Day-088-Convolutional-Neural-Networks-CNNs/README.md)
