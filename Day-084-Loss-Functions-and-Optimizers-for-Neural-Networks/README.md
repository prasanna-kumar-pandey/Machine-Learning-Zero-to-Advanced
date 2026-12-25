# Day 084 · Loss Functions and Optimizers for Neural Networks

_Deep Learning_

## Choosing the loss
| Task | Output layer | Loss |
|------|--------------|------|
| Regression | linear | **MSE** or MAE; Huber (robust) |
| Binary classification | sigmoid (1 unit) | **binary cross-entropy** (`BCEWithLogitsLoss`) |
| Multi-class | softmax (K units) | **categorical cross-entropy** (`CrossEntropyLoss`) |
| Multi-label | sigmoid (K units) | BCE for each label |
| Ranking / similarity | embeddings | contrastive or triplet loss |
| Imbalanced | | weighted cross-entropy, focal loss |

## Optimizers (recap with deep learning in mind)
| Optimizer | Notes |
|-----------|-------|
| SGD + momentum | can generalise slightly better; needs tuning and a schedule |
| **Adam / AdamW** | the default; AdamW decouples weight decay from the update |
| RMSprop | good for RNNs |
| Learning-rate schedulers | StepLR, CosineAnnealing, OneCycle, warm-up, ReduceLROnPlateau |

**The learning rate is the most important hyperparameter.** Try 1e-3 with Adam first.

## Examples

### Example 1: Loss functions compared  ([`example_1.py`](example_1.py))

```python
import numpy as np

y_true = np.array([1.0, 0.0, 1.0])
for name, p in [("confident and right", [0.95, 0.05, 0.9]), ("unsure", [0.6, 0.4, 0.55]), ("confident and wrong", [0.05, 0.95, 0.1])]:
    p = np.array(p)
    bce = -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))
    mse = np.mean((y_true - p) ** 2)
    print(f"{name:<20} BCE={bce:.3f}  MSE={mse:.3f}")
err = np.array([-3, -1, -0.2, 0.2, 1, 3, 10])
huber = np.where(np.abs(err) <= 1, 0.5 * err ** 2, np.abs(err) - 0.5)
print("errors :", err); print("MSE    :", (err ** 2).round(2)); print("MAE    :", np.abs(err)); print("Huber  :", huber.round(2), "<- less hurt by the outlier error of 10")
```

### Example 2: Comparing optimizers training the same network in PyTorch  ([`example_2.py`](example_2.py))

```python
import torch
import torch.nn as nn
from sklearn.datasets import make_moons

torch.manual_seed(0)
X, y = make_moons(1000, noise=0.2, random_state=0)
X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def train(opt_name, lr, epochs=150):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = {"SGD": torch.optim.SGD(net.parameters(), lr=lr), "SGD+momentum": torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9),
           "RMSprop": torch.optim.RMSprop(net.parameters(), lr=lr), "Adam": torch.optim.Adam(net.parameters(), lr=lr),
           "AdamW": torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)}[opt_name]
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        opt.zero_grad(); loss = loss_fn(net(X).squeeze(1), y); loss.backward(); opt.step()
    acc = ((net(X).squeeze(1) > 0).float() == y).float().mean().item()
    return loss.item(), acc

for name, lr in [("SGD", 0.1), ("SGD+momentum", 0.1), ("RMSprop", 0.01), ("Adam", 0.01), ("AdamW", 0.01)]:
    loss, acc = train(name, lr)
    print(f"{name:<13} lr={lr:<5} final loss={loss:.4f} accuracy={acc:.3f}")
```

### Example 3: Learning-rate schedules  ([`example_3.py`](example_3.py))

```python
import torch

model = torch.nn.Linear(1, 1)
schedules = {
    "StepLR(step=10, gamma=0.5)": lambda o: torch.optim.lr_scheduler.StepLR(o, 10, 0.5),
    "CosineAnnealing(T=40)": lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, 40),
    "OneCycle(max=0.1)": lambda o: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=0.1, total_steps=40),
}
for name, make in schedules.items():
    opt = torch.optim.SGD(model.parameters(), lr=0.1); sched = make(opt)
    lrs = []
    for _ in range(40):
        lrs.append(opt.param_groups[0]["lr"]); opt.step(); sched.step()
    print(f"{name:<28}", " ".join(f"{l:.3f}" for l in lrs[::5]))
```

## Practice

1. Implement focal loss and compare it with BCE on imbalanced data.
2. Run a learning-rate range test (increase the lr every batch and plot the loss).
3. Use ReduceLROnPlateau with a validation loss.

---

[⬅ Day 083](../Day-083-Backpropagation-A-Neural-Network-from-Scratch-in-NumPy/README.md) · [🏠 Home](../README.md) · [Day 085 ➡](../Day-085-Regularization-in-Deep-Learning/README.md)
