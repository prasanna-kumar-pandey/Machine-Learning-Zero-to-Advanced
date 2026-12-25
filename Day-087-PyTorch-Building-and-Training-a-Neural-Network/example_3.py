# Day 087 · PyTorch: Building and Training a Neural Network — A reusable training function with a history
# Run: python example_3.py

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
