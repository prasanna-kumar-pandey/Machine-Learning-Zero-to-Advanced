# Day 085 · Regularization in Deep Learning — Early stopping that keeps the best weights
# Run: python example_2.py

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
