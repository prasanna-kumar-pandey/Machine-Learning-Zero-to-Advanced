# Day 085 · Regularization in Deep Learning — Dropout and weight decay against overfitting
# Run: python example_1.py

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
