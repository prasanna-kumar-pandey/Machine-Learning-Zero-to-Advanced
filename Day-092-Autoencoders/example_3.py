# Day 092 · Autoencoders — Anomaly detection in machine vibration signals
# Run: python example_3.py

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0); rng = np.random.default_rng(0)
t = np.linspace(0, 1, 64)
def healthy(n): return np.array([np.sin(2 * np.pi * 50 * t * rng.uniform(0.98, 1.02)) + rng.normal(0, 0.1, 64) for _ in range(n)])
def faulty(n): return np.array([np.sin(2 * np.pi * 50 * t) + 0.6 * np.sin(2 * np.pi * 160 * t) + rng.normal(0, 0.1, 64) for _ in range(n)])   # bearing-fault harmonic
X_train = torch.tensor(healthy(800), dtype=torch.float32)
ae = nn.Sequential(nn.Linear(64, 16), nn.Tanh(), nn.Linear(16, 4), nn.Tanh(), nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 64))
opt = torch.optim.Adam(ae.parameters(), lr=3e-3)
for epoch in range(300):
    for idx in torch.randperm(800).split(64):
        opt.zero_grad(); nn.functional.mse_loss(ae(X_train[idx]), X_train[idx]).backward(); opt.step()
err = lambda X: ((ae(torch.tensor(X, dtype=torch.float32)) - torch.tensor(X, dtype=torch.float32)) ** 2).mean(1).detach().numpy()
threshold = np.percentile(err(healthy(200)), 99)
h_err, f_err = err(healthy(100)), err(faulty(100))
print(f"threshold (99th percentile of healthy error) = {threshold:.4f}")
print(f"healthy flagged as faulty: {(h_err > threshold).mean():.0%} | faulty detected: {(f_err > threshold).mean():.0%}")
