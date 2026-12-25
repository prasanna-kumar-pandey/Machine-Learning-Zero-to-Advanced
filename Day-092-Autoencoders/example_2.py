# Day 092 · Autoencoders — A denoising autoencoder
# Run: python example_2.py

import torch
import torch.nn as nn
from sklearn.datasets import load_digits

torch.manual_seed(0)
X = torch.tensor(load_digits().data / 16.0, dtype=torch.float32)
dae = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 64), nn.Sigmoid())
opt = torch.optim.Adam(dae.parameters(), lr=2e-3)
for epoch in range(150):
    for idx in torch.randperm(len(X)).split(128):
        noisy = (X[idx] + 0.3 * torch.randn_like(X[idx])).clamp(0, 1)
        opt.zero_grad(); nn.functional.mse_loss(dae(noisy), X[idx]).backward(); opt.step()
test_noisy = (X[:200] + 0.3 * torch.randn(200, 64)).clamp(0, 1)
with torch.no_grad():
    clean = dae(test_noisy)
print(f"MSE noisy vs clean   : {nn.functional.mse_loss(test_noisy, X[:200]):.4f}")
print(f"MSE denoised vs clean: {nn.functional.mse_loss(clean, X[:200]):.4f}")
art = lambda v: "\n".join("".join(" .:-=+*#%@"[int(p * 9)] for p in row) for row in v.reshape(8, 8).tolist())
print("noisy:\n" + art(test_noisy[0]) + "\ndenoised:\n" + art(clean[0]))
