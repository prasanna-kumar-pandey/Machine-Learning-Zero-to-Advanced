# Day 087 · PyTorch: Building and Training a Neural Network — A custom Dataset, regression, and saving and loading
# Run: python example_2.py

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
