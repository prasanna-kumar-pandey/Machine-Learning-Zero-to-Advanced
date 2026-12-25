# Day 088 · Convolutional Neural Networks (CNNs) — A CNN on digit images in PyTorch
# Run: python example_2.py

import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16.0, dtype=torch.float32).reshape(-1, 1, 8, 8)    # (N, channels, H, W)
y = torch.tensor(y)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

cnn = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),     # 16 x 8 x 8
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),        # 32 x 4 x 4
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), # 64 x 1 x 1
    nn.Flatten(), nn.Linear(64, 10))
print("parameters:", sum(p.numel() for p in cnn.parameters()))
opt = torch.optim.Adam(cnn.parameters(), lr=3e-3)
for epoch in range(1, 16):
    cnn.train()
    for idx in torch.randperm(len(X_tr)).split(64):
        opt.zero_grad(); nn.functional.cross_entropy(cnn(X_tr[idx]), y_tr[idx]).backward(); opt.step()
    if epoch % 5 == 0:
        cnn.eval()
        with torch.no_grad():
            print(f"epoch {epoch}: test accuracy = {(cnn(X_te).argmax(1) == y_te).float().mean():.4f}")
