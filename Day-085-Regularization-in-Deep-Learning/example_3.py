# Day 085 · Regularization in Deep Learning — Batch normalisation speeds up training
# Run: python example_3.py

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
