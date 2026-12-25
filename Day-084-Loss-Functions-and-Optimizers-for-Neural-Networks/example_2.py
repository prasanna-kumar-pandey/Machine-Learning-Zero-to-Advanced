# Day 084 · Loss Functions and Optimizers for Neural Networks — Comparing optimizers training the same network in PyTorch
# Run: python example_2.py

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
