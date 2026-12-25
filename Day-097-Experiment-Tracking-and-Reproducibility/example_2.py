# Day 097 · Experiment Tracking and Reproducibility — Config-driven training and seeding everything
# Run: python example_2.py

import json
import random
import numpy as np
import torch

CONFIG = json.loads("""{"seed": 42, "model": {"hidden": [32, 16], "dropout": 0.1}, "train": {"lr": 0.001, "epochs": 5}}""")

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def build(cfg):
    layers, d = [], 8
    for h in cfg["model"]["hidden"]:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(cfg["model"]["dropout"])]; d = h
    return torch.nn.Sequential(*layers, torch.nn.Linear(d, 1))

results = []
for run in range(2):
    seed_everything(CONFIG["seed"])
    model = build(CONFIG)
    X = torch.randn(100, 8); y = X[:, :1] * 2
    opt = torch.optim.Adam(model.parameters(), CONFIG["train"]["lr"])
    for _ in range(CONFIG["train"]["epochs"]):
        opt.zero_grad(); loss = torch.nn.functional.mse_loss(model(X), y); loss.backward(); opt.step()
    results.append(loss.item())
print("run 1 loss:", results[0], "\nrun 2 loss:", results[1], "\nidentical:", results[0] == results[1])
