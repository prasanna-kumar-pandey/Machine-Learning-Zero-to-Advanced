# Day 091 · Transfer Learning and Embeddings — Fine-tuning with discriminative learning rates
# Run: python example_2.py

import torch
import torch.nn as nn

backbone = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
head = nn.Linear(64, 5)
model = nn.Sequential(backbone, head)
opt = torch.optim.AdamW([
    {"params": backbone[0].parameters(), "lr": 1e-5},     # early layers: general features, barely change them
    {"params": backbone[2].parameters(), "lr": 1e-4},
    {"params": head.parameters(), "lr": 1e-3},            # the new head learns fastest
])
for g in opt.param_groups:
    print("param group lr:", g["lr"], "| tensors:", len(g["params"]))
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable parameters:", trainable)
print("Typical recipe: 1) train the head with the body frozen, 2) unfreeze, 3) fine-tune everything with a 10-100x smaller lr")
