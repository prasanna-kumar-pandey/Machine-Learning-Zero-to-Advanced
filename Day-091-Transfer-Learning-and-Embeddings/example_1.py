# Day 091 · Transfer Learning and Embeddings — Feature extraction: freeze a pretrained body and train a new head
# Run: python example_1.py

import copy
import torch
import torch.nn as nn

torch.manual_seed(0)
D, H = 30, 16
A = torch.randn(D, H)
hidden_physics = lambda X: torch.tanh(X @ A / 3) ** 2          # a structure shared by BOTH tasks

# Source task: lots of data (5000 samples, 10 regression targets), like ImageNet for vision
Xs = torch.randn(5000, D); Ys = hidden_physics(Xs) @ torch.randn(H, 10)
make_body = lambda: nn.Sequential(nn.Linear(D, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
body = make_body(); pre = nn.Sequential(body, nn.Linear(32, 10)); opt = torch.optim.Adam(pre.parameters(), 2e-3)
for epoch in range(60):
    for idx in torch.randperm(5000).split(128):
        opt.zero_grad(); nn.functional.mse_loss(pre(Xs[idx]), Ys[idx]).backward(); opt.step()

# Target task: a DIFFERENT classification problem with very few labels
s = hidden_physics(Xt := torch.randn(3000, D)) @ torch.randn(H)
yt = (s > s.median()).float()
for n_labels in [20, 50, 200]:
    tr, te = torch.arange(n_labels), torch.arange(1000, 3000)
    row = {}
    for mode in ["from scratch", "frozen pretrained body", "fine-tuned pretrained body"]:
        torch.manual_seed(1)
        b = make_body() if mode == "from scratch" else copy.deepcopy(body)
        for p in b.parameters():
            p.requires_grad = mode != "frozen pretrained body"
        model = nn.Sequential(b, nn.Linear(32, 1))
        o = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 1e-3)
        for _ in range(300):
            o.zero_grad(); nn.functional.binary_cross_entropy_with_logits(model(Xt[tr]).squeeze(1), yt[tr]).backward(); o.step()
        row[mode] = ((model(Xt[te]).squeeze(1) > 0).float() == yt[te]).float().mean().item()
    print(f"{n_labels:>3} labels: " + " | ".join(f"{k}={v:.3f}" for k, v in row.items()))
print("With few labels, reusing the pretrained features wins: that's why everyone starts from pretrained models.")
