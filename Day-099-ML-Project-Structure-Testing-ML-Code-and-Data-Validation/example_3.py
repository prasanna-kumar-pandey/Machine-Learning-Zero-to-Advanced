# Day 099 · ML Project Structure, Testing ML Code and Data Validation — A sanity check: can the network overfit one batch?
# Run: python example_3.py

import torch
import torch.nn as nn

torch.manual_seed(0)
X, y = torch.randn(16, 20), torch.randint(0, 4, (16,))
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 4))
opt = torch.optim.Adam(model.parameters(), 1e-2)
for step in range(200):
    opt.zero_grad(); loss = nn.functional.cross_entropy(model(X), y); loss.backward(); opt.step()
acc = (model(X).argmax(1) == y).float().mean().item()
print(f"after 200 steps on one batch: loss={loss.item():.4f}, accuracy={acc:.2f}")
print("✅ the pipeline can learn" if acc == 1.0 else "❌ bug: the model can't even memorise 16 samples (check labels, loss, lr...)")
