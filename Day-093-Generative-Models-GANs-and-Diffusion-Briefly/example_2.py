# Day 093 · Generative Models: GANs (and Diffusion, Briefly) — A GAN for synthetic 2D sensor data, compared with the real data
# Run: python example_2.py

import torch
import torch.nn as nn

torch.manual_seed(1)
def real(n):                                   # (load %, temperature rise): a correlated relationship
    load = torch.rand(n, 1) * 100
    return torch.cat([load / 100, (0.004 * load ** 2 + torch.randn(n, 1) * 2) / 40], 1)
G = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
D = nn.Sequential(nn.Linear(2, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1))
og, od = torch.optim.Adam(G.parameters(), 5e-4, betas=(0.5, 0.999)), torch.optim.Adam(D.parameters(), 5e-4, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
for step in range(4000):
    r, f = real(256), G(torch.randn(256, 8))
    od.zero_grad(); (bce(D(r), torch.ones(256, 1)) + bce(D(f.detach()), torch.zeros(256, 1))).backward(); od.step()
    og.zero_grad(); bce(D(f), torch.ones(256, 1)).backward(); og.step()
with torch.no_grad():
    fake, true = G(torch.randn(3000, 8)), real(3000)
for name, d in [("real", true), ("synthetic", fake)]:
    print(f"{name:<9} mean={d.mean(0).numpy().round(3)} std={d.std(0).numpy().round(3)} corr={torch.corrcoef(d.T)[0, 1]:.3f}")
