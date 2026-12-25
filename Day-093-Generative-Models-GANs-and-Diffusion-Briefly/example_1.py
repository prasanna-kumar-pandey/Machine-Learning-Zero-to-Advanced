# Day 093 · Generative Models: GANs (and Diffusion, Briefly) — A GAN learns a 1D distribution
# Run: python example_1.py

import torch
import torch.nn as nn

torch.manual_seed(0)
real_sampler = lambda n: torch.cat([torch.randn(n // 2, 1) * 0.5 + 2, torch.randn(n - n // 2, 1) * 0.5 - 2])   # two bumps
G = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
D = nn.Sequential(nn.Linear(1, 32), nn.LeakyReLU(0.2), nn.Linear(32, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1))
opt_g, opt_d = torch.optim.Adam(G.parameters(), 1e-3, betas=(0.5, 0.999)), torch.optim.Adam(D.parameters(), 1e-3, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
for step in range(1, 3001):
    real, fake = real_sampler(128), G(torch.randn(128, 4))
    opt_d.zero_grad()
    d_loss = bce(D(real), torch.full((128, 1), 0.9)) + bce(D(fake.detach()), torch.zeros(128, 1))   # label smoothing
    d_loss.backward(); opt_d.step()
    opt_g.zero_grad(); g_loss = bce(D(fake), torch.ones(128, 1)); g_loss.backward(); opt_g.step()
    if step % 1000 == 0:
        with torch.no_grad():
            s = G(torch.randn(2000, 4)).squeeze()
        print(f"step {step}: D loss={d_loss.item():.3f} G loss={g_loss.item():.3f} | fake share > 0: {(s > 0).float().mean():.2f}, "
              f"mean |x|={s.abs().mean():.2f} (real: 0.50 and 2.00)")
