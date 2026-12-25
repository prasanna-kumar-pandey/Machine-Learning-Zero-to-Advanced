# Day 093 · Generative Models: GANs (and Diffusion, Briefly) — The diffusion idea: forward noising and learned denoising
# Run: python example_3.py

import torch
import torch.nn as nn

torch.manual_seed(0)
T = 50
betas = torch.linspace(1e-4, 0.2, T); alphas_bar = torch.cumprod(1 - betas, 0)
x0 = torch.cat([torch.randn(2000, 1) * 0.3 + 1.5, torch.randn(2000, 1) * 0.3 - 1.5])   # data: two bumps
for t in [0, 10, 25, 49]:
    xt = alphas_bar[t].sqrt() * x0 + (1 - alphas_bar[t]).sqrt() * torch.randn_like(x0)
    print(f"forward step t={t:>2}: std={xt.std():.2f}, share > 0 = {(xt > 0).float().mean():.2f}")
net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))     # predicts the noise
opt = torch.optim.Adam(net.parameters(), 2e-3)
for step in range(3000):
    t = torch.randint(0, T, (512, 1)); x = x0[torch.randint(0, len(x0), (512,))]; eps = torch.randn_like(x)
    xt = alphas_bar[t].sqrt() * x + (1 - alphas_bar[t]).sqrt() * eps
    opt.zero_grad(); nn.functional.mse_loss(net(torch.cat([xt, t / T], 1)), eps).backward(); opt.step()
x = torch.randn(2000, 1)                                       # start from pure noise and denoise step by step
with torch.no_grad():
    for t in reversed(range(T)):
        eps_hat = net(torch.cat([x, torch.full_like(x, t / T)], 1))
        x = (x - betas[t] / (1 - alphas_bar[t]).sqrt() * eps_hat) / (1 - betas[t]).sqrt()
        if t > 0:
            x += betas[t].sqrt() * torch.randn_like(x)
print(f"generated samples: share > 0 = {(x > 0).float().mean():.2f}, mean |x| = {x.abs().mean():.2f} (data: 0.50 and 1.50)")
