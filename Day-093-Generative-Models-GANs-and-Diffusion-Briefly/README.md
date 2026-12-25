# Day 093 · Generative Models: GANs (and Diffusion, Briefly)

_Deep Learning_

## Generative Adversarial Networks (2014)
Two networks play a game:
- The **generator G** turns random noise z into fake samples, trying to fool D.
- The **discriminator D** tells real from fake.
- `min_G max_D E[log D(x)] + E[log(1 − D(G(z)))]`

They improve together until the fakes become realistic.

## Training tips
GANs are notoriously unstable: **mode collapse** (G produces only a few kinds of sample) and oscillation. The fixes include Wasserstein GAN, spectral normalisation, balanced learning rates and label smoothing.

## The generative family
| Model | Idea |
|-------|------|
| VAE | probabilistic autoencoder |
| **GAN** | adversarial game (StyleGAN faces) |
| **Diffusion models** | learn to **remove noise** step by step (Stable Diffusion, DALL·E 3) |
| Autoregressive | predict the next token (GPT, Claude) |
| Normalizing flows | invertible transforms |

Uses: image generation, data augmentation, **synthetic data** for rare events (fault data!), super-resolution.

## Examples

### Example 1: A GAN learns a 1D distribution  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: A GAN for synthetic 2D sensor data, compared with the real data  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: The diffusion idea: forward noising and learned denoising  ([`example_3.py`](example_3.py))

```python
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
```

## Practice

1. Train a GAN to generate 8×8 digit images.
2. Use synthetic fault data from a GAN to augment an imbalanced classifier and measure the change.
3. Read about DDPM and explain how the denoising loop above relates to it.

---

[⬅ Day 092](../Day-092-Autoencoders/README.md) · [🏠 Home](../README.md) · [Day 094 ➡](../Day-094-LLMs-Prompting-and-Retrieval-Augmented-Generation-RAG/README.md)
