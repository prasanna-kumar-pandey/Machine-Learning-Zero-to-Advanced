# Day 092 · Autoencoders

_Deep Learning_

## Learning to compress
An autoencoder learns to **reconstruct its input** through a narrow **bottleneck**:
`x → encoder → z (the latent code, small) → decoder → x̂`, with the loss `||x − x̂||²`.

Because the bottleneck forces it to keep only the essential information, it's like a **non-linear PCA**.

## Variants and uses
| Type | Use |
|------|-----|
| Undercomplete AE | dimensionality reduction, visualisation |
| **Denoising AE** | input = a noisy x, target = the clean x; learns to remove noise |
| **Anomaly detection** | train on normal data only; a **high reconstruction error** means an anomaly |
| Sparse AE | sparse, interpretable features |
| **Variational AE (VAE)** | a probabilistic latent space, so you can **generate** new samples |

Uses in industry: predictive maintenance (vibration and current signatures), fraud, image denoising, compression.

## Examples

### Example 1: An autoencoder compressing digits to 2D  ([`example_1.py`](example_1.py))

```python
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16.0, dtype=torch.float32)
encoder = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))
decoder = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 64), nn.Sigmoid())
ae = nn.Sequential(encoder, decoder)
opt = torch.optim.Adam(ae.parameters(), lr=3e-3)
for epoch in range(1, 301):
    for idx in torch.randperm(len(X)).split(128):
        opt.zero_grad(); loss = nn.functional.mse_loss(ae(X[idx]), X[idx]); loss.backward(); opt.step()
    if epoch % 100 == 0:
        print(f"epoch {epoch}: reconstruction MSE = {nn.functional.mse_loss(ae(X), X).item():.4f}")
with torch.no_grad():
    Z = encoder(X).numpy()
print("how well the 2D latent codes separate the digits (KNN accuracy):", cross_val_score(KNeighborsClassifier(5), Z, y, cv=5).mean().round(3))
```

### Example 2: A denoising autoencoder  ([`example_2.py`](example_2.py))

```python
import torch
import torch.nn as nn
from sklearn.datasets import load_digits

torch.manual_seed(0)
X = torch.tensor(load_digits().data / 16.0, dtype=torch.float32)
dae = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 64), nn.Sigmoid())
opt = torch.optim.Adam(dae.parameters(), lr=2e-3)
for epoch in range(150):
    for idx in torch.randperm(len(X)).split(128):
        noisy = (X[idx] + 0.3 * torch.randn_like(X[idx])).clamp(0, 1)
        opt.zero_grad(); nn.functional.mse_loss(dae(noisy), X[idx]).backward(); opt.step()
test_noisy = (X[:200] + 0.3 * torch.randn(200, 64)).clamp(0, 1)
with torch.no_grad():
    clean = dae(test_noisy)
print(f"MSE noisy vs clean   : {nn.functional.mse_loss(test_noisy, X[:200]):.4f}")
print(f"MSE denoised vs clean: {nn.functional.mse_loss(clean, X[:200]):.4f}")
art = lambda v: "\n".join("".join(" .:-=+*#%@"[int(p * 9)] for p in row) for row in v.reshape(8, 8).tolist())
print("noisy:\n" + art(test_noisy[0]) + "\ndenoised:\n" + art(clean[0]))
```

### Example 3: Anomaly detection in machine vibration signals  ([`example_3.py`](example_3.py))

```python
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0); rng = np.random.default_rng(0)
t = np.linspace(0, 1, 64)
def healthy(n): return np.array([np.sin(2 * np.pi * 50 * t * rng.uniform(0.98, 1.02)) + rng.normal(0, 0.1, 64) for _ in range(n)])
def faulty(n): return np.array([np.sin(2 * np.pi * 50 * t) + 0.6 * np.sin(2 * np.pi * 160 * t) + rng.normal(0, 0.1, 64) for _ in range(n)])   # bearing-fault harmonic
X_train = torch.tensor(healthy(800), dtype=torch.float32)
ae = nn.Sequential(nn.Linear(64, 16), nn.Tanh(), nn.Linear(16, 4), nn.Tanh(), nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 64))
opt = torch.optim.Adam(ae.parameters(), lr=3e-3)
for epoch in range(300):
    for idx in torch.randperm(800).split(64):
        opt.zero_grad(); nn.functional.mse_loss(ae(X_train[idx]), X_train[idx]).backward(); opt.step()
err = lambda X: ((ae(torch.tensor(X, dtype=torch.float32)) - torch.tensor(X, dtype=torch.float32)) ** 2).mean(1).detach().numpy()
threshold = np.percentile(err(healthy(200)), 99)
h_err, f_err = err(healthy(100)), err(faulty(100))
print(f"threshold (99th percentile of healthy error) = {threshold:.4f}")
print(f"healthy flagged as faulty: {(h_err > threshold).mean():.0%} | faulty detected: {(f_err > threshold).mean():.0%}")
```

## Practice

1. Build a VAE (with the reparameterisation trick) and generate new digit images.
2. Compare the 2D latent codes of an autoencoder with PCA.
3. Detect anomalous electricity consumption profiles with an autoencoder.

---

[⬅ Day 091](../Day-091-Transfer-Learning-and-Embeddings/README.md) · [🏠 Home](../README.md) · [Day 093 ➡](../Day-093-Generative-Models-GANs-and-Diffusion-Briefly/README.md)
