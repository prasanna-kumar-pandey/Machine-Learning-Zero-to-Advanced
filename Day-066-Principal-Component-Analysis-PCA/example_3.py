# Day 066 · Principal Component Analysis (PCA) — PCA for compression and denoising images
# Run: python example_3.py

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X = load_digits().data
rng = np.random.default_rng(0)
noisy = X + rng.normal(0, 4, X.shape)
pca = PCA(n_components=0.80).fit(noisy)
denoised = pca.inverse_transform(pca.transform(noisy))
print("components kept:", pca.n_components_)
print("RMSE noisy vs clean   :", np.sqrt(((noisy - X) ** 2).mean()).round(3))
print("RMSE denoised vs clean:", np.sqrt(((denoised - X) ** 2).mean()).round(3))
art = lambda v: "\n".join("".join(" .:-=+*#%@"[int(np.clip(p, 0, 16) / 16 * 9)] for p in row) for row in v.reshape(8, 8))
for title, img in [("clean", X[0]), ("noisy", noisy[0]), ("denoised", denoised[0])]:
    print(title); print(art(img))
