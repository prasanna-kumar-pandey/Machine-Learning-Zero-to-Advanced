# Day 092 · Autoencoders — An autoencoder compressing digits to 2D
# Run: python example_1.py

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
