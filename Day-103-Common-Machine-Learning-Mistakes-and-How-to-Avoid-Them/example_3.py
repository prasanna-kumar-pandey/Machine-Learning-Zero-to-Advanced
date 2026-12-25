# Day 103 · Common Machine Learning Mistakes (and How to Avoid Them) — Mistakes 12 and 19: forgetting eval(), and trees can't extrapolate
# Run: python example_3.py

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.Dropout(0.5), torch.nn.Linear(32, 1))
x = torch.randn(1, 4)
print("❌ train mode, same input, different outputs:", [round(net(x).item(), 3) for _ in range(3)])
net.eval()
with torch.no_grad():
    print("✅ eval mode, deterministic:", [round(net(x).item(), 3) for _ in range(3)])

X = np.arange(0, 100).reshape(-1, 1); y = 3 * X.ravel() + 10
future = np.array([[150], [200]])
print("Random Forest predictions for x = 150, 200:", RandomForestRegressor(random_state=0).fit(X, y).predict(future).round(0), "<- stuck at the training max")
print("Linear model predictions for x = 150, 200:", LinearRegression().fit(X, y).predict(future).round(0), "<- the true values are 460 and 610")
