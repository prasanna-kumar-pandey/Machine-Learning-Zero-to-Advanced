# Day 095 · Saving, Loading and Versioning Models — Native formats: XGBoost JSON and PyTorch state_dict
# Run: python example_2.py

import os
import numpy as np
import torch
import xgboost as xgb
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)
booster = xgb.XGBRegressor(n_estimators=50, random_state=0).fit(X, y)
booster.save_model("xgb_model.json")
reloaded = xgb.XGBRegressor(); reloaded.load_model("xgb_model.json")
print("XGBoost JSON round trip identical:", np.allclose(booster.predict(X), reloaded.predict(X)))

net = torch.nn.Sequential(torch.nn.Linear(10, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
torch.save({"state_dict": net.state_dict(), "input_dim": 10, "version": "1.0"}, "net.pt")
ckpt = torch.load("net.pt")
net2 = torch.nn.Sequential(torch.nn.Linear(ckpt["input_dim"], 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
net2.load_state_dict(ckpt["state_dict"])
x = torch.randn(2, 10)
print("PyTorch checkpoint round trip identical:", torch.allclose(net(x), net2(x)), "| version:", ckpt["version"])
os.remove("xgb_model.json"); os.remove("net.pt")
