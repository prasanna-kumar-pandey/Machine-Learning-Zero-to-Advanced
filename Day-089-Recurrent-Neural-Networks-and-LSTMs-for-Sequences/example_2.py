# Day 089 · Recurrent Neural Networks and LSTMs for Sequences — LSTM forecasting of a sine-wave load signal
# Run: python example_2.py

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
t = np.arange(2000)
signal = np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(2 * np.pi * t / 168) + np.random.default_rng(0).normal(0, 0.1, len(t))
W = 48
X = np.stack([signal[i:i + W] for i in range(len(signal) - W)])[:, :, None]
y = signal[W:]
X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
split = 1600

class LSTMForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, num_layers=1, batch_first=True)
        self.head = nn.Linear(32, 1)
    def forward(self, x):
        out, (h, c) = self.lstm(x)
        return self.head(out[:, -1]).squeeze(1)      # use the last time step

model = LSTMForecaster(); opt = torch.optim.Adam(model.parameters(), lr=5e-3)
for epoch in range(1, 16):
    model.train()
    for idx in torch.randperm(split).split(64):
        opt.zero_grad(); loss = nn.functional.mse_loss(model(X[idx]), y[idx]); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if epoch % 5 == 0:
        model.eval()
        with torch.no_grad():
            mae = (model(X[split:]) - y[split:]).abs().mean().item()
        print(f"epoch {epoch}: test MAE={mae:.4f} | naive (value 24h ago) MAE={(X[split:, -24, 0] - y[split:]).abs().mean():.4f}")
