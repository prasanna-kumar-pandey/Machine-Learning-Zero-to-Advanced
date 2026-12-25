# Day 089 · Recurrent Neural Networks and LSTMs for Sequences

_Deep Learning_

## Sequences need memory
Text, speech, time series and sensor streams are sequences, where order matters. An **RNN** keeps a **hidden state** that carries information from one step to the next:
```
hₜ = tanh(W_x xₜ + W_h hₜ₋₁ + b)
```
## Problems
Vanishing and exploding gradients over long sequences make it hard to remember things from far back.

## LSTM and GRU
- **LSTM**: a cell state with **gates** (forget, input, output) that decide what to keep, which gives it long-term memory.
- **GRU**: a simpler LSTM with 2 gates. Often just as good, and faster.

## Shapes in PyTorch
- Input: `(batch, seq_len, features)` with `batch_first=True`.
- Output: the hidden state at every step, plus the final (h, c).

## Uses
Time series forecasting, sentiment analysis, language models (before transformers), speech, anomaly detection in sensor data.

Today **transformers** dominate NLP, but LSTMs and GRUs are still strong for small time-series problems.

## Examples

### Example 1: An RNN cell from scratch  ([`example_1.py`](example_1.py))

```python
import numpy as np

rng = np.random.default_rng(0)
seq = rng.normal(size=(6, 3))                  # 6 time steps, 3 features
Wx, Wh, b = rng.normal(0, 0.5, (3, 4)), rng.normal(0, 0.5, (4, 4)), np.zeros(4)
h = np.zeros(4)
for t, x in enumerate(seq):
    h = np.tanh(x @ Wx + h @ Wh + b)
    print(f"t={t}: hidden state = {h.round(3)}")
print("The final hidden state summarises the whole sequence; the same weights are reused at every step.")
```

### Example 2: LSTM forecasting of a sine-wave load signal  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: A GRU for sequence classification  ([`example_3.py`](example_3.py))

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
def make(n):
    """Sequences of length 30: class 1 contains a spike pattern somewhere, class 0 doesn't (fault detection)."""
    X = torch.randn(n, 30, 1) * 0.3; y = torch.randint(0, 2, (n,))
    for i in torch.nonzero(y).flatten():
        p = torch.randint(0, 27, (1,)).item(); X[i, p:p + 3, 0] += torch.tensor([2.0, -2.0, 2.0])
    return X, y.float()
X_tr, y_tr = make(2000); X_te, y_te = make(500)

class GRUClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 32, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(64, 1)
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out.max(dim=1).values).squeeze(1)     # max-pool over time

model = GRUClassifier(); opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for epoch in range(1, 9):
    model.train()
    for idx in torch.randperm(len(X_tr)).split(64):
        opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(model(X_tr[idx]), y_tr[idx]).backward(); opt.step()
    if epoch % 4 == 0:
        model.eval()
        with torch.no_grad():
            print(f"epoch {epoch}: test accuracy = {((model(X_te) > 0).float() == y_te).float().mean():.4f}")
```

## Practice

1. Forecast 24 steps ahead (multi-output) instead of 1.
2. Compare RNN, GRU and LSTM on the same task (accuracy and training time).
3. Classify sentiment with an LSTM over word embeddings (`nn.Embedding`).

---

[⬅ Day 088](../Day-088-Convolutional-Neural-Networks-CNNs/README.md) · [🏠 Home](../README.md) · [Day 090 ➡](../Day-090-Attention-and-Transformers/README.md)
