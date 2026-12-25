# Day 089 · Recurrent Neural Networks and LSTMs for Sequences — A GRU for sequence classification
# Run: python example_3.py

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
