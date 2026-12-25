# Day 090 · Attention and Transformers — A tiny Transformer encoder classifier in PyTorch
# Run: python example_2.py

import torch
import torch.nn as nn

torch.manual_seed(0)
VOCAB, L = 20, 12
def make(n):
    """Label = 1 if token 7 appears BEFORE token 3 anywhere in the sequence (needs order and long-range context)."""
    X = torch.randint(0, VOCAB, (n, L)); y = torch.zeros(n)
    for i in range(n):
        s = X[i].tolist()
        if 7 in s and 3 in s:
            y[i] = float(s.index(7) < s.index(3))
    return X, y
X_tr, y_tr = make(4000); X_te, y_te = make(1000)

class TinyTransformer(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d); self.pos = nn.Parameter(torch.randn(1, L, d) * 0.1)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=64, batch_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d, 1)
    def forward(self, x):
        h = self.encoder(self.emb(x) + self.pos)
        return self.head(h.mean(1)).squeeze(1)

model = TinyTransformer(); opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
print("parameters:", sum(p.numel() for p in model.parameters()))
for epoch in range(1, 16):
    model.train()
    for idx in torch.randperm(len(X_tr)).split(128):
        opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(model(X_tr[idx]), y_tr[idx]).backward(); opt.step()
    if epoch % 5 == 0:
        model.eval()
        with torch.no_grad():
            print(f"epoch {epoch}: test accuracy = {((model(X_te) > 0).float() == y_te).float().mean():.4f} (majority baseline {1 - y_te.mean():.3f})")
