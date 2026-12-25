# Day 090 · Attention and Transformers

_Deep Learning_

## Attention: "focus on what matters"
For each token, compute a weighted mix of **all the other tokens**, with the weights learned from their similarity:
```
Attention(Q, K, V) = softmax(Q Kᵀ / √d) V
```
- **Q (query)**: what I'm looking for. **K (key)**: what each token offers. **V (value)**: the content to mix.
- **Self-attention**: Q, K and V all come from the same sequence.
- **Multi-head**: several attention patterns run in parallel (syntax, coreference, ...).
- **Masking**: decoders can't look at future tokens (causal mask).

## The Transformer ("Attention Is All You Need", 2017)
`embeddings + positional encoding → [multi-head attention → add & norm → feed-forward → add & norm] × N`
- Processes sequences **in parallel**, unlike RNNs.
- Captures long-range dependencies directly.
- **Encoder-only** (BERT): understanding. **Decoder-only** (GPT, Claude, Llama): generation. **Encoder-decoder** (T5): translation.
- Vision Transformers (ViT) treat image patches as tokens.

## Examples

### Example 1: Scaled dot-product attention from scratch  ([`example_1.py`](example_1.py))

```python
import numpy as np

def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True)); return e / e.sum(axis=axis, keepdims=True)

tokens = ["the", "transformer", "is", "hot", "it", "trips"]
rng = np.random.default_rng(0)
d = 8
E = rng.normal(size=(len(tokens), d))
E[4] = E[1] + rng.normal(0, 0.1, d)                          # make "it" similar to "transformer"
Wq, Wk, Wv = (np.eye(d) + rng.normal(0, 0.05, (d, d)) for _ in range(3))
Q, K, V = E @ Wq, E @ Wk, E @ Wv
weights = softmax(Q @ K.T / np.sqrt(d))
out = weights @ V
print("attention weights (row = query token):")
print("            " + " ".join(f"{t[:6]:>7}" for t in tokens))
for t, row in zip(tokens, weights):
    print(f"{t:<11} " + " ".join(f"{w:7.2f}" for w in row))
others = [j for j in range(len(tokens)) if j != 4]
print("'it' attends most to:", tokens[max(others, key=lambda j: weights[4, j])], "(not counting itself)")
mask = np.triu(np.ones((6, 6)), 1) * -1e9
print("causal (GPT-style) weights for 'is':", softmax(Q @ K.T / np.sqrt(d) + mask)[2].round(2), "<- no future tokens")
```

### Example 2: A tiny Transformer encoder classifier in PyTorch  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Positional encoding and multi-head attention shapes  ([`example_3.py`](example_3.py))

```python
import math
import torch
import torch.nn as nn

def sinusoidal_pe(L, d):
    pos = torch.arange(L).unsqueeze(1); div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = torch.zeros(L, d); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe

pe = sinusoidal_pe(50, 16)
print("positional encoding shape:", tuple(pe.shape))
print("similarity of position 10 to positions 9, 11, 30:", [round(float(pe[10] @ pe[j]), 2) for j in (9, 11, 30)], "<- nearby positions are similar")
mha = nn.MultiheadAttention(embed_dim=16, num_heads=4, batch_first=True)
x = torch.randn(2, 10, 16)
out, attn = mha(x, x, x)
print("multi-head attention output:", tuple(out.shape), "| attention weights:", tuple(attn.shape), "(averaged over heads)")
```

## Practice

1. Implement multi-head attention from scratch in NumPy (split d into h heads).
2. Visualise the attention weights of the tiny transformer for one sequence.
3. Read the original paper "Attention Is All You Need" (2017) and summarise it in 10 lines.

---

[⬅ Day 089](../Day-089-Recurrent-Neural-Networks-and-LSTMs-for-Sequences/README.md) · [🏠 Home](../README.md) · [Day 091 ➡](../Day-091-Transfer-Learning-and-Embeddings/README.md)
