# Day 091 · Transfer Learning and Embeddings

_Deep Learning_

## Don't start from scratch
Big models trained on huge datasets (ImageNet, the whole web) learn **general features**. **Transfer learning** reuses them:
1. **Feature extraction**: freeze the pretrained network and train only a new head on top. Works with little data.
2. **Fine-tuning**: unfreeze some or all layers and train with a **small** learning rate. Needs more data.

## Where to find pretrained models
| Domain | Source |
|--------|--------|
| Vision | `torchvision.models` (ResNet, EfficientNet, ViT), `timm` |
| Text | Hugging Face `transformers` (BERT, RoBERTa, DistilBERT), sentence-transformers |
| Audio | wav2vec2, Whisper |

## Embeddings everywhere
An embedding is a dense vector that represents an item (a word, sentence, image, user or product) so that **similar things are close together**. They power semantic search, recommenders, clustering and RAG.

> The examples simulate "pretraining" offline. With internet access, use `torchvision.models.resnet18(weights="DEFAULT")` or `SentenceTransformer("all-MiniLM-L6-v2")`.

## Examples

### Example 1: Feature extraction: freeze a pretrained body and train a new head  ([`example_1.py`](example_1.py))

```python
import copy
import torch
import torch.nn as nn

torch.manual_seed(0)
D, H = 30, 16
A = torch.randn(D, H)
hidden_physics = lambda X: torch.tanh(X @ A / 3) ** 2          # a structure shared by BOTH tasks

# Source task: lots of data (5000 samples, 10 regression targets), like ImageNet for vision
Xs = torch.randn(5000, D); Ys = hidden_physics(Xs) @ torch.randn(H, 10)
make_body = lambda: nn.Sequential(nn.Linear(D, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
body = make_body(); pre = nn.Sequential(body, nn.Linear(32, 10)); opt = torch.optim.Adam(pre.parameters(), 2e-3)
for epoch in range(60):
    for idx in torch.randperm(5000).split(128):
        opt.zero_grad(); nn.functional.mse_loss(pre(Xs[idx]), Ys[idx]).backward(); opt.step()

# Target task: a DIFFERENT classification problem with very few labels
s = hidden_physics(Xt := torch.randn(3000, D)) @ torch.randn(H)
yt = (s > s.median()).float()
for n_labels in [20, 50, 200]:
    tr, te = torch.arange(n_labels), torch.arange(1000, 3000)
    row = {}
    for mode in ["from scratch", "frozen pretrained body", "fine-tuned pretrained body"]:
        torch.manual_seed(1)
        b = make_body() if mode == "from scratch" else copy.deepcopy(body)
        for p in b.parameters():
            p.requires_grad = mode != "frozen pretrained body"
        model = nn.Sequential(b, nn.Linear(32, 1))
        o = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 1e-3)
        for _ in range(300):
            o.zero_grad(); nn.functional.binary_cross_entropy_with_logits(model(Xt[tr]).squeeze(1), yt[tr]).backward(); o.step()
        row[mode] = ((model(Xt[te]).squeeze(1) > 0).float() == yt[te]).float().mean().item()
    print(f"{n_labels:>3} labels: " + " | ".join(f"{k}={v:.3f}" for k, v in row.items()))
print("With few labels, reusing the pretrained features wins: that's why everyone starts from pretrained models.")
```

### Example 2: Fine-tuning with discriminative learning rates  ([`example_2.py`](example_2.py))

```python
import torch
import torch.nn as nn

backbone = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
head = nn.Linear(64, 5)
model = nn.Sequential(backbone, head)
opt = torch.optim.AdamW([
    {"params": backbone[0].parameters(), "lr": 1e-5},     # early layers: general features, barely change them
    {"params": backbone[2].parameters(), "lr": 1e-4},
    {"params": head.parameters(), "lr": 1e-3},            # the new head learns fastest
])
for g in opt.param_groups:
    print("param group lr:", g["lr"], "| tensors:", len(g["params"]))
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable parameters:", trainable)
print("Typical recipe: 1) train the head with the body frozen, 2) unfreeze, 3) fine-tune everything with a 10-100x smaller lr")
```

### Example 3: Semantic search with embeddings  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

docs = ["How to reset the circuit breaker after a trip", "Steps to apply for a new electricity connection",
        "Why is my electricity bill so high this month", "Solar panel net metering application process",
        "Transformer oil temperature alarm troubleshooting", "Pay your electricity bill online with UPI"]
query = "my power bill is too expensive"
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    D, q = model.encode(docs, normalize_embeddings=True), model.encode([query], normalize_embeddings=True)[0]
    print("using sentence-transformers")
except Exception:
    vec = TfidfVectorizer().fit(docs + [query])
    svd = TruncatedSVD(4, random_state=0).fit(vec.transform(docs))
    emb = lambda t: (e := svd.transform(vec.transform(t))) / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    D, q = emb(docs), emb([query])[0]
    print("(offline fallback: LSA embeddings. pip install sentence-transformers for real semantic embeddings)")
for i in np.argsort(D @ q)[::-1][:3]:
    print(f"  {D[i] @ q:.3f}  {docs[i]}")
```

## Practice

1. Fine-tune `torchvision.models.resnet18` on a small image folder (cats vs dogs).
2. Build a FAQ bot with sentence-transformers embeddings and cosine similarity.
3. Compare the accuracy of feature extraction and full fine-tuning as the dataset size varies.

---

[⬅ Day 090](../Day-090-Attention-and-Transformers/README.md) · [🏠 Home](../README.md) · [Day 092 ➡](../Day-092-Autoencoders/README.md)
