# Day 091 · Transfer Learning and Embeddings — Semantic search with embeddings
# Run: python example_3.py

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
