# Day 076 · Text Vectorization: Bag of Words, TF-IDF and Word Embeddings — Word2Vec-style embeddings from co-occurrence with SVD
# Run: python example_3.py

import numpy as np
from collections import Counter

corpus = ("the king rules the kingdom . the queen rules the kingdom . the man works in the field . "
          "the woman works in the field . the king is a man . the queen is a woman . "
          "the prince is a young man . the princess is a young woman .").split()
vocab = sorted(set(corpus)); ix = {w: i for i, w in enumerate(vocab)}
C = np.zeros((len(vocab), len(vocab)))
for i, w in enumerate(corpus):
    for j in range(max(0, i - 2), min(len(corpus), i + 3)):
        if i != j:
            C[ix[w], ix[corpus[j]]] += 1
ppmi = np.maximum(np.log((C * C.sum()) / (C.sum(1, keepdims=True) * C.sum(0, keepdims=True)) + 1e-12), 0)   # positive PMI
U, S, _ = np.linalg.svd(ppmi)
emb = U[:, :6] * S[:6]
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
sim = lambda a, b: float(emb[ix[a]] @ emb[ix[b]])
for a, b in [("king", "queen"), ("man", "woman"), ("king", "field"), ("prince", "princess")]:
    print(f"similarity({a}, {b}) = {sim(a, b):+.2f}")
print("Words used in identical contexts get (almost) identical vectors: that's the distributional hypothesis.")
print("For real embeddings: gensim Word2Vec, or sentence-transformers (pip install sentence-transformers)")
