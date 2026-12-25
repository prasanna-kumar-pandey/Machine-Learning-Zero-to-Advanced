# Day 094 · LLMs, Prompting and Retrieval-Augmented Generation (RAG) — Chunking, similarity search and a tiny vector store
# Run: python example_3.py

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

class TinyVectorStore:
    def __init__(self, dim=2 ** 12):
        self.vec = HashingVectorizer(n_features=dim, alternate_sign=False, norm="l2", ngram_range=(1, 2))
        self.texts, self.meta, self.matrix = [], [], None
    def add(self, texts, meta):
        X = self.vec.transform(texts).toarray()
        self.matrix = X if self.matrix is None else np.vstack([self.matrix, X])
        self.texts += texts; self.meta += meta
    def search(self, query, k=3):
        s = self.matrix @ self.vec.transform([query]).toarray().ravel()
        return [(round(float(s[i]), 3), self.meta[i], self.texts[i][:60]) for i in np.argsort(s)[::-1][:k]]

def chunk(text, size=12, overlap=4):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), size - overlap)]

doc = ("Day 66 covers PCA which reduces dimensions by projecting data on directions of maximum variance. "
       "Day 62 covers K-Means clustering which groups points around centroids. Day 85 covers dropout and batch "
       "normalization to regularize neural networks. Day 90 explains attention and transformers used in LLMs.")
store = TinyVectorStore()
pieces = chunk(doc)
store.add(pieces, [f"chunk {i}" for i in range(len(pieces))])
print(f"{len(pieces)} chunks stored (with overlap so no sentence gets cut off completely)")
for q in ["how do transformers work", "reduce dimensions of data"]:
    print(f"\nquery: {q}")
    for hit in store.search(q, 2):
        print("  ", hit)
