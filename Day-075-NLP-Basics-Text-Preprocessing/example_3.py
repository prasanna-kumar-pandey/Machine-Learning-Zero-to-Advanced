# Day 075 · NLP Basics: Text Preprocessing — Tokenisation levels: words, n-grams, characters and subwords
# Run: python example_3.py

import re
from collections import Counter

text = "machine learning makes machines learn from data"
words = text.split()
print("word tokens:", words)
print("bigrams    :", list(zip(words, words[1:]))[:4])
print("char 3-grams of 'learning':", [text[11 + i: 14 + i] for i in range(6)])

corpus = ["low", "lower", "lowest", "newer", "wider", "new"] * 5
vocab = Counter(" ".join(w) + " </w>" for w in corpus)
for step in range(5):                                         # byte-pair encoding: merge the most frequent pair
    pairs = Counter()
    for word, freq in vocab.items():
        sym = word.split()
        for a, b in zip(sym, sym[1:]):
            pairs[(a, b)] += freq
    best = max(pairs, key=pairs.get)
    vocab = Counter({re.sub(rf"(?<!\S){re.escape(best[0])} {re.escape(best[1])}(?!\S)", "".join(best), w): f for w, f in vocab.items()})
    print(f"BPE merge {step + 1}: {best} -> {''.join(best)}")
print("subword vocabulary:", sorted({s for w in vocab for s in w.split()}))
