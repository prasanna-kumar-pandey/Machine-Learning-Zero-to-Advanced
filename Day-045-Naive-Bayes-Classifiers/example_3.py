# Day 045 · Naive Bayes Classifiers — Why Laplace smoothing matters
# Run: python example_3.py

import numpy as np

word_counts = {"spam": {"free": 20, "win": 15, "meeting": 0}, "ham": {"free": 2, "win": 1, "meeting": 30}}
totals = {c: sum(v.values()) for c, v in word_counts.items()}
vocab = 3
message = ["free", "meeting"]
for alpha in [0, 1]:
    out = {}
    for c in word_counts:
        probs = [(word_counts[c][w] + alpha) / (totals[c] + alpha * vocab) for w in message]
        out[c] = np.prod(probs) * 0.5
    print(f"alpha={alpha}: P(spam)∝{out['spam']:.5f}  P(ham)∝{out['ham']:.5f}")
print("Without smoothing, one unseen word ('meeting' never appears in spam) makes P(spam) exactly 0.")
