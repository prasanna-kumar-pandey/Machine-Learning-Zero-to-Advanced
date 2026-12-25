# Day 094 · LLMs, Prompting and Retrieval-Augmented Generation (RAG) — How a language model generates: a bigram model with temperature
# Run: python example_1.py

import numpy as np
from collections import Counter, defaultdict

text = ("the grid supplies power . the solar panel supplies power to the grid . the battery stores power . "
        "the inverter converts power . the grid needs stable power . the battery supplies the grid at night .").split()
counts = defaultdict(Counter)
for a, b in zip(text, text[1:]):
    counts[a][b] += 1
rng = np.random.default_rng(0)

def generate(start, n=12, temperature=1.0):
    out = [start]
    for _ in range(n):
        nxt = counts[out[-1]]
        words, c = list(nxt), np.array(list(nxt.values()), dtype=float)
        logits = np.log(c) / temperature
        p = np.exp(logits - logits.max()); p /= p.sum()
        out.append(rng.choice(words, p=p))
    return " ".join(out)

print("P(next | 'the'):", {w: round(c / sum(counts['the'].values()), 2) for w, c in counts["the"].most_common()})
for temp in [0.1, 1.0, 3.0]:
    print(f"temperature {temp}: {generate('the', temperature=temp)}")
