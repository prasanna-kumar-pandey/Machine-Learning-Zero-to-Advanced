# Day 070 · Association Rules and Market Basket Analysis — Support, confidence and lift by hand
# Run: python example_1.py

import itertools
from collections import Counter

baskets = [{"bread", "milk"}, {"bread", "butter", "milk"}, {"beer", "chips"}, {"bread", "butter"},
           {"milk", "chips", "beer"}, {"bread", "milk", "butter"}, {"beer", "chips", "milk"}, {"bread", "butter", "jam"}]
n = len(baskets)
support = lambda items: sum(items <= b for b in baskets) / n
for X, Y in [({"bread"}, {"butter"}), ({"beer"}, {"chips"}), ({"milk"}, {"bread"})]:
    s, c = support(X | Y), support(X | Y) / support(X)
    print(f"{set(X)} -> {set(Y)}: support={s:.2f} confidence={c:.2f} lift={c / support(Y):.2f}")
pairs = Counter(p for b in baskets for p in itertools.combinations(sorted(b), 2))
print("most common pairs:", pairs.most_common(3))
