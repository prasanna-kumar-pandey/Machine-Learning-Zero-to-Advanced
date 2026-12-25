# Day 070 · Association Rules and Market Basket Analysis — The Apriori algorithm from scratch
# Run: python example_2.py

from itertools import combinations

baskets = [set(b) for b in [["bread", "milk"], ["bread", "butter", "milk"], ["beer", "chips"], ["bread", "butter"],
                            ["milk", "chips", "beer"], ["bread", "milk", "butter"], ["beer", "chips", "milk"],
                            ["bread", "butter", "jam"], ["bread", "milk", "butter", "jam"]]]
MIN_SUP = 0.3
sup = lambda s: sum(s <= b for b in baskets) / len(baskets)
items = sorted({i for b in baskets for i in b})
level = [frozenset([i]) for i in items if sup({i}) >= MIN_SUP]
frequent = {s: sup(s) for s in level}
k = 2
while level:
    candidates = {a | b for a in level for b in level if len(a | b) == k}
    candidates = {c for c in candidates if all(frozenset(sub) in frequent for sub in combinations(c, k - 1))}   # Apriori pruning
    level = [c for c in candidates if sup(c) >= MIN_SUP]
    frequent.update({c: sup(c) for c in level}); k += 1
for s, v in sorted(frequent.items(), key=lambda kv: (-len(kv[0]), -kv[1])):
    print(f"{set(s)}  support={v:.2f}")
rules = [(set(a), set(s - a), frequent[s] / frequent[a]) for s in frequent if len(s) > 1
         for r in range(1, len(s)) for a in map(frozenset, combinations(s, r))]
print("\nstrong rules (confidence ≥ 0.75):", [(a, b, round(c, 2)) for a, b, c in rules if c >= 0.75])
