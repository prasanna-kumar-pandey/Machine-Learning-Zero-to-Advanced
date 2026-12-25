# Day 070 · Association Rules and Market Basket Analysis

_Unsupervised Learning_

## "People who bought X also bought Y"
Find items that **frequently occur together** in transactions (shopping baskets, symptoms, web pages visited).

## Metrics for a rule X → Y
| Metric | Formula | Meaning |
|--------|---------|---------|
| **Support** | P(X ∪ Y) | how often the itemset appears at all |
| **Confidence** | P(Y \| X) | how often Y appears when X does |
| **Lift** | conf / P(Y) | above 1 means X really increases the chance of Y; 1 means independent |
| Leverage, conviction | | other measures of interestingness |

## Apriori algorithm
The **Apriori principle**: if an itemset is infrequent, all of its supersets are infrequent too. So you build frequent itemsets level by level and prune early. **FP-Growth** is faster because it avoids generating candidates.

Libraries: `mlxtend` (`pip install mlxtend`) has `apriori` and `association_rules`.

Uses: product recommendations, store layout, cross-selling, finding co-occurring faults.

## Examples

### Example 1: Support, confidence and lift by hand  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: The Apriori algorithm from scratch  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: mlxtend apriori (if installed)  ([`example_3.py`](example_3.py))

```python
import pandas as pd

baskets = [["bread", "milk"], ["bread", "butter", "milk"], ["beer", "chips"], ["bread", "butter"], ["milk", "chips", "beer"],
           ["bread", "milk", "butter"], ["beer", "chips", "milk"], ["bread", "butter", "jam"]]
items = sorted({i for b in baskets for i in b})
onehot = pd.DataFrame([[i in b for i in items] for b in baskets], columns=items)
print(onehot.astype(int))
try:
    from mlxtend.frequent_patterns import apriori, association_rules
    freq = apriori(onehot, min_support=0.3, use_colnames=True)
    rules = association_rules(freq, metric="lift", min_threshold=1.0)
    print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].round(2))
except ImportError:
    print("pip install mlxtend  -> apriori() and association_rules() in 2 lines")
```

## Practice

1. Find the rules with a lift above 1.5 in a dataset of 1000 random baskets you generate.
2. Explain why confidence alone can be misleading (hint: very popular items).
3. Apply association rules to equipment fault codes that occur together.

---

[⬅ Day 069](../Day-069-Anomaly-Detection/README.md) · [🏠 Home](../README.md) · [Day 071 ➡](../Day-071-Semi-Supervised-and-Self-Training/README.md)
