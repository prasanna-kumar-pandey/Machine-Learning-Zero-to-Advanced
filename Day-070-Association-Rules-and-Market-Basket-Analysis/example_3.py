# Day 070 · Association Rules and Market Basket Analysis — mlxtend apriori (if installed)
# Run: python example_3.py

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
