# Day 049 · Decision Trees: Pruning, Regression Trees and Visualization — Plotting a tree
# Run: python example_3.py

import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier, plot_tree

wine = load_wine()
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(wine.data, wine.target)
plt.figure(figsize=(14, 6))
plot_tree(tree, feature_names=wine.feature_names, class_names=list(wine.target_names), filled=True, rounded=True, fontsize=8)
plt.title("Wine classifier: each box shows the rule, gini, samples and class counts")
print("depth:", tree.get_depth(), "| leaves:", tree.get_n_leaves(), "| accuracy:", round(tree.score(wine.data, wine.target), 3))
plt.show()
