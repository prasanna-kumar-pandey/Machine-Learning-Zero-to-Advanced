# Day 048 · Decision Trees: How They Split — Gini vs entropy and reading a tree
# Run: python example_2.py

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import cross_val_score

iris = load_iris()
for crit in ["gini", "entropy", "log_loss"]:
    print(crit, cross_val_score(DecisionTreeClassifier(criterion=crit, max_depth=3, random_state=0), iris.data, iris.target, cv=5).mean().round(4))
tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(iris.data, iris.target)
print(export_text(tree, feature_names=list(iris.feature_names)))
print("feature importances:", dict(zip(iris.feature_names, tree.feature_importances_.round(3).tolist())))
