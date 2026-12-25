# Day 051 · Ensemble Learning: Voting and Averaging — Hard vs soft voting
# Run: python example_2.py

from sklearn.datasets import make_moons
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

X, y = make_moons(n_samples=1000, noise=0.35, random_state=0)
models = [("lr", LogisticRegression()), ("knn", KNeighborsClassifier(15)), ("svc", SVC(probability=True, random_state=0)),
          ("tree", DecisionTreeClassifier(max_depth=5, random_state=0))]
for name, m in models:
    print(f"{name:<5} {cross_val_score(m, X, y, cv=5).mean():.4f}")
for voting in ["hard", "soft"]:
    print(f"{voting} voting: {cross_val_score(VotingClassifier(models, voting=voting), X, y, cv=5).mean():.4f}")
