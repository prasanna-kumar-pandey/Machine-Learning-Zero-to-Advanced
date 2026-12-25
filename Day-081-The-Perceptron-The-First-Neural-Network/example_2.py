# Day 081 · The Perceptron: The First Neural Network — sklearn Perceptron on real data
# Run: python example_2.py

from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.linear_model import Perceptron
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
print("Perceptron on breast cancer:", cross_val_score(make_pipeline(StandardScaler(), Perceptron(random_state=0)), X, y, cv=5).mean().round(4))
Xm, ym = make_moons(1000, noise=0.2, random_state=0)
print("Perceptron on moons (non-linear):", cross_val_score(Perceptron(random_state=0), Xm, ym, cv=5).mean().round(4))
print("MLP with one hidden layer on moons:", cross_val_score(MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=0), Xm, ym, cv=5).mean().round(4))
