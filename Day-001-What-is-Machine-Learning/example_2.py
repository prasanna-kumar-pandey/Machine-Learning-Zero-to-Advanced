# Day 001 · What is Machine Learning? — Your first scikit-learn model (fit, then predict)
# Run: python example_2.py

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)
iris = load_iris()
print("Features:", iris.feature_names)
print("Classes :", list(iris.target_names), "| shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
model = KNeighborsClassifier(n_neighbors=5)   # 1. choose a model and its hyperparameters
model.fit(X_train, y_train)                    # 2. learn from the training data
pred = model.predict(X_test)                   # 3. predict on unseen data
print("Accuracy on unseen flowers:", model.score(X_test, y_test))
print("New flower [5.1, 3.5, 1.4, 0.2] is a:", iris.target_names[model.predict([[5.1, 3.5, 1.4, 0.2]])[0]])
