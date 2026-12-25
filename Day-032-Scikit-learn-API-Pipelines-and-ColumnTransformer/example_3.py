# Day 032 · Scikit-learn API, Pipelines and ColumnTransformer — Inspecting, tuning and reusing a pipeline
# Run: python example_3.py

from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_wine(return_X_y=True)
pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA()), ("svm", SVC())])
grid = GridSearchCV(pipe, {"pca__n_components": [2, 5, 10], "svm__C": [0.1, 1, 10]}, cv=5).fit(X, y)
print("best params:", grid.best_params_, "| CV accuracy:", round(grid.best_score_, 3))
best = grid.best_estimator_
print("steps:", [name for name, _ in best.steps])
print("explained variance of the chosen PCA:", best.named_steps["pca"].explained_variance_ratio_.sum().round(3))
print("predict the first 3 wines:", best.predict(X[:3]))
