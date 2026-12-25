# Day 068 · Other Dimensionality Reduction: LDA, Truncated SVD, NMF and Kernel PCA — PCA vs LDA for class separation
# Run: python example_1.py

from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
for name, reducer in [("PCA (2)", PCA(2)), ("LDA (2)", LinearDiscriminantAnalysis(n_components=2))]:
    pipe = make_pipeline(StandardScaler(), reducer, KNeighborsClassifier(5))
    print(f"{name:<8} -> KNN accuracy in 2D: {cross_val_score(pipe, X, y, cv=5).mean():.4f}")
print("LDA used as a classifier:", cross_val_score(LinearDiscriminantAnalysis(), X, y, cv=5).mean().round(4))
