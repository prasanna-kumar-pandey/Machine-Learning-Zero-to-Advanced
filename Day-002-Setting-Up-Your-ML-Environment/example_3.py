# Day 002 · Setting Up Your ML Environment — The built-in datasets you'll use in this course
# Run: python example_3.py

from sklearn import datasets

for loader in [datasets.load_iris, datasets.load_wine, datasets.load_breast_cancer,
               datasets.load_digits, datasets.load_diabetes]:
    d = loader()
    kind = "regression" if loader is datasets.load_diabetes else f"{len(set(d.target))} classes"
    print(f"{loader.__name__[5:]:<14} samples={d.data.shape[0]:<5} features={d.data.shape[1]:<4} {kind}")

X, y = datasets.make_classification(n_samples=1000, n_features=10, n_informative=4, random_state=0)
print("Synthetic data generators: make_classification ->", X.shape, "| also make_regression, make_blobs, make_moons")
