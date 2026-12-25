# Day 011 · Data Visualization with Matplotlib — Scatter, histogram, bar and box plots in one figure
# Run: python example_2.py

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df, names = iris.frame, iris.target_names
fig, axes = plt.subplots(2, 2, figsize=(9, 7))
for t in range(3):
    sub = df[df.target == t]
    axes[0, 0].scatter(sub["petal length (cm)"], sub["petal width (cm)"], label=names[t], alpha=0.7)
    axes[0, 1].hist(sub["sepal length (cm)"], bins=12, alpha=0.6, label=names[t])
axes[0, 0].set(title="Petal length vs width", xlabel="length (cm)", ylabel="width (cm)"); axes[0, 0].legend()
axes[0, 1].set(title="Sepal length distribution", xlabel="cm"); axes[0, 1].legend()
axes[1, 0].bar(names, df.groupby("target")["petal length (cm)"].mean())
axes[1, 0].set(title="Average petal length", ylabel="cm")
axes[1, 1].boxplot([df[df.target == t]["sepal width (cm)"] for t in range(3)], tick_labels=names)
axes[1, 1].set(title="Sepal width spread (outliers shown)")
fig.tight_layout()
print("4 plots created")
plt.show()
