# Day 012 · Statistical Visualization with Seaborn — Distributions by class
# Run: python example_1.py

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

df = load_breast_cancer(as_frame=True).frame
df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
sns.histplot(df, x="mean radius", hue="diagnosis", kde=True, ax=axes[0])
sns.boxplot(df, x="diagnosis", y="mean texture", ax=axes[1])
sns.violinplot(df, x="diagnosis", y="mean concave points", ax=axes[2])
fig.suptitle("Malignant tumours are larger and more irregular"); fig.tight_layout()
print(df.groupby("diagnosis")[["mean radius", "mean concave points"]].mean().round(3))
plt.show()
