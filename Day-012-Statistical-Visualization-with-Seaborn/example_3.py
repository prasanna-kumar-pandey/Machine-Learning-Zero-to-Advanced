# Day 012 · Statistical Visualization with Seaborn — Pairplot: EDA in one line
# Run: python example_3.py

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

df = load_iris(as_frame=True).frame
df["species"] = df["target"].map(dict(enumerate(load_iris().target_names)))
g = sns.pairplot(df.drop(columns="target"), hue="species", corner=True, plot_kws={"alpha": 0.6})
g.figure.suptitle("Petal features separate the species best", y=1.02)
print("pairplot of", df.shape[1] - 2, "features created")
plt.show()
