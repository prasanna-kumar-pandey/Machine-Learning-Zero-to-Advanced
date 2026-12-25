# Day 023 · Exploratory Data Analysis (EDA) Workflow — Bivariate analysis plots
# Run: python example_2.py

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine

df = load_wine(as_frame=True).frame
top = df.corr()["target"].drop("target").abs().sort_values(ascending=False).index[:4]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
for ax, col in zip(axes, top):
    sns.boxplot(df, x="target", y=col, ax=ax)
    ax.set_title(col)
fig.suptitle("The features that differ most between wine classes"); fig.tight_layout()
print("top features:", list(top))
print(df.groupby("target")[list(top)].mean().round(2))
plt.show()
