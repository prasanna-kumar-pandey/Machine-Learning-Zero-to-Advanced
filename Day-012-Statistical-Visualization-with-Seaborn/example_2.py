# Day 012 · Statistical Visualization with Seaborn — Correlation heatmap and regression plot
# Run: python example_2.py

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes

df = load_diabetes(as_frame=True, scaled=False).frame
corr = df.corr()
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(corr, annot=True, fmt=".1f", cmap="coolwarm", center=0, ax=axes[0])
axes[0].set_title("Correlation matrix")
sns.regplot(df, x="bmi", y="target", scatter_kws={"alpha": 0.4}, ax=axes[1])
axes[1].set_title("Higher BMI -> worse disease progression")
fig.tight_layout()
print("features most correlated with the target:\n", corr["target"].drop("target").sort_values(key=abs, ascending=False).head(4).round(2))
plt.show()
