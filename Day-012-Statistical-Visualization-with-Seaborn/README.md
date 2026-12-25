# Day 012 · Statistical Visualization with Seaborn

_Foundations_

## Seaborn
Seaborn is built on Matplotlib and gives you **beautiful statistical plots in one line**. It works directly with DataFrames.

| Function | Use |
|----------|-----|
| `histplot`, `kdeplot` | distributions |
| `boxplot`, `violinplot` | distributions by category |
| `countplot`, `barplot` | categories (barplot shows the mean and a CI) |
| `scatterplot`, `regplot`, `lmplot` | relationships, with a fitted line |
| `heatmap` | correlation matrices, confusion matrices |
| `pairplot` | every pair of features at once (great for EDA) |
| `jointplot` | a scatter plot with marginal distributions |
| `lineplot` | time series with a confidence band |

The `hue=` argument colours the data by a category, which is the fastest way to see how features differ between classes.

## Examples

### Example 1: Distributions by class  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: Correlation heatmap and regression plot  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Pairplot: EDA in one line  ([`example_3.py`](example_3.py))

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

df = load_iris(as_frame=True).frame
df["species"] = df["target"].map(dict(enumerate(load_iris().target_names)))
g = sns.pairplot(df.drop(columns="target"), hue="species", corner=True, plot_kws={"alpha": 0.6})
g.figure.suptitle("Petal features separate the species best", y=1.02)
print("pairplot of", df.shape[1] - 2, "features created")
plt.show()
```

## Practice

1. Make a `countplot` of the wine classes.
2. Make a `jointplot` of two wine features coloured by class.
3. Plot the confusion matrix of any classifier with `sns.heatmap(annot=True)`.

---

[⬅ Day 011](../Day-011-Data-Visualization-with-Matplotlib/README.md) · [🏠 Home](../README.md) · [Day 013 ➡](../Day-013-Linear-Algebra-for-ML-Vectors-Dot-Products-and-Norms/README.md)
