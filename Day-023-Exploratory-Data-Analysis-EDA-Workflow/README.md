# Day 023 · Exploratory Data Analysis (EDA) Workflow

_Data Preprocessing_

## EDA = getting to know your data before modelling
**1. Overview**: shape, types, `head`, missing values, duplicates, the target's distribution.

**2. Univariate** (one variable at a time):
- Numeric: histogram, box plot, skew, outliers.
- Categorical: value counts, rare categories.

**3. Bivariate** (feature vs target):
- Numeric target: scatter plots, correlation.
- Categorical target: box plot by class, the mean of each feature per class.

**4. Multivariate**: correlation heatmap, pairplot, multicollinearity.

**5. Write down what you find.** Every insight becomes a decision about cleaning or features.

## Questions to answer
- Is the target **imbalanced**?
- Which features are most related to the target?
- Are there **leaky** features (ones that wouldn't be known when you predict)?
- Do any features need transforming (skewed, wrong type)?

## Examples

### Example 1: Automated EDA report function  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

def eda_report(df, target):
    print(f"Shape: {df.shape} | duplicates: {df.duplicated().sum()} | missing cells: {df.isna().sum().sum()}")
    print("Target distribution:\n", df[target].value_counts(normalize=True).round(3).to_string())
    num = df.select_dtypes("number").drop(columns=target)
    summary = pd.DataFrame({"mean": num.mean(), "std": num.std(), "skew": num.skew(),
                            "outliers_%": ((num - num.mean()).abs() > 3 * num.std()).mean() * 100,
                            "corr_target": num.corrwith(df[target])})
    print("\nMost informative features:")
    print(summary.reindex(summary.corr_target.abs().sort_values(ascending=False).index).head(6).round(3))
    print("\nHighly skewed (|skew| > 2):", list(summary.index[summary["skew"].abs() > 2])[:5])

df = load_breast_cancer(as_frame=True).frame
eda_report(df, "target")
```

### Example 2: Bivariate analysis plots  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Multicollinearity check  ([`example_3.py`](example_3.py))

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

X = load_breast_cancer(as_frame=True).data
corr = X.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
pairs = upper.stack().sort_values(ascending=False)
print("Most correlated feature pairs (redundant information):")
print(pairs.head(8).round(3).to_string())
to_drop = [c for c in upper.columns if (upper[c] > 0.95).any()]
print(f"\n{len(to_drop)} features to drop if we keep one of each pair with r > 0.95:", to_drop[:6], "...")
```

## Practice

1. Run `eda_report` on the wine and diabetes datasets.
2. Make a pairplot of the 4 most informative breast cancer features.
3. Write 5 bullet points of insights from an EDA of any Kaggle dataset.

---

[⬅ Day 022](../Day-022-Loading-Data-from-Every-Source/README.md) · [🏠 Home](../README.md) · [Day 024 ➡](../Day-024-Handling-Missing-Values/README.md)
