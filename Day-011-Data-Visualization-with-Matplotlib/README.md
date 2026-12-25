# Day 011 · Data Visualization with Matplotlib

_Foundations_

## The two interfaces
- **pyplot**: `plt.plot(...)`, quick for simple plots.
- **Object-oriented** (recommended): `fig, ax = plt.subplots()`, then `ax.plot(...)`, `ax.set_title(...)`.

## Plot types and when to use them
| Plot | Use it to show |
|------|----------------|
| `plot` (line) | trends, time series, loss curves |
| `scatter` | the relationship between 2 variables, clusters |
| `bar` / `barh` | comparing categories |
| `hist` | the distribution of one variable |
| `boxplot` | spread and outliers |
| `imshow` | images, heatmaps, confusion matrices |
| `fill_between` | confidence bands |

## Making plots readable
Always add a **title, axis labels with units, and a legend**. Use `fig.tight_layout()`. Save with `fig.savefig("plot.png", dpi=150)`.

> On a computer, `plt.show()` opens a window. In Jupyter, plots appear inline.

## Examples

### Example 1: Line plots: a training loss curve  ([`example_1.py`](example_1.py))

```python
import numpy as np
import matplotlib.pyplot as plt

epochs = np.arange(1, 51)
train_loss = 2.5 * np.exp(-epochs / 10) + 0.1 + np.random.default_rng(0).normal(0, 0.02, 50)
val_loss = 2.5 * np.exp(-epochs / 10) + 0.25 + 0.004 * np.maximum(0, epochs - 25) ** 1.5

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(epochs, train_loss, label="train loss")
ax.plot(epochs, val_loss, label="validation loss", linestyle="--")
best = val_loss.argmin()
ax.axvline(epochs[best], color="gray", alpha=0.5)
ax.annotate("best epoch (stop here)", (epochs[best], val_loss[best]), xytext=(30, 1.5), arrowprops={"arrowstyle": "->"})
ax.set(title="Overfitting starts after the best epoch", xlabel="epoch", ylabel="loss")
ax.legend(); fig.tight_layout()
print("best epoch:", epochs[best])
plt.show()
```

### Example 2: Scatter, histogram, bar and box plots in one figure  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Heatmaps with imshow and confidence bands  ([`example_3.py`](example_3.py))

```python
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
corr = np.corrcoef(rng.normal(size=(5, 200)) + rng.normal(size=200) * np.array([[1], [0.8], [0], [-0.6], [0.3]]))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
im = ax1.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
for i in range(5):
    for j in range(5):
        ax1.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax1); ax1.set_title("Correlation heatmap")

hours = np.arange(24)
mean = 300 + 80 * np.sin((hours - 6) / 24 * 2 * np.pi)
ax2.plot(hours, mean, label="forecast")
ax2.fill_between(hours, mean - 30, mean + 30, alpha=0.3, label="95% interval")
ax2.set(title="Load forecast with uncertainty", xlabel="hour", ylabel="MW"); ax2.legend()
fig.tight_layout()
print("correlation of feature 0 and 1:", corr[0, 1].round(2))
plt.show()
```

## Practice

1. Plot sin, cos and tan on one figure with a legend and a y-limit of [-2, 2].
2. Plot a histogram of the diabetes target with 30 bins and add a vertical line at the mean.
3. Draw a 3×3 grid of the first 9 digit images from `load_digits`.

---

[⬅ Day 010](../Day-010-Pandas-Data-Cleaning-Missing-Values-Types-Strings-and-Dates/README.md) · [🏠 Home](../README.md) · [Day 012 ➡](../Day-012-Statistical-Visualization-with-Seaborn/README.md)
