# Day 001 · What is Machine Learning?

_Foundations_

## Definition
> "A computer program learns from **experience E** with respect to a **task T** and a **performance measure P** if its performance at T, measured by P, improves with E." (the classic textbook definition)

In traditional programming, **rules + data → answers**. In machine learning, **data + answers → rules (a model)**.

## Types of machine learning
| Type | Data | Goal | Examples |
|------|------|------|----------|
| **Supervised** | inputs **with** labels | predict the label | spam detection, house prices |
| ↳ Regression | numeric label | predict a number | price, temperature, load demand |
| ↳ Classification | categorical label | predict a class | spam/ham, disease/no disease |
| **Unsupervised** | inputs **without** labels | find structure | customer segments, anomalies |
| **Semi-supervised** | a few labels, lots of unlabelled data | use both | medical images |
| **Reinforcement** | rewards from an environment | learn actions | games, robots, grid control |
| **Self-supervised** | labels made from the data itself | pre-training | LLMs (predict the next word) |

## Key terms
- **Feature (X)**: an input column. **Target or label (y)**: what you want to predict.
- **Sample or instance**: one row. **Dataset**: a table of samples.
- **Model**: a function with **parameters** that are learned from the data.
- **Hyperparameters**: settings *you* choose before training (k in KNN, tree depth).
- **Training**: finding the parameters that minimise a **loss function**.
- **Inference or prediction**: using the trained model on new data.
- **Generalisation**: doing well on **unseen** data. This is the real goal.
- **Overfitting**: memorising the training data. **Underfitting**: the model is too simple.

## The ML workflow
1. Define the problem and a metric → 2. Collect data → 3. EDA and cleaning → 4. Feature engineering → 5. Split train/test → 6. Train models → 7. Evaluate and tune → 8. Deploy → 9. Monitor and retrain

## Examples

### Example 1: Rules vs learning: a temperature converter  ([`example_1.py`](example_1.py))

```python
import numpy as np

# Traditional programming: we write the rule
def rule_based(c):
    return c * 9 / 5 + 32

# Machine learning: we give examples and the "rule" is learned
celsius = np.array([-40, -10, 0, 8, 15, 22, 38], dtype=float)
fahrenheit = np.array([-40, 14, 32, 46.4, 59, 71.6, 100.4])

w, b = np.polyfit(celsius, fahrenheit, deg=1)      # learn y = w*x + b
print(f"Learned rule: F = {w:.3f} * C + {b:.3f}")
for c in [100, 37]:
    print(f"{c}°C -> rule: {rule_based(c):.1f}°F | learned: {w * c + b:.1f}°F")
```

### Example 2: Your first scikit-learn model (fit, then predict)  ([`example_2.py`](example_2.py))

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)
iris = load_iris()
print("Features:", iris.feature_names)
print("Classes :", list(iris.target_names), "| shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
model = KNeighborsClassifier(n_neighbors=5)   # 1. choose a model and its hyperparameters
model.fit(X_train, y_train)                    # 2. learn from the training data
pred = model.predict(X_test)                   # 3. predict on unseen data
print("Accuracy on unseen flowers:", model.score(X_test, y_test))
print("New flower [5.1, 3.5, 1.4, 0.2] is a:", iris.target_names[model.predict([[5.1, 3.5, 1.4, 0.2]])[0]])
```

### Example 3: Supervised vs unsupervised on the same data  ([`example_3.py`](example_3.py))

```python
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
import numpy as np

X, y = make_blobs(n_samples=300, centers=3, random_state=7)
sup = LogisticRegression(max_iter=500).fit(X, y)          # uses the labels y
uns = KMeans(n_clusters=3, n_init=10, random_state=7).fit(X)   # never sees y
print("Supervised accuracy:", round(sup.score(X, y), 3))
# The cluster numbers are arbitrary, so match each cluster to its majority label
mapping = {c: np.bincount(y[uns.labels_ == c]).argmax() for c in range(3)}
agree = np.mean([mapping[c] == t for c, t in zip(uns.labels_, y)])
print("Unsupervised clusters agree with the hidden labels:", round(agree, 3))
```

## Practice

1. List 5 ML applications in electrical engineering and classify each one (regression, classification, clustering or RL).
2. Change `n_neighbors` in Example 2 to 1, 15 and 50. What happens to the accuracy?
3. Explain the difference between parameters and hyperparameters, with an example of each.

---

[🏠 Home](../README.md) · [Day 002 ➡](../Day-002-Setting-Up-Your-ML-Environment/README.md)
