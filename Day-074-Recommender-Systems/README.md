# Day 074 · Recommender Systems

_Special Topics_

## Types of recommenders
| Approach | Idea | Cold-start problem? |
|----------|------|---------------------|
| **Popularity** | recommend what's trending | none, but not personalised |
| **Content-based** | recommend items similar to what the user liked (genre, text, tags) | handles new items |
| **User-based collaborative filtering** | users similar to you liked X | needs history |
| **Item-based collaborative filtering** | items similar to the ones you liked, judged by co-ratings | needs history |
| **Matrix factorization** (SVD, ALS) | learn latent user and item vectors: rating ≈ uᵀv | needs history |
| **Hybrid / deep learning** | combine all of the above (two-tower, Wide & Deep) | |

## Evaluation
- Rating prediction: RMSE.
- Ranking: **Precision@K**, Recall@K, MAP, **NDCG**, hit rate.
- Beyond accuracy: coverage, diversity, novelty.

The data is a **sparse user × item matrix**: most entries are missing.

## Examples

### Example 1: Content-based recommendations with TF-IDF  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

courses = {
    "Python Basics": "python programming beginner variables loops functions",
    "Advanced Python": "python decorators generators asyncio metaclasses",
    "Machine Learning": "machine learning regression classification scikit python",
    "Deep Learning": "neural networks pytorch deep learning cnn rnn",
    "Power Systems": "power flow transformer generator grid protection",
    "Microgrids": "microgrid solar battery inverter grid renewable",
    "Data Science": "pandas numpy visualization statistics python data",
}
names = list(courses)
sim = cosine_similarity(TfidfVectorizer().fit_transform(courses.values()))

def recommend(title, k=3):
    i = names.index(title)
    return [(names[j], round(float(sim[i, j]), 2)) for j in np.argsort(sim[i])[::-1] if j != i][:k]

for t in ["Machine Learning", "Microgrids"]:
    print(f"liked '{t}' ->", recommend(t))
```

### Example 2: Item-based collaborative filtering  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd

ratings = pd.DataFrame({
    "Inception": [5, 4, 0, 1, 5], "Interstellar": [5, 5, 0, 1, 4], "3 Idiots": [2, 0, 5, 4, 0],
    "Dangal": [1, 1, 4, 5, 1], "The Matrix": [4, 0, 1, 0, 5]}, index=["Asha", "Ravi", "Meera", "Kiran", "Zoya"])
R = ratings.values.astype(float)
mask = R > 0
centred = np.where(mask, R - np.nanmean(np.where(mask, R, np.nan), axis=1, keepdims=True), 0)
norms = np.linalg.norm(centred, axis=0)
item_sim = (centred.T @ centred) / np.outer(norms, norms)
print(pd.DataFrame(item_sim, index=ratings.columns, columns=ratings.columns).round(2))

user_mean = np.nanmean(np.where(mask, R, np.nan), axis=1)

def predict(user, item):
    u, i = ratings.index.get_loc(user), ratings.columns.get_loc(item)
    rated = np.flatnonzero(mask[u])
    w = item_sim[i, rated]
    # start from the user's average and adjust by how they rated similar (and dissimilar) movies
    return float(np.clip(user_mean[u] + (w @ (R[u, rated] - user_mean[u])) / (np.abs(w).sum() + 1e-9), 1, 5))

for user in ["Ravi", "Zoya"]:
    unseen = [m for m in ratings.columns if ratings.loc[user, m] == 0]
    print(user, "->", {m: round(predict(user, m), 2) for m in unseen})
```

### Example 3: Matrix factorization with SGD  ([`example_3.py`](example_3.py))

```python
import numpy as np

rng = np.random.default_rng(0)
n_users, n_items, k = 60, 40, 3
U_true, V_true = rng.normal(size=(n_users, k)), rng.normal(size=(n_items, k))
full = np.clip(U_true @ V_true.T + 3, 1, 5)
observed = rng.random(full.shape) < 0.25                     # only 25% of the ratings are known
train = [(u, i, full[u, i]) for u, i in zip(*np.nonzero(observed))]
test = [(u, i, full[u, i]) for u, i in zip(*np.nonzero(~observed))]
P, Q = rng.normal(0, 0.1, (n_users, k)), rng.normal(0, 0.1, (n_items, k))
bu, bi, mu = np.zeros(n_users), np.zeros(n_items), np.mean([r for *_, r in train])
lr, reg = 0.02, 0.05
for epoch in range(60):
    for idx in rng.permutation(len(train)):
        u, i, r = train[idx]
        err = r - (mu + bu[u] + bi[i] + P[u] @ Q[i])
        bu[u] += lr * (err - reg * bu[u]); bi[i] += lr * (err - reg * bi[i])
        P[u], Q[i] = P[u] + lr * (err * Q[i] - reg * P[u]), Q[i] + lr * (err * P[u] - reg * Q[i])
rmse = lambda data: np.sqrt(np.mean([(r - (mu + bu[u] + bi[i] + P[u] @ Q[i])) ** 2 for u, i, r in data]))
print(f"train RMSE={rmse(train):.3f} | test RMSE on unseen ratings={rmse(test):.3f} | global-mean baseline={np.sqrt(np.mean([(r - mu) ** 2 for *_, r in test])):.3f}")
top = np.argsort(-(mu + bu[0] + bi + P[0] @ Q.T) * ~observed[0])[:5]
print("top-5 new items for user 0:", top.tolist())
```

## Practice

1. Compute Precision@5 for the matrix factorization model.
2. Build a hybrid recommender (content similarity + collaborative score).
3. Solve the cold-start problem for a brand-new user with popularity + their onboarding choices.

---

[⬅ Day 073](../Day-073-Time-Series-Forecasting-Baselines-ARIMA-Exponential-Smoothing-and-ML/README.md) · [🏠 Home](../README.md) · [Day 075 ➡](../Day-075-NLP-Basics-Text-Preprocessing/README.md)
