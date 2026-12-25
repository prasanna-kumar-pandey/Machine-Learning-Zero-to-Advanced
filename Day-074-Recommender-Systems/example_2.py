# Day 074 · Recommender Systems — Item-based collaborative filtering
# Run: python example_2.py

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
