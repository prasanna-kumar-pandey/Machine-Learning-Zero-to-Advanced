# Day 074 · Recommender Systems — Matrix factorization with SGD
# Run: python example_3.py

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
