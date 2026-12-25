# Day 065 · Gaussian Mixture Models and the EM Algorithm — EM from scratch in 1D
# Run: python example_2.py

import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(1)
x = np.concatenate([rng.normal(-2, 0.8, 400), rng.normal(3, 1.5, 600)])
mu, sigma, pi = np.array([-1.0, 1.0]), np.array([1.0, 1.0]), np.array([0.5, 0.5])
for it in range(50):
    resp = pi * norm.pdf(x[:, None], mu, sigma)                 # E-step
    ll = np.log(resp.sum(1)).sum()
    resp /= resp.sum(1, keepdims=True)
    Nk = resp.sum(0)                                            # M-step
    mu = (resp * x[:, None]).sum(0) / Nk
    sigma = np.sqrt((resp * (x[:, None] - mu) ** 2).sum(0) / Nk)
    pi = Nk / len(x)
    if it in (0, 5, 49):
        print(f"iteration {it:>2}: log-likelihood={ll:9.2f}  mu={mu.round(2)}  sigma={sigma.round(2)}  weights={pi.round(2)}")
print("the truth: mu=[-2, 3], sigma=[0.8, 1.5], weights=[0.4, 0.6]")
