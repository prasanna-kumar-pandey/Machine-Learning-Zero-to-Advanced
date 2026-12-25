# Day 021 · Information Theory and Maximum Likelihood — Maximum likelihood: finding the parameters that fit
# Run: python example_3.py

import numpy as np
from scipy import optimize, stats

rng = np.random.default_rng(0)
data = rng.normal(loc=50, scale=8, size=200)

def neg_log_likelihood(params):
    mu, log_sigma = params
    return -stats.norm.logpdf(data, mu, np.exp(log_sigma)).sum()

res = optimize.minimize(neg_log_likelihood, x0=[0.0, 0.0])
print("MLE by optimisation: mu =", res.x[0].round(3), "sigma =", np.exp(res.x[1]).round(3))
print("closed form       : mu =", data.mean().round(3), "sigma =", data.std().round(3))
coin = rng.binomial(1, 0.3, 50)
ps = np.linspace(0.01, 0.99, 99)
ll = [np.sum(coin * np.log(p) + (1 - coin) * np.log(1 - p)) for p in ps]
print("coin MLE p =", ps[np.argmax(ll)], "| sample proportion =", coin.mean())
