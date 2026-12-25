# Day 018 · Probability Distributions and the Central Limit Theorem — Central Limit Theorem demonstration
# Run: python example_3.py

import numpy as np
from scipy import stats

rng = np.random.default_rng(42)
population = rng.exponential(scale=10, size=1_000_000)          # very skewed
print(f"population: mean={population.mean():.2f}, skew={stats.skew(population):.2f}")
for n in [1, 5, 30, 100]:
    means = rng.choice(population, size=(5000, n)).mean(axis=1)
    print(f"n={n:<4} sample-mean distribution: mean={means.mean():6.2f} sd={means.std():5.2f} "
          f"(theory {population.std() / np.sqrt(n):5.2f}) skew={stats.skew(means):5.2f}")
print("As n grows, the skew goes to 0: the averages become normal.")
