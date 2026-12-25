# Day 018 · Probability Distributions and the Central Limit Theorem — Discrete distributions with scipy.stats
# Run: python example_1.py

from scipy import stats

print("Binomial: 10 MCQs guessed at p=0.25")
for k in range(0, 6):
    print(f"  P({k} correct) = {stats.binom.pmf(k, 10, 0.25):.3f}")
print("  P(≥5 correct) =", round(stats.binom.sf(4, 10, 0.25), 4))
lam = 2
print(f"Poisson: faults/day with λ={lam}: P(0)={stats.poisson.pmf(0, lam):.3f}, P(≥5)={stats.poisson.sf(4, lam):.4f}")
print("Geometric: P(first defect on the 3rd item, p=0.1) =", round(stats.geom.pmf(3, 0.1), 4))
print("Exponential: mean time between failures 100h, P(fails within 24h) =", round(stats.expon.cdf(24, scale=100), 3))
