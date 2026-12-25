# Day 079 · Reinforcement Learning Basics: Bandits and Q-Learning — Multi-armed bandit: ε-greedy vs UCB
# Run: python example_1.py

import numpy as np

rng = np.random.default_rng(0)
true_rates = np.array([0.04, 0.05, 0.11, 0.07])        # click rates of 4 ad designs (unknown to the agent)

def run(strategy, steps=5000, eps=0.1):
    counts, values, total = np.zeros(4), np.zeros(4), 0
    for t in range(1, steps + 1):
        if strategy == "random":
            a = rng.integers(4)
        elif strategy == "eps-greedy":
            a = rng.integers(4) if rng.random() < eps else int(np.argmax(values))
        else:   # UCB1
            a = t - 1 if t <= 4 else int(np.argmax(values + np.sqrt(2 * np.log(t) / counts)))
        r = rng.random() < true_rates[a]
        counts[a] += 1; values[a] += (r - values[a]) / counts[a]; total += r
    return total, counts

for s in ["random", "eps-greedy", "ucb"]:
    total, counts = run(s)
    print(f"{s:<11} total clicks={total:<4} pulls per arm={counts.astype(int)}")
print("best possible ≈", int(5000 * true_rates.max()))
