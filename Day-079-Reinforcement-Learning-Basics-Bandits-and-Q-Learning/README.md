# Day 079 · Reinforcement Learning Basics: Bandits and Q-Learning

_Special Topics_

## Learning by trial and error
An **agent** takes **actions** in an **environment**, receives **rewards**, and learns a **policy** that maximises the total future reward.

| Term | Meaning |
|------|---------|
| State s | the situation |
| Action a | a choice |
| Reward r | a feedback signal |
| Policy π(s) | which action to take in each state |
| Value V(s), Q(s, a) | the expected future reward |
| Discount γ | how much the future matters (0.9–0.99) |

## The exploration vs exploitation trade-off
Try new things to learn more, or use what you already know works? Strategies: **ε-greedy**, UCB, Thompson sampling.

## Q-learning (off-policy, model-free)
```
Q(s, a) ← Q(s, a) + α [r + γ max_a' Q(s', a') − Q(s, a)]
```
## Beyond the basics
Deep Q-Networks (Atari), policy gradients and PPO (robots, **RLHF for ChatGPT**), AlphaGo. In power systems: battery dispatch, demand response, grid control. Library: **Gymnasium**.

## Examples

### Example 1: Multi-armed bandit: ε-greedy vs UCB  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: Q-learning on a grid world  ([`example_2.py`](example_2.py))

```python
import numpy as np

grid = ["S...#",
        ".#..#",
        "...#.",
        "#...G"]
H, W = len(grid), len(grid[0])
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]; arrows = "↑↓←→"
rng = np.random.default_rng(0)
Q = np.zeros((H, W, 4))

def step(r, c, a):
    nr, nc = r + moves[a][0], c + moves[a][1]
    if not (0 <= nr < H and 0 <= nc < W) or grid[nr][nc] == "#":
        return r, c, -5, False                 # hitting a wall hurts
    if grid[nr][nc] == "G":
        return nr, nc, 100, True
    return nr, nc, -1, False                   # every step costs a little, so shorter paths win

alpha, gamma, eps = 0.5, 0.95, 0.2
for episode in range(800):
    r, c = 0, 0
    for _ in range(100):
        a = rng.integers(4) if rng.random() < eps else int(np.argmax(Q[r, c]))
        nr, nc, reward, done = step(r, c, a)
        Q[r, c, a] += alpha * (reward + gamma * np.max(Q[nr, nc]) * (not done) - Q[r, c, a])
        r, c = nr, nc
        if done:
            break
for i in range(H):
    print(" ".join(grid[i][j] if grid[i][j] in "#G" else arrows[int(np.argmax(Q[i, j]))] for j in range(W)))
r, c, path = 0, 0, [(0, 0)]
while grid[r][c] != "G" and len(path) < 20:
    r, c, *_ = step(r, c, int(np.argmax(Q[r, c]))); path.append((r, c))
print("learned path from S to G:", path, f"({len(path) - 1} steps)")
```

### Example 3: RL for battery scheduling (a tiny energy example)  ([`example_3.py`](example_3.py))

```python
import numpy as np

price = np.array([4, 4, 4, 4, 5, 6, 7, 7, 6, 5, 5, 5, 5, 5, 6, 7, 9, 10, 10, 9, 7, 6, 5, 4])   # ₹/kWh for each hour
LEVELS = 5                                                    # battery state of charge: 0..4 units
rng = np.random.default_rng(0)
Q = np.zeros((25, LEVELS, 3))                                  # actions: 0 = discharge, 1 = idle, 2 = charge (row 24 = end of day)
def reward(h, soc, a):
    if a == 2 and soc < LEVELS - 1: return -price[h], soc + 1      # buy energy
    if a == 0 and soc > 0: return price[h] * 0.95, soc - 1           # sell, with 5% losses
    return 0.0, soc
for ep in range(20000):
    soc = 0; eps = max(0.02, 1 - ep / 12000)
    for h in range(24):
        a = rng.integers(3) if rng.random() < eps else int(np.argmax(Q[h, soc]))
        r, nsoc = reward(h, soc, a)
        Q[h, soc, a] += 0.2 * (r + Q[h + 1, nsoc].max() - Q[h, soc, a]); soc = nsoc
soc, profit, plan = 0, 0, ""
for h in range(24):
    a = int(np.argmax(Q[h, soc])); r, nsoc = reward(h, soc, a); profit += r
    plan += "-" if nsoc == soc else ("C" if nsoc > soc else "D"); soc = nsoc
print("price: " + " ".join(f"{p:>2}" for p in price))
print("hour : " + " ".join(f"{h:>2}" for h in range(24)))
print("plan : " + " ".join(f"{c:>2}" for c in plan), "  (C=charge, D=discharge, -=idle)")
print(f"daily profit = ₹{profit:.2f}: it learned to charge when power is cheap and discharge at the price peaks")
```

## Practice

1. Add Thompson sampling to the bandit comparison.
2. Make the grid world slippery (actions succeed only 80% of the time) and retrain.
3. Install `gymnasium` and solve FrozenLake with Q-learning.

---

[⬅ Day 078](../Day-078-Machine-Learning-on-Images-Pixels-and-Features/README.md) · [🏠 Home](../README.md) · [Day 080 ➡](../Day-080-Online-and-Incremental-Learning/README.md)
