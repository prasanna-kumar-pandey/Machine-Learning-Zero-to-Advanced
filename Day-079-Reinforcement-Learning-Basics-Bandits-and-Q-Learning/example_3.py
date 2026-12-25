# Day 079 · Reinforcement Learning Basics: Bandits and Q-Learning — RL for battery scheduling (a tiny energy example)
# Run: python example_3.py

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
