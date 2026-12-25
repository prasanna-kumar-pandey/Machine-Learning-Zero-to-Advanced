# Day 016 · Optimization: Gradient Descent and Its Variants — The effect of the learning rate
# Run: python example_1.py

import numpy as np

f = lambda x: (x - 3) ** 2 + 1
df = lambda x: 2 * (x - 3)
for lr in [0.01, 0.1, 0.5, 0.9, 1.05]:
    x, path = -4.0, []
    for _ in range(30):
        x -= lr * df(x)
        path.append(x)
    status = "diverged 💥" if abs(x) > 100 else ("converged ✅" if abs(x - 3) < 1e-3 else "still slow 🐢")
    print(f"lr={lr:<5} final x={x:10.4f}  f(x)={f(x):12.4f}  {status}  first steps={np.round(path[:3], 2)}")
