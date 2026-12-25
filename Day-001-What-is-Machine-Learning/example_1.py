# Day 001 · What is Machine Learning? — Rules vs learning: a temperature converter
# Run: python example_1.py

import numpy as np

# Traditional programming: we write the rule
def rule_based(c):
    return c * 9 / 5 + 32

# Machine learning: we give examples and the "rule" is learned
celsius = np.array([-40, -10, 0, 8, 15, 22, 38], dtype=float)
fahrenheit = np.array([-40, 14, 32, 46.4, 59, 71.6, 100.4])

w, b = np.polyfit(celsius, fahrenheit, deg=1)      # learn y = w*x + b
print(f"Learned rule: F = {w:.3f} * C + {b:.3f}")
for c in [100, 37]:
    print(f"{c}°C -> rule: {rule_based(c):.1f}°F | learned: {w * c + b:.1f}°F")
