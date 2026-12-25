# Day 033 · Simple Linear Regression — Linear regression from scratch
# Run: python example_1.py

import numpy as np

class SimpleLinearRegression:
    def fit(self, x, y):
        xm, ym = x.mean(), y.mean()
        self.w = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
        self.b = ym - self.w * xm
        return self
    def predict(self, x):
        return self.w * x + self.b
    def r2(self, x, y):
        return 1 - ((y - self.predict(x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()

rng = np.random.default_rng(0)
temp = rng.uniform(15, 45, 60)                                 # °C
load = 120 + 6.5 * temp + rng.normal(0, 15, 60)                # MW (more AC load on hot days)
m = SimpleLinearRegression().fit(temp, load)
print(f"load = {m.w:.2f} × temp + {m.b:.2f}   R² = {m.r2(temp, load):.3f}")
print("predicted load at 40°C:", m.predict(40).round(1), "MW")
