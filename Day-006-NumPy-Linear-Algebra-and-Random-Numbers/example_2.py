# Day 006 · NumPy Linear Algebra and Random Numbers — Linear regression with the normal equation and lstsq
# Run: python example_2.py

import numpy as np

rng = np.random.default_rng(42)
X = rng.uniform(0, 10, size=(50, 2))
y = 3 * X[:, 0] - 2 * X[:, 1] + 7 + rng.normal(0, 1, 50)
Xb = np.column_stack([np.ones(len(X)), X])                 # add a bias column
theta = np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y                # θ = (XᵀX)⁻¹ Xᵀ y
theta2, *_ = np.linalg.lstsq(Xb, y, rcond=None)            # numerically safer
print("normal equation:", theta.round(3))
print("lstsq          :", theta2.round(3), "(the true values are [7, 3, -2])")
