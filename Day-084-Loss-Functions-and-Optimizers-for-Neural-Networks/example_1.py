# Day 084 · Loss Functions and Optimizers for Neural Networks — Loss functions compared
# Run: python example_1.py

import numpy as np

y_true = np.array([1.0, 0.0, 1.0])
for name, p in [("confident and right", [0.95, 0.05, 0.9]), ("unsure", [0.6, 0.4, 0.55]), ("confident and wrong", [0.05, 0.95, 0.1])]:
    p = np.array(p)
    bce = -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))
    mse = np.mean((y_true - p) ** 2)
    print(f"{name:<20} BCE={bce:.3f}  MSE={mse:.3f}")
err = np.array([-3, -1, -0.2, 0.2, 1, 3, 10])
huber = np.where(np.abs(err) <= 1, 0.5 * err ** 2, np.abs(err) - 0.5)
print("errors :", err); print("MSE    :", (err ** 2).round(2)); print("MAE    :", np.abs(err)); print("Huber  :", huber.round(2), "<- less hurt by the outlier error of 10")
