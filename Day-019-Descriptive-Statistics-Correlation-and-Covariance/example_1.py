# Day 019 · Descriptive Statistics, Correlation and Covariance — Mean vs median and spread
# Run: python example_1.py

import numpy as np
from scipy import stats

salaries = np.array([25, 28, 30, 32, 35, 36, 40, 42, 45, 500])      # thousand ₹/month; one CEO
print("mean:", salaries.mean(), "| median:", np.median(salaries), "| mode:", stats.mode(salaries, keepdims=False).mode)
print("std:", salaries.std(ddof=1).round(1), "| IQR:", np.subtract(*np.percentile(salaries, [75, 25])))
print("skewness:", round(stats.skew(salaries), 2), "| kurtosis:", round(stats.kurtosis(salaries), 2))
print("coefficient of variation:", round(salaries.std() / salaries.mean(), 2))
print("without the outlier: mean", salaries[:-1].mean(), "median", np.median(salaries[:-1]))
