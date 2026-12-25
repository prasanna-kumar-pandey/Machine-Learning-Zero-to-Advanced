# Day 034 · Multiple Linear Regression and Its Assumptions — A statsmodels OLS report with p-values
# Run: python example_2.py

import statsmodels.api as sm
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True, as_frame=True)
model = sm.OLS(y, sm.add_constant(X[["bmi", "bp", "s5", "age", "sex"]])).fit()
print(model.summary().tables[1])
print("\nR² =", round(model.rsquared, 3), "| adj R² =", round(model.rsquared_adj, 3))
print("significant at 5%:", list(model.pvalues[model.pvalues < 0.05].index.drop("const")))
