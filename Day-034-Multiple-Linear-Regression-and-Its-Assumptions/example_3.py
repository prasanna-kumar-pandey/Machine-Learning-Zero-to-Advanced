# Day 034 · Multiple Linear Regression and Its Assumptions — Checking assumptions: VIF, normality and constant variance
# Run: python example_3.py

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True, as_frame=True)
Xc = sm.add_constant(X)
vif = pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])], index=X.columns)
print("VIF (above 10 = severe multicollinearity):\n", vif.sort_values(ascending=False).round(1).head(4).to_string())
res = sm.OLS(y, Xc).fit()
print("Shapiro normality p of residuals:", round(stats.shapiro(res.resid).pvalue, 4))
print("Breusch-Pagan heteroscedasticity p:", round(het_breuschpagan(res.resid, Xc)[1], 4), "(p < 0.05 -> unequal variance)")
print("s1 and s2 are highly collinear: corr =", X.s1.corr(X.s2).round(3), "-> drop one or use Ridge")
