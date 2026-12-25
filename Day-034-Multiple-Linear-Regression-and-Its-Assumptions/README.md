# Day 034 · Multiple Linear Regression and Its Assumptions

_Regression_

## The model
`ŷ = b + w₁x₁ + w₂x₂ + … + wₙxₙ = Xw`. Closed form: `w = (XᵀX)⁻¹Xᵀy`.

**Interpreting a coefficient**: the change in y for a 1-unit change in xᵢ, **with the other features held constant**. Standardise the features if you want to compare their importance.

## Assumptions (LINE)
1. **L**inearity: y is linear in the features. Check the residual vs fitted plot.
2. **I**ndependence of the errors (watch out in time series).
3. **N**ormality of the residuals (needed for valid p-values and CIs). Check with a Q-Q plot.
4. **E**qual variance (homoscedasticity). A "funnel" shape in the residuals is bad.
5. No strong **multicollinearity**: check the **VIF**. Above 5–10 is a problem.

## statsmodels vs sklearn
- **statsmodels** gives you the statistical report: p-values, confidence intervals and diagnostics (for inference).
- **sklearn** is for prediction pipelines.

## Examples

### Example 1: Multiple regression with sklearn and standardised coefficients  ([`example_1.py`](example_1.py))

```python
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
scaler = StandardScaler().fit(X_tr)
m = LinearRegression().fit(scaler.transform(X_tr), y_tr)
print("test R²:", round(m.score(scaler.transform(X_te), y_te), 3))
coefs = pd.Series(m.coef_, index=X.columns).sort_values(key=abs, ascending=False)
print("standardised coefficients (effect per 1 SD change):\n", coefs.round(1).to_string())
```

### Example 2: A statsmodels OLS report with p-values  ([`example_2.py`](example_2.py))

```python
import statsmodels.api as sm
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True, as_frame=True)
model = sm.OLS(y, sm.add_constant(X[["bmi", "bp", "s5", "age", "sex"]])).fit()
print(model.summary().tables[1])
print("\nR² =", round(model.rsquared, 3), "| adj R² =", round(model.rsquared_adj, 3))
print("significant at 5%:", list(model.pvalues[model.pvalues < 0.05].index.drop("const")))
```

### Example 3: Checking assumptions: VIF, normality and constant variance  ([`example_3.py`](example_3.py))

```python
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
```

## Practice

1. Drop the feature with the highest VIF, refit, and compare the coefficients.
2. Draw a Q-Q plot of the residuals with `sm.qqplot`.
3. Add an interaction term (bmi × bp) and check whether it's significant.

---

[⬅ Day 033](../Day-033-Simple-Linear-Regression/README.md) · [🏠 Home](../README.md) · [Day 035 ➡](../Day-035-Gradient-Descent-for-Linear-Regression-From-Scratch/README.md)
