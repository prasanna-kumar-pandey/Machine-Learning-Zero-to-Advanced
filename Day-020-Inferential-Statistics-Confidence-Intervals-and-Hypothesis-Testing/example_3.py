# Day 020 · Inferential Statistics: Confidence Intervals and Hypothesis Testing — Chi-square test of independence and an A/B test
# Run: python example_3.py

import numpy as np
from scipy import stats

#                 clicked, not clicked
table = np.array([[120, 880],     # old button (A)
                  [165, 835]])    # new button (B)
chi2, p, dof, expected = stats.chi2_contingency(table)
print(f"chi2={chi2:.2f}, p={p:.4f}, dof={dof}")
print("click rates: A =", table[0, 0] / table[0].sum(), "| B =", table[1, 0] / table[1].sum())
print("Decision:", "B is significantly better -> ship it" if p < 0.05 else "no significant difference")
print("expected counts if there were no effect:\n", expected.round(1))
