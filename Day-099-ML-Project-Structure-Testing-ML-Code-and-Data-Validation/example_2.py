# Day 099 · ML Project Structure, Testing ML Code and Data Validation — Behavioural tests for a model (invariance and directional)
# Run: python example_2.py

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

rng = np.random.default_rng(0)
n = 2000
hours, attendance, roll_no = rng.uniform(0, 10, n), rng.uniform(50, 100, n), rng.integers(1, 500, n)
marks = 20 + 5 * hours + 0.3 * attendance + rng.normal(0, 5, n)
X = np.column_stack([hours, attendance, roll_no])
model = GradientBoostingRegressor(random_state=0).fit(X, marks)

def test_directional_study_hours():
    base = np.array([[4.0, 80, 100]])
    more = base.copy(); more[0, 0] = 8.0
    assert model.predict(more)[0] > model.predict(base)[0], "more study should not lower marks"

def test_invariance_roll_number():
    a, b = np.array([[5.0, 85, 10]]), np.array([[5.0, 85, 450]])
    assert abs(model.predict(a)[0] - model.predict(b)[0]) < 3, "the roll number should not matter much"

def test_minimum_performance():
    assert model.score(X, marks) > 0.8

for test in [test_directional_study_hours, test_invariance_roll_number, test_minimum_performance]:
    try:
        test(); print("PASS", test.__name__)
    except AssertionError as e:
        print("FAIL", test.__name__, "-", e)
print("Save these as tests/test_model.py and run: pytest -v")
