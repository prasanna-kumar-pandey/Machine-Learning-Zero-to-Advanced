# Day 059 · Cross-Validation Strategies — GroupKFold: avoiding leakage when patients repeat
# Run: python example_2.py

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

rng = np.random.default_rng(0)
patients = np.repeat(np.arange(60), 10)                      # 10 scans per patient
patient_signature = rng.normal(size=(60, 5))[patients]       # scans from the same patient look alike
X = patient_signature + rng.normal(0, 0.3, (600, 5))
y = rng.integers(0, 2, 60)[patients]                         # the label doesn't depend on the features at all!
rf = RandomForestClassifier(n_estimators=100, random_state=0)
print("KFold (leaky)  :", cross_val_score(rf, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean().round(3), "<- memorises the patients")
print("GroupKFold     :", cross_val_score(rf, X, y, cv=GroupKFold(5), groups=patients).mean().round(3), "<- honest ≈ 0.5")
