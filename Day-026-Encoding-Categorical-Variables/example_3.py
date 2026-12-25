# Day 026 · Encoding Categorical Variables — Why encoding matters: comparing them in a model
# Run: python example_3.py

import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
import pandas as pd

rng = np.random.default_rng(1)
colour = rng.choice(["red", "green", "blue", "yellow"], 3000)
y = np.isin(colour, ["blue", "yellow"]).astype(int) ^ (rng.random(3000) < 0.1)
X = pd.DataFrame({"colour": colour})
for name, enc in [("ordinal (fake order)", OrdinalEncoder()), ("one-hot", OneHotEncoder())]:
    pipe = make_pipeline(make_column_transformer((enc, ["colour"])), LogisticRegression())
    print(f"{name:<22} accuracy = {cross_val_score(pipe, X, y, cv=5).mean():.3f}")
print("Ordinal codes blue=0, green=1, red=2, yellow=3: {blue, yellow} vs {green, red} can't be split by one threshold")
