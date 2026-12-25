# Day 095 · Saving, Loading and Versioning Models — joblib: save the WHOLE pipeline, with metadata
# Run: python example_1.py

import json
import os
import platform
from datetime import date
import joblib
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer(as_frame=True)
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(data.data, data.target)
os.makedirs("models", exist_ok=True)
joblib.dump(pipe, "models/cancer_v1.joblib")
meta = {"model": "cancer_v1", "trained_on": str(date.today()), "train_accuracy": round(pipe.score(data.data, data.target), 4),
        "features": list(data.data.columns), "sklearn": sklearn.__version__, "python": platform.python_version()}
with open("models/cancer_v1.json", "w") as f:
    json.dump(meta, f, indent=1)
loaded = joblib.load("models/cancer_v1.joblib")
print("reloaded prediction:", loaded.predict(data.data.iloc[:3]).tolist(), "| file size:", os.path.getsize("models/cancer_v1.joblib"), "bytes")
print("metadata:", {k: v for k, v in meta.items() if k != "features"})
for f in os.listdir("models"):
    os.remove(f"models/{f}")
os.rmdir("models")
