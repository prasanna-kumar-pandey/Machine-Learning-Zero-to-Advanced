# Day 095 · Saving, Loading and Versioning Models

_MLOps and Career_

## Serialisation options
| Tool | For | Notes |
|------|-----|-------|
| **joblib** | sklearn models and pipelines | efficient with NumPy arrays; the standard for sklearn |
| pickle | any Python object | ⚠️ never load an untrusted file, because it can run code |
| `torch.save(model.state_dict())` | PyTorch | save the **weights**, not the whole object |
| `model.save_model("m.json")` | XGBoost / LightGBM | a native format that's stable across versions |
| **ONNX** | anything → a portable format | fast inference in C++, mobile and the browser |
| skops | sklearn | a safer alternative to pickle |

## Always save these alongside the model
- The **whole pipeline** (preprocessing + model), not just the estimator.
- Library **versions** (sklearn, numpy) and Python's version.
- Feature names and order, and the expected dtypes.
- Training metrics, the date, the data version, and the hyperparameters.

## Model registry
A versioned store of your models (v1, v2...) tagged staging or production. Tools: MLflow Model Registry, Weights & Biases, Hugging Face Hub, or simply cloud storage with a clear folder structure.

## Examples

### Example 1: joblib: save the WHOLE pipeline, with metadata  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: Native formats: XGBoost JSON and PyTorch state_dict  ([`example_2.py`](example_2.py))

```python
import os
import numpy as np
import torch
import xgboost as xgb
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)
booster = xgb.XGBRegressor(n_estimators=50, random_state=0).fit(X, y)
booster.save_model("xgb_model.json")
reloaded = xgb.XGBRegressor(); reloaded.load_model("xgb_model.json")
print("XGBoost JSON round trip identical:", np.allclose(booster.predict(X), reloaded.predict(X)))

net = torch.nn.Sequential(torch.nn.Linear(10, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
torch.save({"state_dict": net.state_dict(), "input_dim": 10, "version": "1.0"}, "net.pt")
ckpt = torch.load("net.pt")
net2 = torch.nn.Sequential(torch.nn.Linear(ckpt["input_dim"], 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
net2.load_state_dict(ckpt["state_dict"])
x = torch.randn(2, 10)
print("PyTorch checkpoint round trip identical:", torch.allclose(net(x), net2(x)), "| version:", ckpt["version"])
os.remove("xgb_model.json"); os.remove("net.pt")
```

### Example 3: Exporting to ONNX for portable inference  ([`example_3.py`](example_3.py))

```python
import os
import torch

model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))
dummy = torch.randn(1, 4)
try:
    torch.onnx.export(model, dummy, "model.onnx", input_names=["features"], output_names=["logits"],
                      dynamic_axes={"features": {0: "batch"}})
    print("exported model.onnx:", os.path.getsize("model.onnx"), "bytes")
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession("model.onnx")
        print("ONNX Runtime output:", sess.run(None, {"features": dummy.numpy()})[0].round(3))
        print("PyTorch output     :", model(dummy).detach().numpy().round(3))
    except ImportError:
        print("pip install onnxruntime  -> to run the exported model without PyTorch")
    os.remove("model.onnx")
except Exception as e:
    print("ONNX export needs: pip install onnx onnxscript  |", type(e).__name__)
```

## Practice

1. Write `save_model(pipe, name, metrics)` that creates `models/<name>/<version>/` with the model and its metadata.
2. Load a model and check that the input columns match the saved feature list before predicting.
3. Export a trained sklearn pipeline to ONNX with `skl2onnx`.

---

[⬅ Day 094](../Day-094-LLMs-Prompting-and-Retrieval-Augmented-Generation-RAG/README.md) · [🏠 Home](../README.md) · [Day 096 ➡](../Day-096-Serving-Models-as-APIs/README.md)
