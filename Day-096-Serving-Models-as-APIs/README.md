# Day 096 · Serving Models as APIs

_MLOps and Career_

## From notebook to product
Wrap the model in a **web API** so any app (a website, mobile app or SCADA system) can get predictions over HTTP.

## FastAPI: the modern standard
```python
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load("model.joblib")          # load ONCE at startup

class Input(BaseModel):
    temp: float
    hour: int

@app.post("/predict")
def predict(inp: Input):
    return {"load_mw": float(model.predict([[inp.temp, inp.hour]])[0])}
```
Run it with `uvicorn app:app --reload`, then open `/docs` for interactive Swagger documentation.

## Production checklist
Input validation (Pydantic), a `/health` endpoint, logging every request and response, model versions in responses, batch endpoints, timeouts, Docker, autoscaling, authentication.

## Other ways to deploy
Streamlit or Gradio for demos, serverless (AWS Lambda), batch scoring jobs, edge and mobile (ONNX, TFLite), BentoML, TorchServe, KServe.

## Examples

### Example 1: A prediction API with the standard library (runs anywhere)  ([`example_1.py`](example_1.py))

```python
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import Request, urlopen
import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
temp, hour = rng.uniform(15, 45, 500), rng.integers(0, 24, 500)
load = 120 + 6 * temp + 40 * np.sin((hour - 7) / 24 * 2 * np.pi) + rng.normal(0, 8, 500)
features = lambda t, h: [t, np.sin((h - 7) / 24 * 2 * np.pi)]
MODEL = LinearRegression().fit([features(t, h) for t, h in zip(temp, hour)], load)
VERSION = "load-model-1.0"

class API(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        self._send(200, {"status": "ok", "model": VERSION}) if self.path == "/health" else self._send(404, {"error": "not found"})
    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            t, h = float(body["temp"]), int(body["hour"])
            if not (-10 <= t <= 55 and 0 <= h <= 23):
                raise ValueError("temp must be in [-10, 55] and hour in [0, 23]")
            self._send(200, {"load_mw": round(float(MODEL.predict([features(t, h)])[0]), 1), "model": VERSION})
        except (KeyError, ValueError, json.JSONDecodeError) as e:
            self._send(422, {"error": str(e)})
    def log_message(self, *a): pass

server = HTTPServer(("127.0.0.1", 0), API); port = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()
def call(path, payload=None):
    req = Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(payload).encode() if payload else None, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req) as r: return r.status, json.loads(r.read())
    except Exception as e: return e.code, json.loads(e.read())
print("GET /health ->", call("/health"))
print("POST /predict ->", call("/predict", {"temp": 40, "hour": 19}))
print("POST /predict (bad input) ->", call("/predict", {"temp": 99, "hour": 30}))
server.shutdown()
```

### Example 2: A FastAPI app (tested with TestClient if FastAPI is installed)  ([`example_2.py`](example_2.py))

```python
import joblib, os
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

iris = load_iris()
joblib.dump(RandomForestClassifier(random_state=0).fit(iris.data, iris.target), "iris.joblib")
try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from pydantic import BaseModel, Field

    app = FastAPI(title="Iris classifier")
    model = joblib.load("iris.joblib")

    class Flower(BaseModel):
        sepal_length: float = Field(gt=0, lt=10)
        sepal_width: float = Field(gt=0, lt=10)
        petal_length: float = Field(gt=0, lt=10)
        petal_width: float = Field(gt=0, lt=10)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def predict(f: Flower):
        x = [[f.sepal_length, f.sepal_width, f.petal_length, f.petal_width]]
        proba = model.predict_proba(x)[0]
        return {"species": str(iris.target_names[proba.argmax()]), "confidence": round(float(proba.max()), 3)}

    client = TestClient(app)
    print(client.get("/health").json())
    print(client.post("/predict", json={"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3}).json())
    print("validation error status:", client.post("/predict", json={"sepal_length": -1, "sepal_width": 3, "petal_length": 1, "petal_width": 1}).status_code)
    print("Run for real with: uvicorn app:app --reload   then open http://127.0.0.1:8000/docs")
except ImportError:
    print("pip install fastapi uvicorn httpx  -> then this example runs a real FastAPI app with automatic /docs")
os.remove("iris.joblib")
```

### Example 3: A batch scoring job and a Streamlit app template  ([`example_3.py`](example_3.py))

```python
import io
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

rng = np.random.default_rng(0)
train = pd.DataFrame({"temp": rng.uniform(15, 45, 400), "hour": rng.integers(0, 24, 400)})
train["load"] = 120 + 6 * train.temp + 40 * np.sin((train.hour - 7) / 24 * 2 * np.pi) + rng.normal(0, 8, 400)
model = RandomForestRegressor(n_estimators=100, random_state=0).fit(train[["temp", "hour"]], train.load)

tomorrow = pd.DataFrame({"hour": range(24), "temp": 28 + 8 * np.sin((np.arange(24) - 9) / 24 * 2 * np.pi)})
tomorrow["predicted_load_mw"] = model.predict(tomorrow[["temp", "hour"]]).round(1)
buf = io.StringIO(); tomorrow.to_csv(buf, index=False)
print("batch job output (first 5 rows of the CSV):\n" + "\n".join(buf.getvalue().splitlines()[:6]))
print("peak hour:", int(tomorrow.loc[tomorrow.predicted_load_mw.idxmax(), "hour"]))
STREAMLIT_APP = '''import streamlit as st, joblib
model = joblib.load("load_model.joblib")
st.title("⚡ Load Forecaster")
temp = st.slider("Temperature °C", 10, 50, 30)
hour = st.slider("Hour", 0, 23, 18)
st.metric("Predicted load", f"{model.predict([[temp, hour]])[0]:.1f} MW")'''
print("\nStreamlit demo app (save as app.py, then run: streamlit run app.py):\n" + STREAMLIT_APP)
```

## Practice

1. Turn your best course project into a FastAPI service with `/predict` and `/health`.
2. Write a Dockerfile for the API (`FROM python:3.12-slim`, `pip install`, `CMD uvicorn ...`).
3. Build a Gradio demo for a sentiment classifier in under 10 lines.

---

[⬅ Day 095](../Day-095-Saving-Loading-and-Versioning-Models/README.md) · [🏠 Home](../README.md) · [Day 097 ➡](../Day-097-Experiment-Tracking-and-Reproducibility/README.md)
