# Day 096 · Serving Models as APIs — A FastAPI app (tested with TestClient if FastAPI is installed)
# Run: python example_2.py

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
