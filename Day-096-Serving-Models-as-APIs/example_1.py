# Day 096 · Serving Models as APIs — A prediction API with the standard library (runs anywhere)
# Run: python example_1.py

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
