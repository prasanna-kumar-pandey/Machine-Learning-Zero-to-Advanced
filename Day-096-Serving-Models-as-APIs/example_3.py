# Day 096 · Serving Models as APIs — A batch scoring job and a Streamlit app template
# Run: python example_3.py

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
