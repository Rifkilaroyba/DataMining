import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# PROJECT_ROOT = ...\covid-19
PROJECT_ROOT = Path(__file__).resolve().parents[3]

st.title("Clustering Provinsi (KMeans)")

# path yang BENAR (dataset di root, bukan di dalam src)
prov_path = PROJECT_ROOT / "dataset" / "province.csv"
km_path = PROJECT_ROOT / "models" / "clustering_kmeans.joblib"
scaler_path = PROJECT_ROOT / "models" / "clustering_scaler.joblib"

st.write(f"Path province.csv: {prov_path}")  # debug: tampilkan path di halaman

prov = pd.read_csv(prov_path, encoding="latin-1")
km = joblib.load(km_path)
scaler = joblib.load(scaler_path)

feats = scaler["features"]
X = prov[feats].fillna(0)
X_scaled = (X - scaler["mean"]) / scaler["std"]

prov_out = prov[["province_name"] + feats].copy()
prov_out["cluster"] = km.predict(X_scaled.values)

st.dataframe(prov_out.sort_values("cluster"), use_container_width=True)
st.bar_chart(prov_out["cluster"].value_counts().sort_index())
