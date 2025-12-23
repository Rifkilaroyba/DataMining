import sys
from pathlib import Path

# ====== SETUP PROJECT ROOT ======
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

# ====== IMPORT LIBRARY ======
import streamlit as st
import pandas as pd
import joblib

from src.utils.features import date_features

# ====== MODEL PATH (WAJIB SEBELUM DIPAKAI) ======
MODEL_PATH = PROJECT_ROOT / "models" / "regressor.joblib"

# ====== LOAD MODEL ======
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"Model tidak ditemukan di: {MODEL_PATH}")
        st.stop()
    return joblib.load(MODEL_PATH)

reg = load_model()

# ====== UI ======
st.header("Prediksi Kasus Baru Harian")

date = st.date_input("Tanggal")
acc_tested = st.number_input("Total tes kumulatif", min_value=0.0, value=5000.0)
acc_confirmed = st.number_input("Total positif kumulatif", min_value=0.0, value=1000.0)
acc_negative = st.number_input("Total negatif kumulatif", min_value=0.0, value=4000.0)

if st.button("Hitung prediksi"):
    x = pd.DataFrame([{
        "date": pd.to_datetime(date),
        "acc_tested": acc_tested,
        "acc_confirmed": acc_confirmed,
        "acc_negative": acc_negative,
    }])

    y_hat = float(reg.predict(x)[0])
    st.success(f"Perkiraan kasus baru: {y_hat:.0f}")
