import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.title("Classification Status Pasien")

# tentukan root project dan path model
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "models" / "classifier.joblib"

# load pipeline yang sudah dilatih
pipe = joblib.load(MODEL_PATH)

# ===== INPUT USER =====

age = st.slider("Umur", min_value=0, max_value=100, value=40)
gender = st.selectbox("Gender", ["male", "female"])
province = st.text_input(
    "Provinsi (contoh: DKI Jakarta, Jawa Barat, Banten)",
    value="DKI Jakarta",
)

if st.button("Prediksi status"):
    # susun fitur sama seperti saat training
    x = pd.DataFrame(
        [
            {
                "age": age,
                "gender": gender,
                "province": province,
            }
        ]
    )

    # prediksi kelas
    pred = pipe.predict(x)[0]

    # prediksi probabilitas per kelas
    proba = pipe.predict_proba(x)[0]

    st.subheader("Hasil Prediksi current_state")
    st.success(pred)

    st.subheader("Probabilitas per kelas")
    # tampilkan kelas + probabilitas agar terlihat perubahan saat umur/provinsi diganti
    for cls, p in zip(pipe.classes_, proba):
        st.write(f"{cls}: {p:.3f}")

    st.caption(
        "Coba ubah umur, gender, atau provinsi untuk melihat apakah probabilitas kelas berubah. "
        "Kelas akhir selalu yang probabilitasnya paling besar."
    )
else:
    st.info("Isi input lalu klik tombol **Prediksi status**.")
