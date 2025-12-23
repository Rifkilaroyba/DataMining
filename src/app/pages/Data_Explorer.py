import streamlit as st
import pandas as pd
from pathlib import Path

# Fungsi baca CSV dengan cache dan encoding aman
@st.cache_data
def load_csv(path: Path, encoding: str = "utf-8") -> pd.DataFrame:
    return pd.read_csv(path, encoding=encoding)

st.title("Data Explorer")

# Tentukan root project (..../covid-19) dari posisi file ini (src/app/pages)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = PROJECT_ROOT / "dataset"

# Pilih file
file = st.selectbox(
    "Pilih dataset",
    ["cases.csv", "patient.csv", "province.csv"],
    index=2  # default province
)

# Bangun path lengkap
path = DATASET_DIR / file

# Atur encoding per file (province biasanya bukan UTF-8)
if file == "province.csv":
    encoding = "latin-1"
else:
    encoding = "utf-8"

# Info path (buat debugging, boleh dihapus nanti)
st.caption(f"Path file: {path} (encoding: {encoding})")

# Baca dan tampilkan data
df = load_csv(path, encoding)
st.dataframe(df, use_container_width=True)
st.write("Rows:", len(df), "Cols:", len(df.columns))
