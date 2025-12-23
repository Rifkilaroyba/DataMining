import streamlit as st
import pandas as pd

st.set_page_config(page_title="Dashboard COVID-19", layout="wide")
st.title("Dashboard COVID-19 Kelompok")

# 1. Baca hasil clustering
prov = pd.read_csv("outputs/tables/province_clusters.csv")

st.subheader("Hasil Clustering Provinsi")
st.dataframe(prov, use_container_width=True)

st.subheader("Jumlah Provinsi per Cluster")
cluster_counts = prov["cluster"].value_counts().sort_index()
st.bar_chart(cluster_counts)

# 2. Baca data kasus harian
cases = pd.read_csv("dataset/cases.csv")
cases["date"] = pd.to_datetime(cases["date"], errors="coerce")
cases = cases.sort_values("date")

st.subheader("Kasus Baru dan Akumulasi")
st.line_chart(cases.set_index("date")[["new_confirmed", "acc_confirmed"]])
