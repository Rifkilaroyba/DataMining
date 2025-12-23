import pandas as pd
import numpy as np

def standardize(df: pd.DataFrame, cols):
    """
    Z-score standardization manual: (x - mean) / std.
    df    : DataFrame sumber
    cols  : list nama kolom numerik yang ingin distandardisasi
    """
    x = df[cols].astype(float).copy()
    mu = x.mean()
    sigma = x.std(ddof=0).replace(0, 1.0)  # hindari std = 0
    x = (x - mu) / sigma
    return x, mu, sigma

def safe_to_datetime(s: pd.Series):
    """Konversi kolom waktu menjadi datetime, error jadi NaT."""
    return pd.to_datetime(s, errors="coerce")
