import joblib
import pandas as pd
from sklearn.cluster import KMeans

from src.utils.io import read_raw_csv, ensure_dirs, MODELS_DIR
from src.utils.preprocess import standardize

FEATURES = ["confirmed", "deceased", "released", "population", "population_kmsquare"]

def main(k=3):
    ensure_dirs()
    df = read_raw_csv("province.csv", encoding="latin-1")

    X_scaled, mu, sigma = standardize(df, FEATURES)

    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    labels = km.fit_predict(X_scaled.values)

    joblib.dump(km, MODELS_DIR / "clustering_kmeans.joblib")
    joblib.dump(
        {"features": FEATURES, "mean": mu, "std": sigma},
        MODELS_DIR / "clustering_scaler.joblib",
    )

    out = df[["province_name"] + FEATURES].copy()
    out["cluster"] = labels
    out.to_csv("outputs/tables/province_clusters.csv", index=False)

if __name__ == "__main__":
    main()
