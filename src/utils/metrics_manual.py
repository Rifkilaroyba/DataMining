import pandas as pd
import joblib

from src.utils.io import read_raw_csv, ensure_dirs, MODELS_DIR
from src.utils.preprocess import standardize
from src.utils.metrics_manual import (
    confusion_counts,
    classification_metrics_from_counts,
    silhouette_score_manual,
)

def main():
    ensure_dirs()

    # Demo classification manual: isolated vs not (rule age >= 50)
    dfp = read_raw_csv("patient.csv")
    dfp = dfp.dropna(subset=["current_state", "age"]).copy()
    dfp["age"] = pd.to_numeric(dfp["age"], errors="coerce")
    dfp = dfp.dropna(subset=["age"])
    y_true = (dfp["current_state"].astype(str).str.lower() == "isolated").astype(int)
    y_pred = (dfp["age"] >= 50).astype(int)

    TP, TN, FP, FN = confusion_counts(y_true, y_pred, positive_label=1)
    acc, prec, rec, f1 = classification_metrics_from_counts(TP, TN, FP, FN)

    # Demo clustering manual silhouette pakai model
    prov = read_raw_csv("province.csv", encoding="latin-1")
    scaler = joblib.load(MODELS_DIR / "clustering_scaler.joblib")
    km = joblib.load(MODELS_DIR / "clustering_kmeans.joblib")

    feats = scaler["features"]
    X = prov[feats].fillna(0)
    X_scaled, _, _ = standardize(X, feats)
    labels = km.predict(X_scaled.values)
    sil = silhouette_score_manual(X_scaled.values, labels)

    out = pd.DataFrame(
        [
            {
                "TP": TP,
                "TN": TN,
                "FP": FP,
                "FN": FN,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "silhouette_mean": sil,
            }
        ]
    )
    out.to_csv("outputs/tables/manual_metrics.csv", index=False)

if __name__ == "__main__":
    main()
