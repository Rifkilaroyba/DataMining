import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

from src.utils.io import read_raw_csv, ensure_dirs, MODELS_DIR


def main():
    # pastikan folder models/ sudah ada
    ensure_dirs()

    # baca data mentah pasien
    df = read_raw_csv("patient.csv")

    # buang baris yang tidak lengkap
    df = df.dropna(subset=["current_state", "age", "gender", "province"]).copy()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df.dropna(subset=["age"])

    # fitur dan target
    X = df[["age", "gender", "province"]]
    y = df["current_state"].astype(str)

    # preprocessing: one-hot untuk kategori, age passthrough
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["gender", "province"]),
            ("num", "passthrough", ["age"]),
        ]
    )

    # model
    clf = RandomForestClassifier(
        random_state=42,
        n_estimators=300,
        n_jobs=-1,
    )

    pipe = Pipeline(
        steps=[
            ("prep", preprocess),
            ("model", clf),
        ]
    )

    # split train-test stratified
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # training
    pipe.fit(Xtr, ytr)

    # evaluasi singkat di terminal
    pred = pipe.predict(Xte)
    print(classification_report(yte, pred))

    # simpan model
    model_path = MODELS_DIR / "classifier.joblib"
    joblib.dump(pipe, model_path)
    print(f"Model disimpan ke: {model_path}")


if __name__ == "__main__":
    main()
