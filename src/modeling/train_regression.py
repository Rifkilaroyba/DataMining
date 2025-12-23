import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from src.utils.io import read_raw_csv, ensure_dirs, MODELS_DIR
from src.utils.features import date_features  # HARUS DARI MODULE

def main():
    ensure_dirs()

    df = read_raw_csv("cases.csv")

    y = pd.to_numeric(df["new_confirmed"], errors="coerce")
    X = df[["date", "acc_tested", "acc_confirmed", "acc_negative"]].copy()

    mask = y.notna()
    X = X[mask]
    y = y[mask]

    pre = Pipeline([
        ("date_feat", FunctionTransformer(date_features, validate=False)),
        ("imputer", SimpleImputer(strategy="median")),
    ])

    model = RandomForestRegressor(
        random_state=42,
        n_estimators=500,
        n_jobs=-1
    )

    pipe = Pipeline([
        ("pre", pre),
        ("model", model),
    ])

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)

    print("MAE:", mean_absolute_error(yte, pred))
    print("R2 :", r2_score(yte, pred))

    joblib.dump(pipe, MODELS_DIR / "regressor.joblib")

if __name__ == "__main__":
    main()
