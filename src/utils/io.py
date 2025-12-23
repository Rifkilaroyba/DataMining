from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"   # disesuaikan dengan nama folder kamu
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

def read_raw_csv(filename: str, **kwargs) -> pd.DataFrame:
    path = DATASET_DIR / filename
    return pd.read_csv(path, **kwargs)

def ensure_dirs():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
