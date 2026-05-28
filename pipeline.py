import os
from pathlib import Path
import pandas as pd
from joblib import load
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent


def load_data(filename: str) -> pd.DataFrame:
    path = BASE_DIR / "data" / filename
    return pd.read_csv(path)


def load_model(model_path: str):
    path = BASE_DIR / model_path
    return load(path)


def main():
    load_dotenv(BASE_DIR / ".env")
    healthy = load_data("healthy_data.csv")
    drifted = load_data("drifted_data.csv")
    model_path = os.getenv("MODEL_PATH", "models/production_model.joblib")
    print(f"Loaded healthy data: {healthy.shape}")
    print(f"Loaded drifted data: {drifted.shape}")
    print(f"Using model path: {model_path}")
    # Add monitoring, drift detection, and remediation logic here.


if __name__ == "__main__":
    main()
