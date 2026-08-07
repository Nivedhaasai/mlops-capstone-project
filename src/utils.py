"""
Shared helper functions for the project.

Also works as the data prepare step for dvc. Running this file directly
loads the breast cancer dataset and saves it as a csv file, that csv is
what dvc tracks.
"""
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
FEATURES_PATH = MODEL_DIR / "features.json"

CLASS_NAMES = ["malignant", "benign"]


def load_dataset() -> pd.DataFrame:
    """Loads the breast cancer dataset as a dataframe with a target column."""
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    return df


def prepare_data() -> None:
    """Saves the raw dataset to data/dataset.csv, this is the dvc tracked file."""
    DATA_PATH.parent.mkdir(exist_ok=True)
    df = load_dataset()
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved dataset to {DATA_PATH} (shape={df.shape})")


if __name__ == "__main__":
    prepare_data()
