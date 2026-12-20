from pathlib import Path
from typing import Tuple
import pandas as pd
from sklearn.datasets import load_wine


def load_dataset(save_path: str = "data/dataset.csv") -> Tuple[pd.DataFrame, pd.Series]:
    """Завантажує датасет Wine з scikit-learn та зберігає його у CSV."""
    wine = load_wine(as_frame=True)
    X = wine.data.copy()
    y = wine.target.copy()

    df = X.copy()
    df["target"] = y

    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)

    return X, y