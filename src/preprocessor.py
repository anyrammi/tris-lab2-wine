from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Заповнює пропуски: медіаною для числових ознак, модою для категоріальних."""
    cleaned = df.copy()
    for col in cleaned.columns:
        if cleaned[col].isna().any():
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())
            else:
                mode_val = cleaned[col].mode()
                if not mode_val.empty:
                    cleaned[col] = cleaned[col].fillna(mode_val.iloc[0])
    return cleaned


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Кодує категоріальні змінні за допомогою pd.get_dummies()."""
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if not cat_cols:
        return df.copy()
    return pd.get_dummies(df, columns=cat_cols, drop_first=True)


def preprocess_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    """Очищує, кодує ознаки, ділить на train/test (80/20) і нормалізує через StandardScaler."""
    X_clean = clean_missing_values(X)
    X_encoded = encode_features(X_clean)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler