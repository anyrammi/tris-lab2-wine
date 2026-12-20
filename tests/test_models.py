"""Unit-тести для перевірки підготовки даних та навчання моделей."""

from sklearn.metrics import accuracy_score
from src.data_loader import load_dataset
from src.models import train_logistic_regression, train_random_forest
from src.preprocessor import preprocess_data


def test_dataset_dimensions():
    """Перевіряє розмірність датасету Wine та розбиття на train/test."""
    X, y = load_dataset()
    assert X.shape == (178, 13)
    assert y.shape == (178,)

    X_train, X_test, y_train, y_test, _ = preprocess_data(X, y, test_size=0.2, random_state=42)
    assert len(X_train) + len(X_test) == len(X)
    assert len(y_train) + len(y_test) == len(y)


def test_random_forest_training_and_accuracy():
    """Перевіряє навчання Random Forest та точність вище 0.5."""
    X, y = load_dataset()
    X_train, X_test, y_train, y_test, _ = preprocess_data(X, y, test_size=0.2, random_state=42)

    model = train_random_forest(X_train, y_train, n_estimators=100, random_state=42)
    y_pred = model.predict(X_test)

    assert len(y_pred) == len(y_test)
    assert accuracy_score(y_test, y_pred) > 0.5


def test_logistic_regression_training_and_accuracy():
    """Перевіряє навчання Logistic Regression та точність вище 0.5."""
    X, y = load_dataset()
    X_train, X_test, y_train, y_test, _ = preprocess_data(X, y, test_size=0.2, random_state=42)

    model = train_logistic_regression(X_train, y_train, C=1.0, random_state=42)
    y_pred = model.predict(X_test)

    assert len(y_pred) == len(y_test)
    assert accuracy_score(y_test, y_pred) > 0.5