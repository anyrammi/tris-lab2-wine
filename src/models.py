from typing import Dict, List
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def train_random_forest(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int = 100,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Навчає модель Random Forest на переданих ознаках X та цільовій змінній y.

    Args:
        X: Матриця ознак для навчання.
        y: Вектор цільових класів.
        n_estimators: Кількість дерев у лісі.
        random_state: Фіксований seed для відтворюваності результатів.

    Returns:
        Навчений об'єкт RandomForestClassifier.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
    )
    model.fit(X, y)
    return model


def train_logistic_regression(
    X: pd.DataFrame,
    y: pd.Series,
    C: float = 1.0,
    random_state: int = 42,
) -> LogisticRegression:
    """Навчає модель Logistic Regression на переданих ознаках X та цільовій змінній y.

    Args:
        X: Матриця ознак для навчання.
        y: Вектор цільових класів.
        C: Обернений коефіцієнт регуляризації.
        random_state: Фіксований seed для відтворюваності результатів.

    Returns:
        Навчений об'єкт LogisticRegression.
    """
    model = LogisticRegression(
        C=C,
        max_iter=1000,
        random_state=random_state,
    )
    model.fit(X, y)
    return model


def evaluate_hyperparameters(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, List[Dict[str, float]]]:
    """Досліджує вплив n_estimators (10, 50, 100) для RF та C (0.01, 0.1, 1) для LR."""
    rf_exp: List[Dict[str, float]] = []
    for n_trees in [10, 50, 100]:
        rf = train_random_forest(X_train, y_train, n_estimators=n_trees)
        acc = accuracy_score(y_test, rf.predict(X_test))
        rf_exp.append({"n_estimators": n_trees, "accuracy": round(float(acc), 4)})

    lr_exp: List[Dict[str, float]] = []
    for c_val in [0.01, 0.1, 1]:
        lr = train_logistic_regression(X_train, y_train, C=c_val)
        acc = accuracy_score(y_test, lr.predict(X_test))
        lr_exp.append({"C": c_val, "accuracy": round(float(acc), 4)})

    return {"random_forest": rf_exp, "logistic_regression": lr_exp}