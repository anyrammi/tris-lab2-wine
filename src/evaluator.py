from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
    save_cm_path: Optional[str] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Обчислює метрики класифікації та зберігає матрицю плутанини."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    metrics: Dict[str, Any] = {
        "Model": model_name,
        "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "Precision": round(
            float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "Recall": round(
            float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "F1-score": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            4,
        ),
    }

    if save_cm_path:
        out_path = Path(save_cm_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Матриця плутанини: {model_name}")
        plt.xlabel("Передбачений клас")
        plt.ylabel("Справжній клас")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()

    return metrics, cm


def build_comparison_table(rf_metrics: Dict[str, Any], lr_metrics: Dict[str, Any]) -> pd.DataFrame:
    """Формує порівняльну таблицю метрик для двох моделей."""
    return pd.DataFrame([rf_metrics, lr_metrics])


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    save_path: str = "reports/models_comparison.png",
) -> None:
    """Будує стовпчикову діаграму порівняння метрик моделей."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    melted = comparison_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
        var_name="Metric",
        value_name="Score",
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model")
    plt.ylim(0, 1.1)
    plt.title("Порівняння моделей класифікації (Wine)")
    plt.xlabel("Метрика")
    plt.ylabel("Значення метрики")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_kmeans_clustering(
    X_scaled: pd.DataFrame,
    k_values: Optional[List[int]] = None,
    optimal_k: int = 3,
    random_state: int = 42,
    save_dir: str = "reports",
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Виконує K-means для k=2..10, будує метод ліктя, Silhouette та PCA."""
    if k_values is None:
        k_values = list(range(2, 11))

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inertias: List[float] = []
    silhouettes: List[float] = []

    for k in k_values:
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        cluster_labels = kmeans.fit_predict(X_scaled)
        inertias.append(float(kmeans.inertia_))
        silhouettes.append(float(silhouette_score(X_scaled, cluster_labels)))

    clustering_df = pd.DataFrame(
        {
            "k": k_values,
            "inertia": [round(val, 2) for val in inertias],
            "silhouette_score": [round(val, 4) for val in silhouettes],
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(k_values, inertias, marker="o")
    axes[0].set_title("Метод ліктя (Elbow Method)")
    axes[0].set_xlabel("Кількість кластерів (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].set_xticks(k_values)

    axes[1].plot(k_values, silhouettes, marker="s")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Кількість кластерів (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(k_values)

    plt.tight_layout()
    plt.savefig(out_dir / "elbow_silhouette.png", dpi=150)
    plt.close()

    best_kmeans = KMeans(n_clusters=optimal_k, n_init=10, random_state=random_state)
    labels = best_kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)

    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="viridis", alpha=0.85)
    plt.title(f"Кластери K-means (k={optimal_k}) у просторі PCA (2 компоненти)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.colorbar(scatter, label="Кластер")
    plt.tight_layout()
    plt.savefig(out_dir / "pca_clusters.png", dpi=150)
    plt.close()

    return clustering_df, labels