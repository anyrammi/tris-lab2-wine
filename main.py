import pandas as pd
import joblib
"Крок 1"
from src.data_loader import load_dataset
from src.preprocessor import preprocess_data
"Крок 2"
from src.models import evaluate_hyperparameters, train_logistic_regression, train_random_forest
"Крок 3-5"
from src.evaluator import build_comparison_table, evaluate_model, plot_model_comparison, run_kmeans_clustering
"Крок 6"
from pathlib import Path


"Крок 1"
X, y = load_dataset()
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Класи:", y.value_counts().to_dict())

X_train, X_test, y_train, y_test, _ = preprocess_data(X, y)
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

"Крок 2"
rf_model = train_random_forest(X_train, y_train, n_estimators=100, random_state=42)
lr_model = train_logistic_regression(X_train, y_train, C=1.0, random_state=42)

exp_results = evaluate_hyperparameters(X_train, y_train, X_test, y_test)
print("\nRandom Forest (n_estimators):")
for item in exp_results["random_forest"]:
    print(f"  n_estimators={item['n_estimators']} -> accuracy={item['accuracy']}")

print("\nLogistic Regression (C):")
for item in exp_results["logistic_regression"]:
    print(f"  C={item['C']} -> accuracy={item['accuracy']}")
    
"Крок 3"
rf_metrics, rf_cm = evaluate_model(
    rf_model, X_test, y_test, model_name="Random Forest", save_cm_path="reports/cm_rf.png"
)
lr_metrics, lr_cm = evaluate_model(
    lr_model, X_test, y_test, model_name="Logistic Regression", save_cm_path="reports/cm_lr.png"
)

comparison_df = build_comparison_table(rf_metrics, lr_metrics)
print("\nПорівняння моделей:")
print(comparison_df.to_string(index=False))

print("\nМатриця плутанини (Random Forest):")
print(rf_cm)

print("\nМатриця плутанини (Logistic Regression):")
print(lr_cm)

plot_model_comparison(comparison_df, save_path="reports/models_comparison.png")

"Крок 4-5"
X_scaled_all = pd.concat([X_train, X_test]).sort_index()
clustering_df, _ = run_kmeans_clustering(X_scaled_all, optimal_k=3, save_dir="reports")
print("\nКластеризація K-means (k=2..10):")
print(clustering_df.to_string(index=False))

"Крок 6"
models_dir = Path("models")
models_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(rf_model, models_dir / "model.pkl")
print("\nМодель збережено у models/model.pkl")