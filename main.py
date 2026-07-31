"""
main.py
-------
Airport Luggage Handling System - Use Case 1
Predicting jams and collisions at the transfer point where three counter
belts merge onto the common belt.

Run with:
    python main.py

Produces:
    outputs/metrics_RandomForest.txt
    outputs/metrics_LogisticRegression.txt
    outputs/figures/*.png
"""

import os
import joblib

from src.data_loader import load_data
from src.preprocessing import (
    clean_data,
    engineer_features,
    get_feature_target,
    get_categorical_numeric_columns,
)
from src.train_model import (
    build_random_forest_pipeline,
    build_logistic_regression_pipeline,
    split_data,
)
from src.evaluate import evaluate_model, plot_feature_importance
from src.visualize import (
    plot_class_balance,
    plot_gap_by_jam,
    plot_rigidity_weight_by_jam,
    plot_correlation_heatmap,
)

DATA_PATH = os.path.join("data", "luggage_dataset.csv")
OUTPUT_DIR = "outputs"


def main():
    os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

    # 1. Load
    df = load_data(DATA_PATH)

    # 2. Clean
    df = clean_data(df)

    # 3. EDA (optional visualizations supporting the results)
    print("[main] Generating EDA plots...")
    plot_class_balance(df, OUTPUT_DIR)
    plot_gap_by_jam(df, OUTPUT_DIR)
    plot_rigidity_weight_by_jam(df, OUTPUT_DIR)

    # 4. Feature engineering
    df = engineer_features(df)

    # 5. Build X / y (leakage columns and identifiers removed - see preprocessing.py)
    X, y = get_feature_target(df)
    categorical_cols, numeric_cols = get_categorical_numeric_columns(X)
    print(f"[main] Using {len(categorical_cols)} categorical + {len(numeric_cols)} numeric features")

    plot_correlation_heatmap(X[numeric_cols], OUTPUT_DIR)

    # 6. Train/test split (stratified, since jam_event is rare: ~0.6%)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"[main] Train size: {len(X_train)}, Test size: {len(X_test)}")
    print(f"[main] Jam rate - train: {y_train.mean():.4%}, test: {y_test.mean():.4%}")

    # 7. Train models
    print("[main] Training Random Forest (primary model)...")
    rf_pipe = build_random_forest_pipeline(categorical_cols, numeric_cols)
    rf_pipe.fit(X_train, y_train)

    print("[main] Training Logistic Regression (baseline model)...")
    lr_pipe = build_logistic_regression_pipeline(categorical_cols, numeric_cols)
    lr_pipe.fit(X_train, y_train)

    # 8. Evaluate
    print("[main] Evaluating models...")
    rf_metrics = evaluate_model("RandomForest", rf_pipe, X_test, y_test, OUTPUT_DIR)
    lr_metrics = evaluate_model("LogisticRegression", lr_pipe, X_test, y_test, OUTPUT_DIR)

    plot_feature_importance(rf_pipe, OUTPUT_DIR)

    # 9. Save the best model (Random Forest, chosen algorithm) for reuse
    joblib.dump(rf_pipe, f"{OUTPUT_DIR}/jam_prediction_random_forest_model.joblib")

    print("\n[main] Done. Summary:")
    print(f"  Random Forest      -> ROC-AUC: {rf_metrics['roc_auc']:.4f}, PR-AUC: {rf_metrics['pr_auc']:.4f}")
    print(f"  Logistic Regression-> ROC-AUC: {lr_metrics['roc_auc']:.4f}, PR-AUC: {lr_metrics['pr_auc']:.4f}")
    print(f"\nAll figures saved to '{OUTPUT_DIR}/figures/'")
    print(f"Metrics saved to '{OUTPUT_DIR}/metrics_*.txt'")
    print(f"Trained model saved to '{OUTPUT_DIR}/jam_prediction_random_forest_model.joblib'")


if __name__ == "__main__":
    main()
