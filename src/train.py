
"""
Model training and MLflow experiment tracking.
Campus Network Congestion Prediction.
"""

import json
import sqlite3
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.pipeline import Pipeline


ROOT_DIR = Path(__file__).resolve().parents[1]

DB_PATH = ROOT_DIR / "data" / "feature_store" / "campus_features.db"
MLRUNS_DIR = ROOT_DIR / "mlruns"
MODEL_DIR = ROOT_DIR / "models"

TARGET_COLUMN = "congestion_label"

FEATURES = [
    "concurrent_users",
    "bandwidth_capacity_mbps",
    "current_bandwidth_usage_mbps",
    "video_streaming_users",
    "download_users",
    "browsing_users",
    "exam_platform_users",
    "scheduled_exam_next_hour",
    "scheduled_exam_sessions_next_hour",
    "current_utilization_pct",
    "users_per_100_mbps",
    "video_user_ratio",
    "download_user_ratio",
    "exam_user_ratio",
    "high_bandwidth_users",
]

RANDOM_STATE = 42


def load_feature_data():
    """Load training and held-out data from SQLite."""

    with sqlite3.connect(DB_PATH) as connection:

        train_v1 = pd.read_sql_query(
            """
            SELECT * FROM feature_values
            WHERE dataset_version = 'V1'
            AND split = 'train'
            """,
            connection,
        )

        train_v2 = pd.read_sql_query(
            """
            SELECT * FROM feature_values
            WHERE dataset_version = 'V2'
            AND split = 'train'
            """,
            connection,
        )

        heldout = pd.read_sql_query(
            """
            SELECT * FROM feature_values
            WHERE dataset_version = 'V1_V2_COMMON'
            AND split = 'heldout'
            """,
            connection,
        )

    return train_v1, train_v2, heldout


def create_model():
    """Create the Random Forest classification pipeline."""

    return Pipeline([
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_split=4,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        )
    ])


def train_experiment(
    version,
    training_data,
    heldout_data,
):
    """Train, evaluate and log one model using MLflow."""

    X_train = training_data[FEATURES]
    y_train = training_data[TARGET_COLUMN]

    X_test = heldout_data[FEATURES]
    y_test = heldout_data[TARGET_COLUMN]

    model = create_model()

    with mlflow.start_run(run_name=f"RandomForest_{version}"):

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            pos_label="Congested",
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            predictions,
            pos_label="Congested",
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            predictions,
            pos_label="Congested",
            zero_division=0,
        )

        # Log experiment parameters.
        mlflow.log_params({
            "model_type": "RandomForestClassifier",
            "dataset_version": version,
            "training_records": len(training_data),
            "heldout_records": len(heldout_data),
            "n_estimators": 300,
            "max_depth": 12,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "number_of_features": len(FEATURES),
        })

        # Log evaluation metrics.
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision_congested": precision,
            "recall_congested": recall,
            "f1_congested": f1,
        })

        # Save model and feature definitions in MLflow.
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
        )

        mlflow.log_dict(
            {"features": FEATURES},
            "feature_list.json",
        )

        # Save a local copy of each trained model.
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        import joblib

        model_path = MODEL_DIR / f"congestion_model_{version.lower()}.joblib"
        joblib.dump(model, model_path)

        print(f"\n{version} MODEL RESULTS")
        print("-" * 40)
        print(f"Training records: {len(training_data)}")
        print(f"Evaluation records: {len(heldout_data)}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")

        print("\nClassification report:")
        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0,
            )
        )

        print(f"Saved model: {model_path.relative_to(ROOT_DIR)}")

        return {
            "version": version,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        }


def main():
    """Run V1 and V2 experiments."""

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Feature store not found: {DB_PATH}"
        )

    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(MLRUNS_DIR.as_uri())

    mlflow.set_experiment(
        "Campus_Network_Congestion_Prediction"
    )

    train_v1, train_v2, heldout = load_feature_data()

    if len(train_v1) != 300:
        raise ValueError("Expected 300 V1 training records.")

    if len(train_v2) != 390:
        raise ValueError("Expected 390 V2 training records.")

    if len(heldout) != 120:
        raise ValueError("Expected 120 held-out records.")

    print("FEATURE STORE DATA LOADED")
    print(f"V1 training records: {len(train_v1)}")
    print(f"V2 training records: {len(train_v2)}")
    print(f"Held-out records: {len(heldout)}")
    print(f"Model input features: {len(FEATURES)}")

    results = []

    results.append(
        train_experiment("V1", train_v1, heldout)
    )

    results.append(
        train_experiment("V2", train_v2, heldout)
    )

    results_df = pd.DataFrame(results)

    reports_dir = ROOT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    results_path = reports_dir / "model_comparison.csv"
    results_df.to_csv(results_path, index=False)

    print("\nMODEL COMPARISON")
    print("=" * 60)
    print(results_df.to_string(index=False))

    print(f"\nComparison saved: {results_path.relative_to(ROOT_DIR)}")
    print("\nMLflow experiment tracking completed.")


if __name__ == "__main__":
    main()
