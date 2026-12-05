
"""
Model training, MLflow experiment tracking and model registration.
Project: Campus Network Congestion Prediction MLOps.
"""

import sqlite3
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.tracking import MlflowClient

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DB_PATH = ROOT_DIR / "data" / "feature_store" / "campus_features.db"
MLFLOW_DB = ROOT_DIR / "mlflow.db"
MODEL_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

TARGET_COLUMN = "congestion_label"

MODEL_NAME = "CampusNetworkCongestionModel"
EXPERIMENT_NAME = "Campus_Network_Congestion_Prediction"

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


# --------------------------------------------------
# LOAD DATA FROM FEATURE STORE
# --------------------------------------------------

def load_feature_data():
    """Load V1, V2 and common held-out datasets from SQLite."""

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


# --------------------------------------------------
# CREATE MACHINE LEARNING MODEL
# --------------------------------------------------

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


# --------------------------------------------------
# TRAIN AND TRACK ONE MODEL
# --------------------------------------------------

def train_experiment(version, training_data, heldout_data):
    """Train, evaluate and log a model using MLflow."""

    X_train = training_data[FEATURES]
    y_train = training_data[TARGET_COLUMN]

    X_test = heldout_data[FEATURES]
    y_test = heldout_data[TARGET_COLUMN]

    model = create_model()

    with mlflow.start_run(
        run_name=f"RandomForest_{version}"
    ):

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        predictions = model.predict(X_test)

        # Evaluation metrics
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

        # Log parameters
        mlflow.log_params({
            "model_type": "RandomForestClassifier",
            "dataset_version": version,
            "training_records": len(training_data),
            "heldout_records": len(heldout_data),
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "number_of_features": len(FEATURES),
        })

        # Log metrics
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision_congested": precision,
            "recall_congested": recall,
            "f1_congested": f1,
        })

        # Log model artifact
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
        )

        # Log feature definitions
        mlflow.log_dict(
            {"features": FEATURES},
            "feature_list.json",
        )

        # Capture run ID while the run is active
        run_id = mlflow.active_run().info.run_id

        # Save local model
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        model_path = (
            MODEL_DIR / f"congestion_model_{version.lower()}.joblib"
        )

        joblib.dump(model, model_path)

        # Display results
        print(f"\n{version} MODEL RESULTS")
        print("-" * 50)

        print(f"Training records: {len(training_data)}")
        print(f"Evaluation records: {len(heldout_data)}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")

        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0,
            )
        )

        print(
            f"Saved model: {model_path.relative_to(ROOT_DIR)}"
        )

        return {
            "version": version,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "run_id": run_id,
        }


# --------------------------------------------------
# REGISTER BEST MODEL IN MLFLOW MODEL REGISTRY
# --------------------------------------------------

def register_best_model(results):
    """Register the best model and assign champion alias."""

    best_model = max(
        results,
        key=lambda item: (
            item["f1_score"],
            item["accuracy"],
        ),
    )

    print("\nBEST MODEL SELECTION")
    print("=" * 60)

    print(f"Selected model: {best_model['version']}")
    print(f"Accuracy: {best_model['accuracy']:.4f}")
    print(f"F1-score: {best_model['f1_score']:.4f}")

    model_uri = (
        f"runs:/{best_model['run_id']}/model"
    )

    print("\nRegistering model in MLflow Model Registry...")

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME,
    )

    client = MlflowClient()

    # Assign champion alias to the selected version
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=registered_model.version,
    )

    print("\nMLFLOW MODEL REGISTRY")
    print("=" * 60)

    print(f"Registered model: {MODEL_NAME}")
    print(f"Model version: {registered_model.version}")
    print("Model alias: champion")
    print(f"Source run ID: {best_model['run_id']}")

    return registered_model


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():
    """Run training, evaluation, comparison and registration."""

    print("=" * 60)
    print("CAMPUS NETWORK CONGESTION PREDICTION")
    print("MLFLOW TRAINING AND MODEL REGISTRY")
    print("=" * 60)

    # Validate feature store
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Feature store not found: {DB_PATH}"
        )

    # Create required directories
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Configure SQLite-backed MLflow tracking
    mlflow.set_tracking_uri(
        f"sqlite:///{MLFLOW_DB.as_posix()}"
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    # Load feature data
    train_v1, train_v2, heldout = load_feature_data()

    # Validate dataset sizes
    if len(train_v1) != 300:
        raise ValueError(
            "Expected 300 V1 training records."
        )

    if len(train_v2) != 390:
        raise ValueError(
            "Expected 390 V2 training records."
        )

    if len(heldout) != 120:
        raise ValueError(
            "Expected 120 held-out records."
        )

    print("\nFEATURE STORE DATA LOADED")
    print("-" * 50)

    print(f"V1 training records: {len(train_v1)}")
    print(f"V2 training records: {len(train_v2)}")
    print(f"Held-out records: {len(heldout)}")
    print(f"Model input features: {len(FEATURES)}")

    # Train both versions
    results = []

    results.append(
        train_experiment(
            "V1",
            train_v1,
            heldout,
        )
    )

    results.append(
        train_experiment(
            "V2",
            train_v2,
            heldout,
        )
    )

    # Save model comparison report
    results_df = pd.DataFrame(results)

    comparison_path = (
        REPORTS_DIR / "model_comparison.csv"
    )

    results_df.drop(
        columns=["run_id"]
    ).to_csv(
        comparison_path,
        index=False,
    )

    print("\nMODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.drop(
            columns=["run_id"]
        ).to_string(index=False)
    )

    print(
        f"\nComparison saved: "
        f"{comparison_path.relative_to(ROOT_DIR)}"
    )

    # Register the best model
    register_best_model(results)

    print("\nMLFLOW TRAINING AND REGISTRY COMPLETED.")
    print("=" * 60)


if __name__ == "__main__":
    main()
