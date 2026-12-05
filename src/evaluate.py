
"""
Independent evaluation of V1 and V2 congestion models.
"""

import json
import sqlite3
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


ROOT_DIR = Path(__file__).resolve().parents[1]

DB_PATH = ROOT_DIR / "data" / "feature_store" / "campus_features.db"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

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

TARGET = "congestion_label"
LABELS = ["Normal", "Congested"]


def load_heldout_data():
    """Load common held-out records from SQLite."""

    with sqlite3.connect(DB_PATH) as connection:
        df = pd.read_sql_query(
            """
            SELECT *
            FROM feature_values
            WHERE dataset_version = 'V1_V2_COMMON'
            AND split = 'heldout'
            """,
            connection,
        )

    if len(df) != 120:
        raise ValueError(
            f"Expected 120 held-out records, got {len(df)}"
        )

    return df


def evaluate_model(version, X_test, y_test):
    """Evaluate one saved model."""

    model_path = (
        MODEL_DIR / f"congestion_model_{version.lower()}.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    model = joblib.load(model_path)

    predictions = model.predict(X_test)

    metrics = {
        "version": version,
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                pos_label="Congested",
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                pos_label="Congested",
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                pos_label="Congested",
                zero_division=0,
            )
        ),
    }

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=LABELS,
    )

    report = classification_report(
        y_test,
        predictions,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    return metrics, matrix, report


def main():
    """Evaluate both saved models and save reports."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    heldout = load_heldout_data()

    X_test = heldout[FEATURES]
    y_test = heldout[TARGET]

    all_metrics = []

    for version in ["v1", "v2"]:

        metrics, matrix, report = evaluate_model(
            version.upper(),
            X_test,
            y_test,
        )

        all_metrics.append(metrics)

        print("\n" + "=" * 50)
        print(f"{version.upper()} MODEL EVALUATION")
        print("=" * 50)

        for name, value in metrics.items():
            if name != "version":
                print(f"{name}: {value:.4f}")

        print("\nConfusion Matrix")
        print("Rows = Actual; Columns = Predicted")
        print(pd.DataFrame(
            matrix,
            index=LABELS,
            columns=LABELS,
        ).to_string())

        print("\nClassification Report")
        print(
            classification_report(
                y_test,
                joblib.load(
                    MODEL_DIR
                    / f"congestion_model_{version}.joblib"
                ).predict(X_test),
                labels=LABELS,
                zero_division=0,
            )
        )

        # Save detailed per-model evaluation.
        evaluation = {
            "metrics": metrics,
            "confusion_matrix": matrix.tolist(),
            "confusion_matrix_labels": LABELS,
            "classification_report": report,
            "evaluation_records": len(heldout),
        }

        output_path = (
            REPORT_DIR / f"evaluation_{version}.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                evaluation,
                file,
                indent=4,
            )

        print(f"Saved: {output_path.relative_to(ROOT_DIR)}")

    # Save comparison.
    comparison = pd.DataFrame(all_metrics)

    comparison.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False,
    )

    print("\nFINAL MODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nIndependent model evaluation completed.")


if __name__ == "__main__":
    main()
