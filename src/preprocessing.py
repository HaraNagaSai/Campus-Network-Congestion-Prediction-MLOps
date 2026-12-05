
"""
Data preprocessing for Campus Network Congestion Prediction.
"""

from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

TARGET_COLUMN = "congestion_label"

REQUIRED_COLUMNS = [
    "record_id",
    "condition",
    "concurrent_users",
    "bandwidth_capacity_mbps",
    "current_bandwidth_usage_mbps",
    "video_streaming_users",
    "download_users",
    "browsing_users",
    "exam_platform_users",
    "scheduled_exam_next_hour",
    "scheduled_exam_sessions_next_hour",
    "next_hour_utilization_pct",
    TARGET_COLUMN,
]


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate the structure and values of a generated dataset."""

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not df["record_id"].is_unique:
        raise ValueError("record_id values must be unique.")

    if (df["bandwidth_capacity_mbps"] <= 0).any():
        raise ValueError("Bandwidth capacity must be positive.")

    if not df[TARGET_COLUMN].isin(
        ["Normal", "Congested"]
    ).all():
        raise ValueError("Invalid congestion labels.")

    expected_labels = (
        df["next_hour_utilization_pct"] >= 80.0
    ).map({True: "Congested", False: "Normal"})

    if not (
        expected_labels == df[TARGET_COLUMN]
    ).all():
        raise ValueError(
            "Target labels do not match the 80% threshold."
        )


def load_and_preprocess(filename: str) -> pd.DataFrame:
    """Load a CSV dataset and perform basic validation."""

    file_path = PROCESSED_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    validate_dataset(df)

    # Remove duplicate rows if any are present.
    df = df.drop_duplicates().reset_index(drop=True)

    return df


def preprocess_training_datasets() -> None:
    """Validate and save the V1 and V2 training datasets."""

    for version in ["v1", "v2"]:
        filename = f"train_{version}.csv"

        df = load_and_preprocess(filename)

        output_path = (
            PROCESSED_DIR / f"preprocessed_{version}.csv"
        )

        df.to_csv(output_path, index=False)

        print(
            f"{version.upper()} preprocessing completed: "
            f"{len(df)} records"
        )
        print(f"Saved: {output_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    preprocess_training_datasets()
