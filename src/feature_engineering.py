
"""
Feature engineering for Campus Network Congestion Prediction.
"""

from pathlib import Path

import pandas as pd

from src.preprocessing import validate_dataset


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Explicitly define model input features.
# Future utilization and target columns are excluded.
BASE_FEATURES = [
    "concurrent_users",
    "bandwidth_capacity_mbps",
    "current_bandwidth_usage_mbps",
    "video_streaming_users",
    "download_users",
    "browsing_users",
    "exam_platform_users",
    "scheduled_exam_next_hour",
    "scheduled_exam_sessions_next_hour",
]

ENGINEERED_FEATURES = [
    "current_utilization_pct",
    "users_per_100_mbps",
    "video_user_ratio",
    "download_user_ratio",
    "exam_user_ratio",
    "high_bandwidth_users",
]

MODEL_FEATURES = BASE_FEATURES + ENGINEERED_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate model features from validated network data."""

    validate_dataset(df)

    result = df.copy()

    capacity = result["bandwidth_capacity_mbps"].clip(lower=1)
    users = result["concurrent_users"].clip(lower=1)

    result["current_utilization_pct"] = (
        result["current_bandwidth_usage_mbps"] / capacity
    ) * 100

    result["users_per_100_mbps"] = (
        users / capacity
    ) * 100

    result["video_user_ratio"] = (
        result["video_streaming_users"] / users
    )

    result["download_user_ratio"] = (
        result["download_users"] / users
    )

    result["exam_user_ratio"] = (
        result["exam_platform_users"] / users
    )

    result["high_bandwidth_users"] = (
        result["video_streaming_users"]
        + result["download_users"]
        + result["exam_platform_users"]
    )

    # Verify that all expected features exist.
    missing = [
        feature for feature in MODEL_FEATURES
        if feature not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Feature engineering failed: {missing}"
        )

    # Verify that generated model features contain no missing values.
    if result[MODEL_FEATURES].isnull().any().any():
        raise ValueError(
            "Engineered features contain missing values."
        )

    return result


def create_feature_datasets() -> None:
    """Generate and save engineered V1 and V2 datasets."""

    for version in ["v1", "v2"]:
        input_path = (
            PROCESSED_DIR / f"preprocessed_{version}.csv"
        )

        df = pd.read_csv(input_path)

        engineered = engineer_features(df)

        output_path = (
            PROCESSED_DIR / f"features_{version}.csv"
        )

        engineered.to_csv(output_path, index=False)

        print(
            f"{version.upper()} feature engineering completed"
        )
        print(f"Records: {len(engineered)}")
        print(f"Engineered features: {len(MODEL_FEATURES)}")
        print(f"Saved: {output_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    create_feature_datasets()
