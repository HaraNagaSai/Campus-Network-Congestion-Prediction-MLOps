
"""
SQLite Feature Store for Campus Network Congestion Prediction.

Stores engineered training and held-out features,
along with a registry describing each feature.
"""

import sqlite3
from pathlib import Path

import pandas as pd

from src.feature_engineering import (
    MODEL_FEATURES,
    engineer_features,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RAW_DIR = ROOT_DIR / "data" / "raw"

FEATURE_STORE_DIR = ROOT_DIR / "data" / "feature_store"
DB_PATH = FEATURE_STORE_DIR / "campus_features.db"

TARGET_COLUMN = "congestion_label"


FEATURE_DESCRIPTIONS = {
    "concurrent_users": "Number of users currently connected",
    "bandwidth_capacity_mbps": "Total available network bandwidth",
    "current_bandwidth_usage_mbps": "Current bandwidth consumption",
    "video_streaming_users": "Users streaming video",
    "download_users": "Users downloading files",
    "browsing_users": "Users browsing websites",
    "exam_platform_users": "Users currently using exam platforms",
    "scheduled_exam_next_hour": "Whether an exam is scheduled next hour",
    "scheduled_exam_sessions_next_hour": "Expected exam sessions next hour",
    "current_utilization_pct": "Current network utilization percentage",
    "users_per_100_mbps": "Number of users per 100 Mbps",
    "video_user_ratio": "Proportion of users streaming video",
    "download_user_ratio": "Proportion of users downloading files",
    "exam_user_ratio": "Proportion of users using exam platforms",
    "high_bandwidth_users": "Combined video, download and exam users",
}


def prepare_feature_data(
    filename: str,
    dataset_version: str,
    split: str,
) -> pd.DataFrame:
    """Load source data and generate the feature-store records."""

    if split == "heldout":
        input_path = RAW_DIR / filename
    else:
        input_path = PROCESSED_DIR / filename

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}"
        )

    source_df = pd.read_csv(input_path)

    engineered_df = engineer_features(source_df)

    # Keep only identifiers, approved model features and target.
    stored_df = engineered_df[
        ["record_id"] + MODEL_FEATURES + [TARGET_COLUMN]
    ].copy()

    stored_df.insert(0, "dataset_version", dataset_version)
    stored_df.insert(1, "split", split)

    return stored_df


def create_feature_registry(connection: sqlite3.Connection) -> None:
    """Create a registry describing all stored features."""

    connection.execute("""
        CREATE TABLE IF NOT EXISTS feature_registry (
            feature_name TEXT PRIMARY KEY,
            data_type TEXT NOT NULL,
            description TEXT NOT NULL,
            is_model_input INTEGER NOT NULL
        )
    """)

    registry_records = []

    for feature in MODEL_FEATURES:
        registry_records.append((
            feature,
            "FLOAT",
            FEATURE_DESCRIPTIONS[feature],
            1,
        ))

    registry_records.append((
        TARGET_COLUMN,
        "TEXT",
        "Prediction target: Normal or Congested",
        0,
    ))

    connection.executemany("""
        INSERT OR REPLACE INTO feature_registry
        (feature_name, data_type, description, is_model_input)
        VALUES (?, ?, ?, ?)
    """, registry_records)


def create_feature_table(connection: sqlite3.Connection) -> None:
    """Create the central feature-values table."""

    feature_columns = ",\n".join(
        f'"{feature}" REAL NOT NULL'
        for feature in MODEL_FEATURES
    )

    connection.execute(f"""
        CREATE TABLE IF NOT EXISTS feature_values (
            dataset_version TEXT NOT NULL,
            split TEXT NOT NULL,
            record_id TEXT NOT NULL,
            {feature_columns},
            congestion_label TEXT NOT NULL,
            PRIMARY KEY (dataset_version, split, record_id)
        )
    """)


def save_feature_data(
    connection: sqlite3.Connection,
    df: pd.DataFrame,
) -> None:
    """Insert feature records into SQLite."""

    columns = (
        ["dataset_version", "split", "record_id"]
        + MODEL_FEATURES
        + [TARGET_COLUMN]
    )

    placeholders = ", ".join(["?"] * len(columns))

    column_names = ", ".join(
        f'"{column}"' for column in columns
    )

    # Replace an existing version/split before inserting.
    dataset_version = df["dataset_version"].iloc[0]
    split = df["split"].iloc[0]

    connection.execute("""
        DELETE FROM feature_values
        WHERE dataset_version = ? AND split = ?
    """, (dataset_version, split))

    records = list(
        df[columns].itertuples(index=False, name=None)
    )

    connection.executemany(
        f"""
        INSERT INTO feature_values ({column_names})
        VALUES ({placeholders})
        """,
        records,
    )


def build_feature_store() -> None:
    """Build the SQLite feature store from all datasets."""

    FEATURE_STORE_DIR.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("train_v1.csv", "V1", "train"),
        ("train_v2.csv", "V2", "train"),
        ("heldout.csv", "V1_V2_COMMON", "heldout"),
    ]

    with sqlite3.connect(DB_PATH) as connection:
        create_feature_registry(connection)
        create_feature_table(connection)

        for filename, version, split in datasets:
            feature_df = prepare_feature_data(
                filename,
                version,
                split,
            )

            save_feature_data(connection, feature_df)

            print(
                f"Stored {len(feature_df)} records: "
                f"{version} / {split}"
            )

        connection.commit()

    print("\nFEATURE STORE CREATED SUCCESSFULLY")
    print(f"Database: {DB_PATH.relative_to(ROOT_DIR)}")


def verify_feature_store() -> None:
    """Display stored record counts and registered features."""

    with sqlite3.connect(DB_PATH) as connection:
        print("\nStored dataset counts:")

        counts = pd.read_sql_query("""
            SELECT dataset_version, split, COUNT(*) AS records
            FROM feature_values
            GROUP BY dataset_version, split
            ORDER BY dataset_version, split
        """, connection)

        print(counts.to_string(index=False))

        print("\nFeature registry:")

        registry = pd.read_sql_query("""
            SELECT feature_name, data_type, is_model_input
            FROM feature_registry
            ORDER BY is_model_input DESC, feature_name
        """, connection)

        print(registry.to_string(index=False))

        model_input_count = (
            registry["is_model_input"] == 1
        ).sum()

        print(
            f"\nRegistered model input features: "
            f"{model_input_count}"
        )


if __name__ == "__main__":
    build_feature_store()
    verify_feature_store()
