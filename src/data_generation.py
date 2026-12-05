
"""
Campus Network Congestion Prediction
Synthetic Dataset Generation and Version Management.

V1: Regular campus network usage.
V2: V1 + online examination conditions.

A common held-out dataset is reserved before training.
Both Normal and Congested classes are generated under
regular and examination conditions.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RANDOM_SEED = 42
CONGESTION_THRESHOLD = 80.0

REGULAR_RECORDS = 360
EXAM_RECORDS = 150

REGULAR_HOLDOUT = 60
EXAM_HOLDOUT = 60


# --------------------------------------------------
# DATA GENERATION
# --------------------------------------------------

def generate_condition_data(
    n_records: int,
    condition: str,
    rng: np.random.Generator
) -> pd.DataFrame:

    """Generate synthetic campus network observations."""

    is_exam = condition == "examination"

    # ----------------------------------------------
    # NETWORK CAPACITY AND USERS
    # ----------------------------------------------

    if is_exam:
        capacity = rng.integers(400, 801, n_records)
        users = rng.integers(180, 601, n_records)

    else:
        capacity = rng.integers(450, 901, n_records)
        users = rng.integers(40, 261, n_records)

    # ----------------------------------------------
    # APPLICATION USER DISTRIBUTION
    # ----------------------------------------------

    if is_exam:
        proportions = [
            0.08,
            0.18,
            0.12,
            0.52,
            0.10
        ]

    else:
        proportions = [
            0.18,
            0.12,
            0.50,
            0.00,
            0.20
        ]

    application_counts = np.array([
        rng.multinomial(
            int(user_count),
            proportions
        )
        for user_count in users
    ])

    video_users = application_counts[:, 0]
    download_users = application_counts[:, 1]
    browsing_users = application_counts[:, 2]
    exam_users = application_counts[:, 3]
    other_users = application_counts[:, 4]

    # ----------------------------------------------
    # EXAMINATION SCHEDULE
    # ----------------------------------------------

    scheduled_exam = np.full(
        n_records,
        int(is_exam)
    )

    if is_exam:

        scheduled_sessions = np.maximum(
            exam_users,
            (
                users
                * rng.uniform(0.75, 1.10, n_records)
            ).astype(int)
        )

    else:

        scheduled_sessions = np.zeros(
            n_records,
            dtype=int
        )

    # ----------------------------------------------
    # CURRENT BANDWIDTH USAGE
    # ----------------------------------------------

    current_usage = (
        video_users * 2.5
        + download_users * 3.2
        + browsing_users * 0.35
        + exam_users * 0.55
        + other_users * 0.45
        + 15
        + rng.normal(0, 12, n_records)
    )

    current_usage = np.clip(
        current_usage,
        5,
        capacity * 0.99
    )

    # ----------------------------------------------
    # NEXT-HOUR DEMAND FORECAST
    # ----------------------------------------------

    # Regular network traffic can also become congested.
    # The additional demand depends on network load.

    if is_exam:

        regular_load_pressure = np.zeros(
            n_records
        )

        exam_load_pressure = (
            0.12 * scheduled_sessions
            + 0.10 * exam_users
        )

    else:

        # Higher concurrent users relative to capacity
        # create greater expected future network pressure.

        regular_load_pressure = capacity * (
            0.18 + 0.35 * (users / 260)
        )

        exam_load_pressure = np.zeros(
            n_records
        )

    future_growth = (
        0.15 * video_users
        + 0.25 * download_users
        + 0.03 * browsing_users
        + 0.12 * exam_users
        + 0.22 * scheduled_sessions
        + regular_load_pressure
        + exam_load_pressure
        + rng.normal(0, 0.035, n_records) * capacity
    )

    next_hour_usage = np.maximum(
        current_usage + future_growth,
        0
    )

    next_hour_utilization = (
        next_hour_usage / capacity
    ) * 100

    # ----------------------------------------------
    # TARGET LABEL GENERATION
    # ----------------------------------------------

    congestion = np.where(
        next_hour_utilization >= CONGESTION_THRESHOLD,
        "Congested",
        "Normal"
    )

    # ----------------------------------------------
    # CREATE DATAFRAME
    # ----------------------------------------------

    df = pd.DataFrame({

        "record_id": [
            f"{condition.upper()}_{i:04d}"
            for i in range(n_records)
        ],

        "condition": condition,

        "concurrent_users": users,

        "bandwidth_capacity_mbps": capacity,

        "current_bandwidth_usage_mbps": np.round(
            current_usage,
            2
        ),

        "video_streaming_users": video_users,

        "download_users": download_users,

        "browsing_users": browsing_users,

        "exam_platform_users": exam_users,

        "scheduled_exam_next_hour": scheduled_exam,

        "scheduled_exam_sessions_next_hour": (
            scheduled_sessions
        ),

        "next_hour_utilization_pct": np.round(
            next_hour_utilization,
            2
        ),

        "congestion_label": congestion

    })

    return df


# --------------------------------------------------
# HOLDOUT SPLITTING
# --------------------------------------------------

def reserve_heldout(
    df: pd.DataFrame,
    holdout_count: int,
    rng: np.random.Generator
):
    """Reserve test records before model training."""

    indices = rng.permutation(len(df))

    holdout_indices = indices[:holdout_count]

    training_indices = indices[holdout_count:]

    holdout = df.iloc[
        holdout_indices
    ].copy()

    training = df.iloc[
        training_indices
    ].copy()

    return training, holdout


# --------------------------------------------------
# DATASET GENERATION
# --------------------------------------------------

def generate_datasets():

    """Generate V1, V2, training and held-out datasets."""

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    # ----------------------------------------------
    # GENERATE REGULAR AND EXAMINATION DATA
    # ----------------------------------------------

    regular = generate_condition_data(
        REGULAR_RECORDS,
        "regular",
        rng
    )

    examination = generate_condition_data(
        EXAM_RECORDS,
        "examination",
        rng
    )

    # ----------------------------------------------
    # RESERVE HELD-OUT RECORDS
    # ----------------------------------------------

    regular_train, regular_test = reserve_heldout(
        regular,
        REGULAR_HOLDOUT,
        rng
    )

    exam_train, exam_test = reserve_heldout(
        examination,
        EXAM_HOLDOUT,
        rng
    )

    # ----------------------------------------------
    # CREATE DATASET VERSIONS
    # ----------------------------------------------

    v1 = regular.copy()

    v2 = pd.concat(
        [
            regular,
            examination
        ],
        ignore_index=True
    )

    # ----------------------------------------------
    # COMMON HELD-OUT DATASET
    # ----------------------------------------------

    heldout = pd.concat(
        [
            regular_test,
            exam_test
        ],
        ignore_index=True
    )

    # ----------------------------------------------
    # TRAINING DATASETS
    # ----------------------------------------------

    train_v1 = regular_train.copy()

    train_v2 = pd.concat(
        [
            regular_train,
            exam_train
        ],
        ignore_index=True
    )

    # ----------------------------------------------
    # SAVE RAW DATASETS
    # ----------------------------------------------

    v1.to_csv(
        RAW_DIR / "network_v1.csv",
        index=False
    )

    v2.to_csv(
        RAW_DIR / "network_v2.csv",
        index=False
    )

    heldout.to_csv(
        RAW_DIR / "heldout.csv",
        index=False
    )

    # ----------------------------------------------
    # SAVE TRAINING DATASETS
    # ----------------------------------------------

    train_v1.to_csv(
        PROCESSED_DIR / "train_v1.csv",
        index=False
    )

    train_v2.to_csv(
        PROCESSED_DIR / "train_v2.csv",
        index=False
    )

    # ----------------------------------------------
    # DATA VERSION MANIFEST
    # ----------------------------------------------

    manifest = {

        "project": (
            "Campus Network Congestion Prediction"
        ),

        "random_seed": RANDOM_SEED,

        "congestion_threshold_percent": (
            CONGESTION_THRESHOLD
        ),

        "target": "congestion_label",

        "target_rule": (
            "Congested if next-hour utilization "
            ">= 80%; otherwise Normal"
        ),

        "v1": {

            "version": "V1",

            "description": (
                "Regular campus network usage"
            ),

            "total_records": len(v1),

            "regular_records": len(v1)

        },

        "v2": {

            "version": "V2",

            "description": (
                "V1 plus examination-condition records"
            ),

            "total_records": len(v2),

            "regular_records": len(regular),

            "new_examination_records": len(examination)

        },

        "training": {

            "v1_records": len(train_v1),

            "v2_records": len(train_v2)

        },

        "heldout": {

            "total_records": len(heldout),

            "regular_records": len(regular_test),

            "examination_records": len(exam_test),

            "used_for_training": False

        },

        "future_target_generation_field": (
            "next_hour_utilization_pct"
        ),

        "data_leakage_control": (
            "Future utilization is used only to derive "
            "the target and is excluded from model inputs."
        )

    }

    with open(
        RAW_DIR / "data_version_manifest.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    # ----------------------------------------------
    # DISPLAY GENERATION SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 60)

    print(
        "CAMPUS NETWORK DATA GENERATION COMPLETED"
    )

    print("=" * 60)

    print(f"\nV1 records: {len(v1)}")

    print(f"V2 records: {len(v2)}")

    print(f"Held-out records: {len(heldout)}")

    print(
        f"\nV1 training records: {len(train_v1)}"
    )

    print(
        f"V2 training records: {len(train_v2)}"
    )

    print("\nTraining label distribution:")

    print(
        "V1:\n",
        train_v1["congestion_label"].value_counts()
    )

    print(
        "\nV2:\n",
        train_v2["congestion_label"].value_counts()
    )

    print("\nHeld-out condition distribution:")

    print(
        heldout["condition"].value_counts()
    )

    print("\nHeld-out label distribution:")

    print(
        heldout["congestion_label"].value_counts()
    )

    print("\nHeld-out condition vs label:")

    print(
        pd.crosstab(
            heldout["condition"],
            heldout["congestion_label"]
        )
    )

    print("\nSaved files:")

    print("data/raw/network_v1.csv")

    print("data/raw/network_v2.csv")

    print("data/raw/heldout.csv")

    print("data/raw/data_version_manifest.json")

    print("data/processed/train_v1.csv")

    print("data/processed/train_v2.csv")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    generate_datasets()
