
"""
Prefect MLOps Pipeline
Campus Network Congestion Prediction

End-to-end workflow:
1. Synthetic Dataset Generation
2. Data Preprocessing
3. Feature Engineering
4. Feature Store Construction
5. Model Training with MLflow
6. Model Evaluation and Comparison
"""

import sys
from pathlib import Path

# --------------------------------------------------
# 1. Configure project root
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------
# 2. Import Prefect
# --------------------------------------------------

from prefect import flow, task


# --------------------------------------------------
# 3. Import project modules
# --------------------------------------------------

from src.data_generation import generate_datasets
from src.preprocessing import preprocess_training_datasets
from src.feature_engineering import create_feature_datasets
from src.feature_store import build_feature_store
from src.train import main as train_models
from src.evaluate import main as evaluate_models


# --------------------------------------------------
# 4. Define Prefect Tasks
# --------------------------------------------------

@task(
    name="Generate Synthetic Datasets",
    log_prints=True,
)
def generate_data_task():
    print("\nSTEP 1: GENERATING SYNTHETIC DATASETS")

    generate_datasets()

    print("Dataset generation completed successfully.")


@task(
    name="Preprocess Datasets",
    log_prints=True,
)
def preprocessing_task():
    print("\nSTEP 2: DATA PREPROCESSING")

    preprocess_training_datasets()

    print("Data preprocessing completed successfully.")


@task(
    name="Feature Engineering",
    log_prints=True,
)
def feature_engineering_task():
    print("\nSTEP 3: FEATURE ENGINEERING")

    create_feature_datasets()

    print("Feature engineering completed successfully.")


@task(
    name="Build Feature Store",
    log_prints=True,
)
def feature_store_task():
    print("\nSTEP 4: FEATURE STORE CONSTRUCTION")

    build_feature_store()

    print("Feature store construction completed successfully.")


@task(
    name="Train ML Models",
    log_prints=True,
)
def training_task():
    print("\nSTEP 5: MODEL TRAINING WITH MLFLOW")

    train_models()

    print("Model training completed successfully.")


@task(
    name="Evaluate Models",
    log_prints=True,
)
def evaluation_task():
    print("\nSTEP 6: MODEL EVALUATION")

    evaluate_models()

    print("Model evaluation completed successfully.")


# --------------------------------------------------
# 5. Define Prefect Flow
# --------------------------------------------------

@flow(
    name="Campus Network Congestion MLOps Pipeline",
    description=(
        "End-to-end MLOps workflow for campus network "
        "congestion prediction using Prefect and MLflow."
    ),
    log_prints=True,
)
def campus_network_mlops_pipeline():

    print("=" * 65)
    print("CAMPUS NETWORK CONGESTION PREDICTION")
    print("END-TO-END MLOPS PIPELINE")
    print("=" * 65)

    # Task 1
    generate_data_task()

    # Task 2
    preprocessing_task()

    # Task 3
    feature_engineering_task()

    # Task 4
    feature_store_task()

    # Task 5
    training_task()

    # Task 6
    evaluation_task()

    print("\n" + "=" * 65)
    print("MLOPS PIPELINE EXECUTED SUCCESSFULLY")
    print("=" * 65)


# --------------------------------------------------
# 6. Execute Pipeline
# --------------------------------------------------

if __name__ == "__main__":
    campus_network_mlops_pipeline()
