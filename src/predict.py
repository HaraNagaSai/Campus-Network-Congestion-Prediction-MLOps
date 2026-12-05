
"""
FastAPI Deployment
Campus Network Congestion Prediction

Loads the champion model directly from MLflow Model Registry.

Endpoints:
    GET  /
    GET  /health
    POST /predict
"""

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.tracking import MlflowClient
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from src.feature_engineering import MODEL_FEATURES


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MLFLOW_DB = ROOT_DIR / "mlflow.db"

MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

REGISTERED_MODEL_NAME = "CampusNetworkCongestionModel"

MODEL_ALIAS = "champion"

MODEL_VERSION = "V2"


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Campus Network Congestion Prediction API",
    description=(
        "MLOps API for predicting campus network congestion "
        "using the champion model registered in MLflow."
    ),
    version="2.0.0",
)


# --------------------------------------------------
# MODEL STATE
# --------------------------------------------------

model = None
registered_model_version = None


# --------------------------------------------------
# LOAD MODEL FROM MLFLOW REGISTRY
# --------------------------------------------------

@app.on_event("startup")
def load_model():
    """Load the champion model from MLflow during API startup."""

    global model
    global registered_model_version

    if not MLFLOW_DB.exists():
        raise RuntimeError(
            f"MLflow database not found: {MLFLOW_DB}"
        )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    try:
        client = MlflowClient()

        model_version = client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            MODEL_ALIAS,
        )

        model_uri = (
            f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
        )

        model = mlflow.sklearn.load_model(model_uri)

        registered_model_version = str(model_version.version)

        print("=" * 60)
        print("MLFLOW MODEL LOADED SUCCESSFULLY")
        print("=" * 60)
        print(f"Registered model: {REGISTERED_MODEL_NAME}")
        print(f"Model alias: {MODEL_ALIAS}")
        print(f"Model version: {registered_model_version}")
        print(f"Model type: {type(model).__name__}")
        print("=" * 60)

    except Exception as exc:
        model = None
        registered_model_version = None

        raise RuntimeError(
            "Failed to load champion model from MLflow Registry. "
            f"Reason: {exc}"
        ) from exc


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

class NetworkInput(BaseModel):
    """Input measurements for congestion prediction."""

    model_config = ConfigDict(extra="forbid")

    concurrent_users: int = Field(gt=0)

    bandwidth_capacity_mbps: float = Field(gt=0)

    current_bandwidth_usage_mbps: float = Field(ge=0)

    video_streaming_users: int = Field(ge=0)

    download_users: int = Field(ge=0)

    browsing_users: int = Field(ge=0)

    exam_platform_users: int = Field(ge=0)

    scheduled_exam_next_hour: int = Field(
        ge=0,
        le=1
    )

    scheduled_exam_sessions_next_hour: int = Field(
        ge=0
    )


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def engineer_features_for_api(
    input_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate the same six engineered features used during training.
    """

    result = input_df.copy()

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

    missing_features = [
        feature
        for feature in MODEL_FEATURES
        if feature not in result.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    if result[MODEL_FEATURES].isnull().any().any():
        raise ValueError(
            "Engineered features contain missing values."
        )

    return result


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():
    """Check API and registered model availability."""

    return {
        "status": "healthy" if model is not None else "unavailable",
        "service": "Campus Network Congestion Prediction",
        "model_version": MODEL_VERSION,
        "registered_model": REGISTERED_MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "registry_version": registered_model_version,
        "model_loaded": model is not None,
    }


# --------------------------------------------------
# PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict_congestion(data: NetworkInput):
    """Predict whether the network will be congested."""

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="MLflow champion model is not loaded."
        )

    input_df = pd.DataFrame([
        data.model_dump()
    ])

    # Validate current bandwidth usage.
    if (
        input_df["current_bandwidth_usage_mbps"].iloc[0]
        > input_df["bandwidth_capacity_mbps"].iloc[0]
    ):
        raise HTTPException(
            status_code=422,
            detail="Current bandwidth usage cannot exceed capacity."
        )

    # Validate application user counts.
    user_categories = [
        "video_streaming_users",
        "download_users",
        "browsing_users",
        "exam_platform_users",
    ]

    category_total = (
        input_df[user_categories].sum(axis=1).iloc[0]
    )

    if category_total > input_df["concurrent_users"].iloc[0]:
        raise HTTPException(
            status_code=422,
            detail=(
                "Application user counts cannot exceed "
                "concurrent users."
            )
        )

    # Validate examination scheduling.
    if (
        input_df["scheduled_exam_next_hour"].iloc[0] == 0
        and input_df[
            "scheduled_exam_sessions_next_hour"
        ].iloc[0] > 0
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                "Scheduled exam sessions must be zero "
                "when no examination is scheduled."
            )
        )

    # Generate model features.
    try:
        engineered_df = engineer_features_for_api(input_df)

        X = engineered_df[MODEL_FEATURES]

        prediction = model.predict(X)[0]

        probabilities = model.predict_proba(X)[0]

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}"
        ) from exc

    probability_dict = {
        str(label): round(float(probability), 4)
        for label, probability in zip(
            model.classes_,
            probabilities,
        )
    }

    return {
        "model_version": MODEL_VERSION,
        "registered_model": REGISTERED_MODEL_NAME,
        "registry_version": registered_model_version,
        "prediction": str(prediction),
        "congestion_probability": probability_dict.get(
            "Congested",
            0.0,
        ),
        "normal_probability": probability_dict.get(
            "Normal",
            0.0,
        ),
        "status": (
            "Warning: Congestion predicted"
            if prediction == "Congested"
            else "Network operating normally"
        ),
    }


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Campus Network Congestion Prediction API",
        "documentation": "/docs",
        "health_endpoint": "/health",
        "prediction_endpoint": "/predict",
        "model_source": "MLflow Model Registry",
        "model_alias": MODEL_ALIAS,
    }
