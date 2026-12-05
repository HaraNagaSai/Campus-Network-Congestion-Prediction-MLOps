
"""
FastAPI Deployment
Campus Network Congestion Prediction

Endpoints:
    GET  /health
    POST /predict
"""

from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from src.feature_engineering import engineer_features, MODEL_FEATURES


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT_DIR / "models" / "congestion_model_v2.joblib"
)

MODEL_VERSION = "V2"


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Campus Network Congestion Prediction API",
    description=(
        "MLOps API for predicting campus network congestion "
        "using a trained Random Forest model."
    ),
    version="1.0.0",
)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

model = None


@app.on_event("startup")
def load_model():
    """Load the trained V2 model when API starts."""

    global model

    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

class NetworkInput(BaseModel):
    """Input measurements for congestion prediction."""

    model_config = ConfigDict(
        extra="forbid"
    )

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
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():
    """Check API and model availability."""

    return {
        "status": "healthy",
        "service": "Campus Network Congestion Prediction",
        "model_version": MODEL_VERSION,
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
            detail="Model is not loaded."
        )

    # Convert input into a DataFrame.
    input_df = pd.DataFrame([
        data.model_dump()
    ])

    # Validate logically related input measurements.
    if (
        input_df["current_bandwidth_usage_mbps"].iloc[0]
        > input_df["bandwidth_capacity_mbps"].iloc[0]
    ):
        raise HTTPException(
            status_code=422,
            detail="Current bandwidth usage cannot exceed capacity."
        )

    user_categories = [
        "video_streaming_users",
        "download_users",
        "browsing_users",
        "exam_platform_users",
    ]

    category_total = input_df[user_categories].sum(axis=1).iloc[0]

    if category_total > input_df["concurrent_users"].iloc[0]:
        raise HTTPException(
            status_code=422,
            detail=(
                "Application user counts cannot exceed "
                "concurrent users."
            )
        )

    # Validate scheduled exam consistency.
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

    # Generate the same engineered features used in training.
    engineered_df = engineer_features_for_api(input_df)

    X = engineered_df[MODEL_FEATURES]

    # Predict class.
    prediction = model.predict(X)[0]

    # Calculate class probabilities.
    probabilities = model.predict_proba(X)[0]

    probability_dict = {
        str(label): round(float(probability), 4)
        for label, probability in zip(
            model.classes_,
            probabilities
        )
    }

    return {
        "model_version": MODEL_VERSION,
        "prediction": str(prediction),
        "congestion_probability": probability_dict.get(
            "Congested",
            0.0
        ),
        "normal_probability": probability_dict.get(
            "Normal",
            0.0
        ),
        "status": (
            "Warning: Congestion predicted"
            if prediction == "Congested"
            else "Network operating normally"
        ),
    }


def engineer_features_for_api(
    input_df: pd.DataFrame
) -> pd.DataFrame:
    """Generate model features using training-compatible logic."""

    result = input_df.copy()

    capacity = result["bandwidth_capacity_mbps"].clip(
        lower=1
    )

    users = result["concurrent_users"].clip(
        lower=1
    )

    result["current_utilization_pct"] = (
        result["current_bandwidth_usage_mbps"]
        / capacity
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

    return result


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
    }
