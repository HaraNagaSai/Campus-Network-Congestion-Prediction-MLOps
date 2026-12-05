
import numpy as np
import pytest

from fastapi.testclient import TestClient
from src import predict as prediction_api


class DummyModel:
    """Mock model for API testing without loading a saved model."""

    classes_ = ["Congested", "Normal"]

    def predict(self, X):
        predictions = []

        for utilization in X["current_utilization_pct"]:
            if utilization >= 80:
                predictions.append("Congested")
            else:
                predictions.append("Normal")

        return np.array(predictions)

    def predict_proba(self, X):
        probabilities = []

        for utilization in X["current_utilization_pct"]:
            if utilization >= 80:
                probabilities.append([0.95, 0.05])
            else:
                probabilities.append([0.05, 0.95])

        return np.array(probabilities)


@pytest.fixture
def client(monkeypatch):
    """Create a test client with a mock prediction model."""

    monkeypatch.setattr(
        prediction_api,
        "model",
        DummyModel()
    )

    return TestClient(prediction_api.app)
