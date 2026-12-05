
"""
Tests for Campus Network Congestion Prediction API.
"""

def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "healthy"
    assert result["model_loaded"] is True
    assert result["model_version"] == "V2"


def test_normal_network_prediction(client):
    payload = {
        "concurrent_users": 100,
        "bandwidth_capacity_mbps": 800,
        "current_bandwidth_usage_mbps": 150,
        "video_streaming_users": 18,
        "download_users": 12,
        "browsing_users": 50,
        "exam_platform_users": 0,
        "scheduled_exam_next_hour": 0,
        "scheduled_exam_sessions_next_hour": 0
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == "Normal"
    assert result["model_version"] == "V2"
    assert result["normal_probability"] > 0
    assert result["congestion_probability"] < 1


def test_congested_network_prediction(client):
    payload = {
        "concurrent_users": 500,
        "bandwidth_capacity_mbps": 500,
        "current_bandwidth_usage_mbps": 450,
        "video_streaming_users": 40,
        "download_users": 90,
        "browsing_users": 60,
        "exam_platform_users": 260,
        "scheduled_exam_next_hour": 1,
        "scheduled_exam_sessions_next_hour": 300
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == "Congested"
    assert result["model_version"] == "V2"
    assert result["congestion_probability"] > 0
    assert result["status"] == "Warning: Congestion predicted"


def test_prediction_response_contains_required_fields(client):
    payload = {
        "concurrent_users": 100,
        "bandwidth_capacity_mbps": 800,
        "current_bandwidth_usage_mbps": 150,
        "video_streaming_users": 18,
        "download_users": 12,
        "browsing_users": 50,
        "exam_platform_users": 0,
        "scheduled_exam_next_hour": 0,
        "scheduled_exam_sessions_next_hour": 0
    }

    response = client.post("/predict", json=payload)

    result = response.json()

    required_fields = [
        "model_version",
        "prediction",
        "congestion_probability",
        "normal_probability",
        "status"
    ]

    for field in required_fields:
        assert field in result
