
"""
Tests for API input validation.
"""


def valid_payload():
    return {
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


def test_reject_usage_greater_than_capacity(client):
    payload = valid_payload()

    payload["current_bandwidth_usage_mbps"] = 900

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

    assert (
        response.json()["detail"]
        == "Current bandwidth usage cannot exceed capacity."
    )


def test_reject_application_users_greater_than_concurrent_users(client):
    payload = valid_payload()

    payload["video_streaming_users"] = 60
    payload["download_users"] = 50

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

    assert (
        "Application user counts cannot exceed concurrent users."
        in response.json()["detail"]
    )


def test_reject_exam_sessions_without_scheduled_exam(client):
    payload = valid_payload()

    payload["scheduled_exam_next_hour"] = 0
    payload["scheduled_exam_sessions_next_hour"] = 5

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

    assert (
        "Scheduled exam sessions must be zero"
        in response.json()["detail"]
    )


def test_reject_negative_concurrent_users(client):
    payload = valid_payload()

    payload["concurrent_users"] = -10

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_reject_zero_bandwidth_capacity(client):
    payload = valid_payload()

    payload["bandwidth_capacity_mbps"] = 0

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_reject_unexpected_input_field(client):
    payload = valid_payload()

    payload["unexpected_field"] = "invalid"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
