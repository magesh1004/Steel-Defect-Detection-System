
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200


def test_history_endpoint():
    response = client.get("/history")

    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_invalid_prediction_file():
    response = client.post(
        "/predict",
        files={
            "file": (
                "test.txt",
                b"This is not an image",
                "text/plain"
            )
        }
    )

    assert response.status_code in [400, 415]
