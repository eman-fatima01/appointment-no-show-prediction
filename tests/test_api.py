"""API tests. Run from the project root with: pytest"""

import pytest
from fastapi.testclient import TestClient

from src import database
from src.main import app

VALID_APPOINTMENT = {
    "gender": "F",
    "age": 34,
    "neighbourhood": "JARDIM CAMBURI",
    "scholarship": 0,
    "hipertension": 0,
    "diabetes": 0,
    "alcoholism": 0,
    "handcap": 0,
    "sms_received": 1,
    "waiting_days": 21,
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A test client that writes to a temporary database, not the real one."""
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_valid_result(client):
    response = client.post("/predict", json=VALID_APPOINTMENT)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["no_show_probability"] <= 1.0
    assert body["prediction"] in (0, 1)
    assert body["risk_level"] in ("Low", "Medium", "High")


def test_predict_unknown_neighbourhood_still_works(client):
    appointment = {**VALID_APPOINTMENT, "neighbourhood": "SOMEWHERE NEW"}
    assert client.post("/predict", json=appointment).status_code == 200


@pytest.mark.parametrize(
    "field, value",
    [("age", -5), ("age", 150), ("gender", "X"), ("waiting_days", -1), ("sms_received", 2)],
)
def test_predict_rejects_invalid_input(client, field, value):
    response = client.post("/predict", json={**VALID_APPOINTMENT, field: value})
    assert response.status_code == 422


def test_predict_rejects_missing_field(client):
    incomplete = {k: v for k, v in VALID_APPOINTMENT.items() if k != "age"}
    assert client.post("/predict", json=incomplete).status_code == 422


def test_predictions_are_saved_and_listed(client):
    assert client.get("/predictions").json() == []
    client.post("/predict", json=VALID_APPOINTMENT)
    saved = client.get("/predictions").json()
    assert len(saved) == 1
    assert saved[0]["age"] == 34
    assert saved[0]["neighbourhood"] == "JARDIM CAMBURI"