
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.main as main_module


client = TestClient(main_module.app)


@pytest.fixture
def valid_payload():
    return {
        "pm25_today": 85.0,
        "wind_kmph": 12.5,
        "humidity_pct": 60.0,
        "temp_c": 32.0,
        "traffic_index": 5.0,
        "stubble_fires": 100.0,
        "day_type": "weekday",
        "station_zone": "Central",
    }


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_success(monkeypatch, valid_payload):
    class DummyModel:
        def predict(self, features):
            return [42.5]

    monkeypatch.setattr(
        main_module,
        "get_model",
        lambda: DummyModel()
    )

    monkeypatch.setattr(
        main_module,
        "build_feature_frame",
        lambda payload: pd.DataFrame([payload.model_dump()])
    )

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 200
    assert response.json()["pm25_next_day_pred"] == 42.5


def test_predict_invalid_input_returns_422(valid_payload):
    valid_payload["pm25_today"] = 2.0

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 422


def test_predict_missing_model_returns_503(
    monkeypatch, valid_payload
):
    def raise_model_error():
        raise FileNotFoundError("Model file not found")

    monkeypatch.setattr(
        main_module,
        "get_model",
        raise_model_error
    )

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 503


def test_prediction_generates_json_log(
    monkeypatch, valid_payload, capsys
):
    class DummyModel:
        def predict(self, features):
            return [42.5]

    monkeypatch.setattr(
        main_module,
        "get_model",
        lambda: DummyModel()
    )

    monkeypatch.setattr(
        main_module,
        "build_feature_frame",
        lambda payload: pd.DataFrame([payload.model_dump()])
    )

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 200

    captured = capsys.readouterr()
    log_lines = [
        line for line in captured.out.splitlines()
        if line.strip()
    ]

    assert log_lines

    log_entry = json.loads(log_lines[-1])

    assert log_entry["level"] == "INFO"
    assert log_entry["message"] == "prediction_completed"
    assert log_entry["station_zone"] == "Central"
    assert log_entry["prediction"] == 42.5
