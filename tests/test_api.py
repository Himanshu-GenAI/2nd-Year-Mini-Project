"""Integration and validation tests for FastAPI backend and typed dashboard client."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.dashboard.api_client import ApiResponseError, validate_prediction_inputs


def test_health_info_and_cors_headers():
    with TestClient(app) as client:
        resp = client.get("/health", headers={"Origin": "http://localhost:8501"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True
        assert body["feature_count"] > 0
        assert "model_source" in body
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:8501"

        info = client.get("/info")
        assert info.status_code == 200
        assert info.json()["feature_count"] == body["feature_count"]


def test_predict_explain_and_validation_guardrails():
    with TestClient(app) as client:
        ok = client.post("/predict", json={"latitude": 27.25, "longitude": 77.25})
        assert ok.status_code == 200
        pred = ok.json()
        assert 0.0 <= pred["fire_probability"] <= 1.0
        assert pred["risk_level"] in {"Low", "Moderate", "High", "Extreme"}

        exp = client.post("/explain", json={"latitude": 27.25, "longitude": 77.25})
        assert exp.status_code == 200
        exp_json = exp.json()
        assert "top_risk_drivers" in exp_json and "top_mitigating_factors" in exp_json

        bad_temp = client.post(
            "/predict",
            json={
                "latitude": 27.25,
                "longitude": 77.25,
                "features": {"temp_max_c": 20.0, "temp_min_c": 25.0},
            },
        )
        assert bad_temp.status_code == 422

        bad_rain = client.post(
            "/predict",
            json={
                "latitude": 27.25,
                "longitude": 77.25,
                "features": {"precip_24h_mm": -5.0},
            },
        )
        assert bad_rain.status_code == 422

        empty_batch = client.post("/predict/batch", json=[])
        assert empty_batch.status_code == 400


def test_client_side_prediction_input_validation():
    lat, lon, feats = validate_prediction_inputs(
        26.5,
        75.5,
        {"temp_max_c": 34.0, "temp_min_c": 21.0, "kbdi": 320.0, "precip_24h_mm": 0.0},
    )
    assert lat == 26.5 and lon == 75.5 and feats is not None

    with pytest.raises(ApiResponseError):
        validate_prediction_inputs(95.0, 75.5)
    with pytest.raises(ApiResponseError):
        validate_prediction_inputs(26.5, 75.5, {"temp_max_c": 20.0, "temp_min_c": 28.0})
    with pytest.raises(ApiResponseError):
        validate_prediction_inputs(26.5, 75.5, {"kbdi": 900.0})
    with pytest.raises(ApiResponseError):
        validate_prediction_inputs(26.5, 75.5, {"precip_24h_mm": -1.0})
