"""Tests for FastAPI client schema validation, error mapping, validation, and GeoJSON."""

from __future__ import annotations

from unittest.mock import patch

import httpx
import pandas as pd
import pytest

from src.dashboard.api_client import (
    ApiOfflineError,
    ApiResponseError,
    ApiTimeoutError,
    EmberApiClient,
)
from src.dashboard.data_access import (
    build_grid_geojson,
    load_grid_metadata,
    validate_forecast_records,
)


def _mock_response(status_code: int, json_body: object) -> httpx.Response:
    req = httpx.Request("GET", "http://localhost:8000/test")
    return httpx.Response(status_code=status_code, json=json_body, request=req)


def test_api_client_health_predict_explain_success():
    client = EmberApiClient(base_url="http://localhost:8000", max_get_retries=0)

    health_payload = {
        "status": "healthy",
        "model_loaded": True,
        "version": "1.0.0",
        "uptime_timestamp": "2026-12-03T00:00:00Z",
    }
    with patch("src.dashboard.api_client.httpx.get", return_value=_mock_response(200, health_payload)):
        h = client.health()
        assert h.status == "healthy"
        assert h.model_loaded is True

    pred_payload = {
        "grid_id": "r30c24",
        "latitude": 21.25,
        "longitude": 79.25,
        "fire_probability": 0.48,
        "risk_level": "Extreme",
        "is_fire_warning": True,
        "prediction_time": "2026-12-03T00:00:00Z",
    }
    with patch("src.dashboard.api_client.httpx.post", return_value=_mock_response(200, pred_payload)):
        p = client.predict(21.25, 79.25)
        assert p.grid_id == "r30c24"
        assert p.fire_probability == 0.48

    explain_payload = {
        "grid_id": "r30c24",
        "fire_probability": 0.48,
        "risk_level": "Extreme",
        "top_risk_drivers": [{"feature": "kbdi", "impact": 0.31, "direction": "increases_risk"}],
        "top_mitigating_factors": [{"feature": "precip_24h_mm", "impact": -0.12, "direction": "decreases_risk"}],
    }
    with patch("src.dashboard.api_client.httpx.post", return_value=_mock_response(200, explain_payload)):
        e = client.explain(21.25, 79.25)
        assert len(e.top_risk_drivers) == 1
        assert len(e.top_mitigating_factors) == 1


def test_api_client_error_mapping_and_schema_rejection():
    client = EmberApiClient(base_url="http://localhost:8000", max_get_retries=0)

    with patch("src.dashboard.api_client.httpx.get", side_effect=httpx.ConnectError("refused")):
        with pytest.raises(ApiOfflineError):
            client.health()

    with patch("src.dashboard.api_client.httpx.get", side_effect=httpx.TimeoutException("timeout")):
        with pytest.raises(ApiTimeoutError):
            client.health()

    bad_pred = {
        "grid_id": "r30c24",
        "latitude": 21.25,
        "longitude": 79.25,
        "fire_probability": 1.42,  # invalid > 1.0
        "risk_level": "Extreme",
        "is_fire_warning": True,
        "prediction_time": "2026-12-03T00:00:00Z",
    }
    with patch("src.dashboard.api_client.httpx.post", return_value=_mock_response(200, bad_pred)):
        with pytest.raises(ApiResponseError):
            client.predict(21.25, 79.25)


def test_validate_forecast_records_excludes_invalid_rows():
    known = {"r30c24", "r31c25"}
    df = pd.DataFrame(
        [
            {"cell_id": "r30c24", "score": 0.32, "kbdi": 420.0, "date": "2023-05-15"},
            {"cell_id": "r31c25", "score": 1.20, "kbdi": 420.0, "date": "2023-05-15"},  # bad prob > 1
            {"cell_id": "r31c25", "score": 0.25, "kbdi": 950.0, "date": "2023-05-15"},  # bad KBDI > 800
            {"cell_id": "r99c99", "score": 0.25, "kbdi": 300.0, "date": "2023-05-15"},  # unknown cell
            {"cell_id": "r31c25", "score": 0.25, "kbdi": 300.0, "date": "not-a-date"},  # unparseable date
        ]
    )
    valid, n_excluded = validate_forecast_records(df, known_cells=known, prob_col="score")
    assert len(valid) == 1
    assert n_excluded == 4
    assert valid.iloc[0]["cell_id"] == "r30c24"
    assert valid.iloc[0]["risk_band"] == "High"


def test_grid_geojson_generation():
    grid_df, _ = load_grid_metadata()
    assert len(grid_df) == 1167
    geojson = build_grid_geojson()
    assert geojson["type"] == "FeatureCollection"
    features = geojson["features"]
    assert len(features) == 1167
    first = features[0]
    assert first["geometry"]["type"] == "Polygon"
    ring = first["geometry"]["coordinates"][0]
    assert len(ring) == 5 and ring[0] == ring[-1]
