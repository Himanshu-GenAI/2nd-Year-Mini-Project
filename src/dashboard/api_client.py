"""Typed FastAPI HTTP client for EMBER dashboard."""

from __future__ import annotations

import math
import os
import time
from typing import Any

import httpx
import streamlit as st
from pydantic import BaseModel, Field, ValidationError, field_validator


def _read_config_value(key: str, default: str) -> str:
    """Resolve config from environment first, then Streamlit secrets, then default."""
    env_val = os.environ.get(key)
    if env_val and env_val.strip():
        return env_val.strip()
    try:
        secret_val = st.secrets.get(key)
        if secret_val is not None and str(secret_val).strip():
            return str(secret_val).strip()
    except Exception:
        pass
    return default


def resolve_api_url() -> str:
    """Return configured FastAPI backend URL with trailing slash stripped."""
    return _read_config_value("EMBER_API_URL", "http://localhost:8000").rstrip("/")


def resolve_api_timeout(default_seconds: float = 12.0) -> float:
    """Return configured HTTP timeout in seconds, falling back safely on bad values."""
    raw = _read_config_value("EMBER_API_TIMEOUT", str(default_seconds))
    try:
        val = float(raw)
        return max(1.0, min(120.0, val)) if math.isfinite(val) else default_seconds
    except ValueError:
        return default_seconds


DEFAULT_API_URL = resolve_api_url()


class ApiClientError(Exception):
    """Base error for FastAPI communication failures."""


class ApiOfflineError(ApiClientError):
    """Raised when the FastAPI backend cannot be reached."""


class ApiTimeoutError(ApiClientError):
    """Raised when a FastAPI request times out."""


class ApiResponseError(ApiClientError):
    """Raised when FastAPI returns an HTTP error or invalid schema."""


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
    uptime_timestamp: str
    model_source: str = "unknown"
    feature_count: int = 0


class SystemInfoResponse(BaseModel):
    title: str
    version: str
    grid_resolution_deg: float
    feature_count: int
    features: list[str]
    model_summary: dict[str, Any] = Field(default_factory=dict)


class PredictionResponse(BaseModel):
    grid_id: str
    latitude: float
    longitude: float
    fire_probability: float
    risk_level: str
    is_fire_warning: bool
    prediction_time: str

    @field_validator("fire_probability")
    @classmethod
    def _validate_prob(cls, value: float) -> float:
        if value != value or value < 0.0 or value > 1.0:
            raise ValueError(f"fire_probability out of [0, 1]: {value}")
        return float(value)


class ShapFactor(BaseModel):
    feature: str
    impact: float
    direction: str


class ExplanationResponse(BaseModel):
    grid_id: str
    fire_probability: float
    risk_level: str
    top_risk_drivers: list[ShapFactor]
    top_mitigating_factors: list[ShapFactor]

    @field_validator("fire_probability")
    @classmethod
    def _validate_prob(cls, value: float) -> float:
        if value != value or value < 0.0 or value > 1.0:
            raise ValueError(f"fire_probability out of [0, 1]: {value}")
        return float(value)


def validate_prediction_inputs(
    latitude: float,
    longitude: float,
    features: dict[str, Any] | None = None,
) -> tuple[float, float, dict[str, Any] | None]:
    """Validate geographic coordinates and meteorological features before backend submission."""
    lat = float(latitude)
    lon = float(longitude)
    if not (math.isfinite(lat) and -90.0 <= lat <= 90.0):
        raise ApiResponseError(f"Latitude must be between -90 and 90 degrees (got {latitude!r}).")
    if not (math.isfinite(lon) and -180.0 <= lon <= 180.0):
        raise ApiResponseError(f"Longitude must be between -180 and 180 degrees (got {longitude!r}).")

    if features is None:
        return lat, lon, None

    clean: dict[str, Any] = dict(features)
    for k, v in clean.items():
        if isinstance(v, (int, float)) and not math.isfinite(float(v)):
            raise ApiResponseError(f"Feature {k!r} must be a finite number.")
    if "temp_max_c" in clean and not (-60.0 <= float(clean["temp_max_c"]) <= 65.0):
        raise ApiResponseError("Max temperature must be between -60 C and 65 C.")
    if "temp_min_c" in clean and "temp_max_c" in clean and float(clean["temp_min_c"]) > float(clean["temp_max_c"]):
        raise ApiResponseError("Min temperature cannot exceed max temperature.")
    if "kbdi" in clean and not (0.0 <= float(clean["kbdi"]) <= 800.0):
        raise ApiResponseError("KBDI drought index must stay within [0, 800].")
    if "precip_24h_mm" in clean and not (0.0 <= float(clean["precip_24h_mm"]) <= 1500.0):
        raise ApiResponseError("24h precipitation must be non-negative (0 to 1500 mm).")
    return lat, lon, clean


class EmberApiClient:
    """Typed httpx client for EMBER FastAPI microservice."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        max_get_retries: int = 2,
    ) -> None:
        self.base_url = (base_url or resolve_api_url()).rstrip("/")
        self.timeout = float(timeout) if timeout is not None else resolve_api_timeout()
        self.max_get_retries = int(max_get_retries)

    def _get(self, path: str) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_get_retries + 1):
            try:
                resp = httpx.get(f"{self.base_url}{path}", timeout=self.timeout)
                if resp.status_code >= 400:
                    raise ApiResponseError(f"GET {path} returned HTTP {resp.status_code}: {resp.text[:200]}")
                return resp.json()
            except httpx.TimeoutException as exc:
                last_exc = ApiTimeoutError(f"GET {path} timed out after {self.timeout:.1f}s")
                if attempt < self.max_get_retries:
                    time.sleep(0.15 * (2**attempt))
                    continue
                raise last_exc from exc
            except httpx.ConnectError as exc:
                last_exc = ApiOfflineError(f"Cannot connect to FastAPI at {self.base_url}")
                if attempt < self.max_get_retries:
                    time.sleep(0.15 * (2**attempt))
                    continue
                raise last_exc from exc
            except httpx.HTTPError as exc:
                raise ApiOfflineError(f"HTTP transport error calling {path}: {exc}") from exc
        raise ApiOfflineError(str(last_exc))

    def _post(self, path: str, payload: Any) -> Any:
        try:
            resp = httpx.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout)
        except httpx.TimeoutException as exc:
            raise ApiTimeoutError(f"POST {path} timed out after {self.timeout:.1f}s") from exc
        except httpx.ConnectError as exc:
            raise ApiOfflineError(f"Cannot connect to FastAPI at {self.base_url}") from exc
        except httpx.HTTPError as exc:
            raise ApiOfflineError(f"HTTP transport error calling {path}: {exc}") from exc

        if resp.status_code >= 400:
            raise ApiResponseError(f"POST {path} returned HTTP {resp.status_code}: {resp.text[:240]}")
        return resp.json()

    def health(self) -> HealthResponse:
        """Query GET /health and validate response schema."""
        try:
            return HealthResponse(**self._get("/health"))
        except ValidationError as exc:
            raise ApiResponseError(f"Invalid /health payload: {exc}") from exc

    def info(self) -> SystemInfoResponse:
        """Query GET /info and validate response schema."""
        try:
            return SystemInfoResponse(**self._get("/info"))
        except ValidationError as exc:
            raise ApiResponseError(f"Invalid /info payload: {exc}") from exc

    def predict(self, latitude: float, longitude: float, features: dict[str, Any] | None = None) -> PredictionResponse:
        """Score a single cell via POST /predict."""
        lat, lon, clean_feats = validate_prediction_inputs(latitude, longitude, features)
        body: dict[str, Any] = {"latitude": lat, "longitude": lon}
        if clean_feats is not None:
            body["features"] = clean_feats
        try:
            return PredictionResponse(**self._post("/predict", body))
        except ValidationError as exc:
            raise ApiResponseError(f"Invalid /predict payload: {exc}") from exc

    def predict_batch(self, items: list[dict[str, Any]]) -> list[PredictionResponse]:
        """Batch score cells via POST /predict/batch."""
        if not items:
            raise ApiResponseError("Batch scoring payload must contain at least one cell.")
        raw = self._post("/predict/batch", items)
        if not isinstance(raw, list):
            raise ApiResponseError("Expected list response from /predict/batch")
        try:
            return [PredictionResponse(**item) for item in raw]
        except ValidationError as exc:
            raise ApiResponseError(f"Invalid /predict/batch item: {exc}") from exc

    def explain(self, latitude: float, longitude: float, features: dict[str, Any] | None = None) -> ExplanationResponse:
        """Fetch local SHAP drivers for one cell via POST /explain."""
        lat, lon, clean_feats = validate_prediction_inputs(latitude, longitude, features)
        body: dict[str, Any] = {"latitude": lat, "longitude": lon}
        if clean_feats is not None:
            body["features"] = clean_feats
        try:
            return ExplanationResponse(**self._post("/explain", body))
        except ValidationError as exc:
            raise ApiResponseError(f"Invalid /explain payload: {exc}") from exc


@st.cache_resource(show_spinner=False)
def get_api_client(base_url: str | None = None) -> EmberApiClient:
    """Return cached EmberApiClient instance."""
    return EmberApiClient(base_url=base_url)
