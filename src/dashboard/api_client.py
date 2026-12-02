"""Typed FastAPI HTTP client for EMBER dashboard."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
import streamlit as st
from pydantic import BaseModel, Field, ValidationError, field_validator

DEFAULT_API_URL = os.environ.get("EMBER_API_URL", "http://localhost:8000").rstrip("/")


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


class EmberApiClient:
    """Typed httpx client for EMBER FastAPI microservice."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 10.0,
        max_get_retries: int = 2,
    ) -> None:
        self.base_url = (base_url or os.environ.get("EMBER_API_URL") or DEFAULT_API_URL).rstrip("/")
        self.timeout = float(timeout)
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
        body: dict[str, Any] = {"latitude": float(latitude), "longitude": float(longitude)}
        if features is not None:
            body["features"] = features
        try:
            return PredictionResponse(**self._post("/predict", body))
        except ValidationError as exc:
            raise ApiResponseError(f"Invalid /predict payload: {exc}") from exc

    def predict_batch(self, items: list[dict[str, Any]]) -> list[PredictionResponse]:
        """Batch score cells via POST /predict/batch."""
        raw = self._post("/predict/batch", items)
        if not isinstance(raw, list):
            raise ApiResponseError("Expected list response from /predict/batch")
        try:
            return [PredictionResponse(**item) for item in raw]
        except ValidationError as exc:
            raise ApiResponseError(f"Invalid /predict/batch item: {exc}") from exc

    def explain(self, latitude: float, longitude: float, features: dict[str, Any] | None = None) -> ExplanationResponse:
        """Fetch local SHAP drivers for one cell via POST /explain."""
        body: dict[str, Any] = {"latitude": float(latitude), "longitude": float(longitude)}
        if features is not None:
            body["features"] = features
        try:
            return ExplanationResponse(**self._post("/explain", body))
        except ValidationError as exc:
            raise ApiResponseError(f"Invalid /explain payload: {exc}") from exc


@st.cache_resource(show_spinner=False)
def get_api_client(base_url: str | None = None) -> EmberApiClient:
    """Return cached EmberApiClient instance."""
    return EmberApiClient(base_url=base_url)
