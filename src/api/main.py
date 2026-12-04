"""FastAPI Inference Microservice for Wildfire Risk Forecasting.

Provides low-latency HTTP endpoints for single cell predictions, batch spatial grids,
risk classifications, and SHAP feature explanations.
"""

import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from src.config import GRID_DEG, PROJECT_ROOT
from src.data.grid import coords_to_grid_id
from src.explain.shap_utils import explain_prediction

API_TITLE = "EMBER Wildfire Risk API"
API_VERSION = "1.0.0"
MAX_BATCH_SIZE = 2000
logger = logging.getLogger("ember.api")
SAVED_MODELS_DIR = Path(os.environ.get("EMBER_MODEL_DIR", str(PROJECT_ROOT / "models" / "saved_models")))
PROTOTYPE_FEATURES = [
    "temp_max_c",
    "temp_min_c",
    "precip_24h_mm",
    "relative_humidity_pct",
    "wind_speed_kmh",
    "kbdi",
    "kbdi_delta_7d",
    "temp_max_rolling_mean_7d",
    "precip_rolling_sum_14d",
    "precip_rolling_sum_30d",
    "rh_rolling_min_7d",
    "wind_rolling_max_7d",
    "fire_count_lag_1d",
    "fire_count_lag_3d",
    "fire_count_lag_7d",
    "fire_sum_30d",
    "neighbor_fire_count_lag_1d",
    "day_of_year_sin",
    "day_of_year_cos",
    "month",
]

# Frozen 2023 validation percentile thresholds (configs/tiers_v1_frozen.yaml)
TIER_P90 = 0.13395016193389903
TIER_P97 = 0.27392757177352917
TIER_P99_5 = 0.4696485477685901


# ==============================================================================
# Pydantic Request & Response Schemas
# ==============================================================================
class WeatherInput(BaseModel):
    temp_max_c: float = Field(36.5, ge=-60.0, le=65.0, description="Max temperature in °C")
    temp_min_c: float = Field(24.0, ge=-70.0, le=55.0, description="Min temperature in °C")
    precip_24h_mm: float = Field(0.0, ge=0.0, le=1500.0, description="24-hour rainfall in mm")
    relative_humidity_pct: float = Field(32.0, ge=0.0, le=100.0, description="Relative humidity in %")
    wind_speed_kmh: float = Field(22.5, ge=0.0, le=300.0, description="Wind speed in km/h")
    kbdi: float = Field(480.0, ge=0.0, le=800.0, description="Keetch-Byram Drought Index (0-800)")
    kbdi_delta_7d: float = Field(15.0, ge=-800.0, le=800.0, description="7-day change in KBDI")
    temp_max_rolling_mean_7d: float = Field(35.8, ge=-60.0, le=65.0, description="7-day rolling mean max temp")
    precip_rolling_sum_14d: float = Field(2.5, ge=0.0, le=5000.0, description="14-day cumulative rainfall in mm")
    precip_rolling_sum_30d: float = Field(12.0, ge=0.0, le=10000.0, description="30-day cumulative rainfall in mm")
    rh_rolling_min_7d: float = Field(28.0, ge=0.0, le=100.0, description="7-day min relative humidity")
    wind_rolling_max_7d: float = Field(28.0, ge=0.0, le=300.0, description="7-day peak wind speed in km/h")
    fire_count_lag_1d: int = Field(0, ge=0, le=10000, description="Fire count yesterday in cell")
    fire_count_lag_3d: int = Field(0, ge=0, le=10000, description="Fire count 3 days ago")
    fire_count_lag_7d: int = Field(1, ge=0, le=10000, description="Fire count 7 days ago")
    fire_sum_30d: int = Field(2, ge=0, le=100000, description="30-day sum of fires in cell")
    neighbor_fire_count_lag_1d: int = Field(1, ge=0, le=10000, description="Fire count in adjacent cells yesterday")
    day_of_year_sin: float = Field(0.85, ge=-1.0, le=1.0, description="Sinusoidal day-of-year encoding")
    day_of_year_cos: float = Field(-0.52, ge=-1.0, le=1.0, description="Cos sinusoidal day-of-year encoding")
    month: int = Field(5, ge=1, le=12, description="Calendar month (1-12)")

    @model_validator(mode="after")
    def _validate_consistency(self) -> "WeatherInput":
        for name, val in self.model_dump().items():
            if isinstance(val, float) and not np.isfinite(val):
                raise ValueError(f"Feature {name!r} must be finite.")
        if self.temp_min_c > self.temp_max_c:
            raise ValueError(f"temp_min_c ({self.temp_min_c}) cannot exceed temp_max_c ({self.temp_max_c}).")
        return self


class PredictionRequest(BaseModel):
    latitude: float = Field(31.25, ge=-90.0, le=90.0, description="Latitude in decimal degrees")
    longitude: float = Field(77.50, ge=-180.0, le=180.0, description="Longitude in decimal degrees")
    features: WeatherInput = Field(default_factory=WeatherInput)


class PredictionResponse(BaseModel):
    grid_id: str
    latitude: float
    longitude: float
    fire_probability: float
    risk_level: str
    is_fire_warning: bool
    prediction_time: str


class ExplanationResponse(BaseModel):
    grid_id: str
    fire_probability: float
    risk_level: str
    top_risk_drivers: list[dict[str, Any]]
    top_mitigating_factors: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
    uptime_timestamp: str
    model_source: str = "unknown"
    feature_count: int = 0


# ==============================================================================
# Model Lifecycle Management
# ==============================================================================
model_bundle: dict[str, Any] = {}


def _get_or_create_model() -> dict[str, Any]:
    """Load Model v1 bundle or saved joblib model, or initialize fallback classifier."""
    v1_dir = PROJECT_ROOT / "models" / "model_v1"
    if (v1_dir / "model.json").exists():
        from src.models.calibrate import load_model_v1_bundle

        bundle = load_model_v1_bundle(v1_dir)
        return {
            "model": bundle["model"],
            "features": bundle["features"],
            "summary": {
                "model_type": f"Model v1 ({bundle['version']})",
                "calibrated": bundle["params"].get("calibrated", False),
                "source": "models/model_v1",
            },
        }

    model_file = SAVED_MODELS_DIR / "wildfire_model.joblib"
    if model_file.exists():
        return joblib.load(model_file)

    from xgboost import XGBClassifier

    rng = np.random.default_rng(42)
    dummy_X = rng.normal(size=(200, len(PROTOTYPE_FEATURES)))
    dummy_y = (dummy_X[:, 0] + dummy_X[:, 5] * 0.5 > 0.8).astype(int)

    base = XGBClassifier(n_estimators=20, max_depth=3, random_state=42)
    base.fit(dummy_X, dummy_y)

    return {
        "model": base,
        "features": PROTOTYPE_FEATURES,
        "summary": {
            "model_type": "XGBoost-Fallback (no frozen model_v1 artifact on disk)",
            "calibrated": False,
            "source": "startup-fallback",
        },
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_bundle
    try:
        model_bundle = _get_or_create_model()
        summary = model_bundle.get("summary", {}) if isinstance(model_bundle, dict) else {}
        logger.info(
            "EMBER API started (model_source=%s, features=%d)",
            summary.get("source", summary.get("model_type", "unknown")),
            len(model_bundle.get("features", [])),
        )
    except Exception:
        logger.exception("Failed to initialize EMBER model bundle during startup")
        raise
    yield
    model_bundle.clear()
    logger.info("EMBER API shutdown complete")


def _parse_cors_origins() -> list[str]:
    raw = os.environ.get(
        "EMBER_CORS_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501,http://localhost:3000",
    )
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or ["http://localhost:8501"]


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description="Operational Machine Learning API for Wildfire Risk Forecasting",
    lifespan=lifespan,
)

_cors_origins = _parse_cors_origins()
_cors_origin_regex = os.environ.get("EMBER_CORS_ORIGIN_REGEX", "").strip() or None
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=_cors_origin_regex,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _classify_risk_level(prob: float) -> tuple[str, bool]:
    """Map probability to frozen operational danger tiers."""
    if prob >= TIER_P99_5:
        return "Extreme", True
    if prob >= TIER_P97:
        return "High", True
    if prob >= TIER_P90:
        return "Moderate", False
    return "Low", False


# ==============================================================================
# Endpoints
# ==============================================================================
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Verify service readiness and model loading status."""
    summary = model_bundle.get("summary", {}) if isinstance(model_bundle, dict) else {}
    return {
        "status": "healthy" if "model" in model_bundle else "degraded",
        "model_loaded": "model" in model_bundle,
        "version": API_VERSION,
        "uptime_timestamp": datetime.now(UTC).isoformat(),
        "model_source": str(summary.get("source", summary.get("model_type", "unknown"))),
        "feature_count": len(model_bundle.get("features", [])),
    }


@app.get("/info", tags=["System"])
def system_info():
    """Retrieve operational specifications, grid sizing, and features."""
    return {
        "title": API_TITLE,
        "version": API_VERSION,
        "grid_resolution_deg": GRID_DEG,
        "feature_count": len(model_bundle.get("features", PROTOTYPE_FEATURES)),
        "features": model_bundle.get("features", PROTOTYPE_FEATURES),
        "model_summary": model_bundle.get("summary", {}),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_cell_risk(request: PredictionRequest):
    """Predict wildfire hazard probability for a single geographic location."""
    if "model" not in model_bundle:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not yet initialized.",
        )

    grid_id = coords_to_grid_id(request.latitude, request.longitude) or "out_of_bounds"
    features_dict = request.features.model_dump()
    active_features = model_bundle.get("features", PROTOTYPE_FEATURES)
    features_ordered = [features_dict.get(col, 0.0) for col in active_features]

    X = np.asarray(features_ordered, dtype=float).reshape(1, -1)
    model = model_bundle["model"]

    prob = float(model.predict_proba(X)[0, 1])
    risk_level, is_warning = _classify_risk_level(prob)

    return {
        "grid_id": str(grid_id),
        "latitude": request.latitude,
        "longitude": request.longitude,
        "fire_probability": round(prob, 4),
        "risk_level": risk_level,
        "is_fire_warning": is_warning,
        "prediction_time": datetime.now(UTC).isoformat(),
    }


@app.post("/predict/batch", response_model=list[PredictionResponse], tags=["Inference"])
def predict_batch(requests_list: list[PredictionRequest]):
    """Batch scoring for multiple spatial coordinates."""
    if not requests_list:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Batch request must contain at least one cell.",
        )
    if len(requests_list) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch size {len(requests_list)} exceeds maximum allowed ({MAX_BATCH_SIZE}).",
        )
    return [predict_cell_risk(req) for req in requests_list]


@app.post("/explain", response_model=ExplanationResponse, tags=["Explainability"])
def explain_cell_prediction(request: PredictionRequest):
    """Generate SHAP local attribution detailing the physical drivers behind the risk score."""
    if "model" not in model_bundle:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not yet initialized.",
        )

    grid_id = coords_to_grid_id(request.latitude, request.longitude) or "out_of_bounds"
    features_dict = request.features.model_dump()
    active_features = model_bundle.get("features", PROTOTYPE_FEATURES)
    features_ordered = [features_dict.get(col, 0.0) for col in active_features]

    X = np.asarray(features_ordered, dtype=float).reshape(1, -1)
    model = model_bundle["model"]
    prob = float(model.predict_proba(X)[0, 1])
    risk_level, _ = _classify_risk_level(prob)

    explanation = explain_prediction(
        model=model,
        feature_names=active_features,
        instance_values=X,
        top_k=4,
    )

    return {
        "grid_id": str(grid_id),
        "fire_probability": round(prob, 4),
        "risk_level": risk_level,
        "top_risk_drivers": explanation["top_risk_drivers"],
        "top_mitigating_factors": explanation["top_mitigating_factors"],
    }
