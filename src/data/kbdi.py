"""KBDI Data & Hazard Classification Utilities.

Re-exports KBDI calculation and classification functions for operational workflows.
"""

from __future__ import annotations

from src.features.kbdi import (
    classify_kbdi_danger,
    compute_kbdi,
    compute_kbdi_for_study_period,
    mean_annual_rainfall_mm,
)

__all__ = [
    "classify_kbdi_danger",
    "compute_kbdi",
    "compute_kbdi_for_study_period",
    "mean_annual_rainfall_mm",
]
