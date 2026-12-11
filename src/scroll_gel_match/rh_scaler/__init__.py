"""Versioned vitrine humidity feature scaling with sentinel isolation and extreme-scale stability."""

from .contracts import (
    FEATURE_NAMES,
    FeatureAxisStats,
    ScaledCandidateVector,
    ScalerEpochMismatchError,
    ScalerProfile,
)
from .service import RhScalerService, compress_extreme_scalar, is_missing_sentinel

__all__ = [
    "FEATURE_NAMES",
    "FeatureAxisStats",
    "RhScalerService",
    "ScaledCandidateVector",
    "ScalerEpochMismatchError",
    "ScalerProfile",
    "compress_extreme_scalar",
    "is_missing_sentinel",
]
