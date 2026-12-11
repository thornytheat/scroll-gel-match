"""Public contracts for versioned microclimate feature scaling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "air_exchange_rate",
    "rh_deviation_pct",
    "volume_to_gel_ratio",
    "seasonal_temp_span_c",
    "buffered_capacity_index",
)


class ScalerEpochMismatchError(ValueError):
    """Raised when a candidate record's rule_epoch does not match the scaler profile."""


@dataclass(frozen=True)
class FeatureAxisStats:
    """Calibrated baseline statistics for one vitrine feature axis."""

    feature_name: str
    valid_count: int
    missing_count: int
    mean: float
    std: float
    zero_variance: bool
    extreme_compressed_count: int = 0
    anchor_str: str = "0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScalerProfile:
    """Immutable versioned scaling profile locked to a curation rule epoch."""

    rule_epoch: str
    axes: tuple[FeatureAxisStats, ...]
    active_record_count: int
    masked_record_count: int

    def axis_map(self) -> dict[str, FeatureAxisStats]:
        return {axis.feature_name: axis for axis in self.axes}

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "active_record_count": self.active_record_count,
            "masked_record_count": self.masked_record_count,
            "axes": [axis.to_dict() for axis in self.axes],
        }


@dataclass(frozen=True)
class ScaledCandidateVector:
    """Standardized feature vector for one (vitrine, silica-grade) pair."""

    vitrine_id: str
    hall_id: str
    grade_code: str
    inspection_epoch_ms: int
    rule_epoch: str
    artifact_tier: str
    rh_band_half_width: float
    safety_margin_rank: int
    active_mask: bool
    relevance_label: float
    features: tuple[float, ...]
    missing_flags: tuple[bool, ...]
    extreme_flags: tuple[bool, ...]
    raw_snapshot: tuple[float | None, ...]

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.vitrine_id, self.grade_code, self.inspection_epoch_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vitrine_id": self.vitrine_id, "hall_id": self.hall_id,
            "grade_code": self.grade_code, "rule_epoch": self.rule_epoch,
            "active_mask": self.active_mask, "features": list(self.features),
            "missing_flags": list(self.missing_flags), "extreme_flags": list(self.extreme_flags),
        }
