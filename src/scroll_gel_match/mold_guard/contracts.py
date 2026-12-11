"""Public contracts for vitrine safety bounds, outlier damping, and rare artifact preservation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class VitrineSafetyPolicy:
    """Physical and statistical safety policy for scroll vitrine telemetry."""

    policy_version: str
    min_rh_pct: float = 12.0
    max_rh_pct: float = 92.0
    min_air_exchange_rate: float = 0.01
    max_air_exchange_rate: float = 4.5
    max_rh_deviation_pct: float = 22.0
    min_volume_to_gel_ratio: float = 15.0
    max_volume_to_gel_ratio: float = 450.0
    max_seasonal_temp_span_c: float = 18.0
    protected_tiers: tuple[str, ...] = ("song_yuan_silk", "tang_hemp_scroll", "rare_rubbing")
    narrow_band_threshold_pct: float = 2.5
    outlier_mad_sigma: float = 4.5
    outlier_damping_weight: float = 0.12

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["protected_tiers"] = list(self.protected_tiers)
        return data


@dataclass(frozen=True)
class GuardDecision:
    """Per-candidate reliability weight and safety verdict."""

    canonical_key: tuple[str, str, int]
    vitrine_id: str
    hall_id: str
    grade_code: str
    status: str
    reliability_weight: float
    protected_rare: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "vitrine_id": self.vitrine_id, "hall_id": self.hall_id,
            "grade_code": self.grade_code, "status": self.status,
            "reliability_weight": self.reliability_weight,
            "protected_rare": self.protected_rare, "reason": self.reason,
        }


@dataclass(frozen=True)
class GuardIncident:
    """Audit ticket emitted when a vitrine exhibits seal leakage or sensor spike."""

    vitrine_id: str
    hall_id: str
    grade_code: str
    severity: str
    code: str
    detail: str


@dataclass(frozen=True)
class GuardAuditReport:
    """Aggregated safety audit outcome and per-key reliability weights."""

    policy_version: str
    total_vectors: int
    normal_count: int
    protected_rare_count: int
    damped_outlier_count: int
    quarantined_count: int
    masked_count: int
    decisions: tuple[GuardDecision, ...]
    incidents: tuple[GuardIncident, ...]

    def weight_map(self) -> dict[tuple[str, str, int], float]:
        return {dec.canonical_key: dec.reliability_weight for dec in self.decisions}

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version, "total_vectors": self.total_vectors,
            "normal_count": self.normal_count, "protected_rare_count": self.protected_rare_count,
            "damped_outlier_count": self.damped_outlier_count, "quarantined_count": self.quarantined_count,
            "masked_count": self.masked_count, "incident_count": len(self.incidents),
        }
