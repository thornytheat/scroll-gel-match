"""Public data contracts for vitrine observation catalog and candidate slicing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SilicaGradeSpec:
    """Specification of a humidity-buffering silica-gel grade for scroll vitrines."""

    grade_code: str
    display_name: str
    nominal_rh_pct: float
    rh_band_width_pct: float
    buffering_index: float
    recommended_kg_per_m3: float
    suitable_tiers: tuple[str, ...] = ()
    safety_margin_rank: int = 10

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["suitable_tiers"] = list(self.suitable_tiers)
        return data


@dataclass(frozen=True)
class InspectionWindow:
    """Half-open inspection shift window [start_ms, end_ms)."""

    window_id: str
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if self.end_ms <= self.start_ms:
            raise ValueError(f"end_ms ({self.end_ms}) must exceed start_ms ({self.start_ms})")

    def contains(self, epoch_ms: int) -> bool:
        return self.start_ms <= epoch_ms < self.end_ms


@dataclass(frozen=True)
class VitrineObservation:
    """Raw microclimate reading for a calligraphy/painting/rubbing vitrine."""

    vitrine_id: str
    hall_id: str
    inspection_epoch_ms: int
    artifact_tier: str
    target_rh_pct: float
    rh_band_half_width: float
    measured_rh_pct: float | None
    air_exchange_rate: float | None
    volume_to_gel_ratio: float | None
    seasonal_temp_span_c: float | None
    slot_active: bool = True
    is_padding: bool = False
    preferred_grade_code: str | None = None


@dataclass(frozen=True)
class CandidatePairRecord:
    """Canonicalized (vitrine, silica-grade) pair ready for scaling and ranking."""

    vitrine_id: str
    hall_id: str
    grade_code: str
    inspection_epoch_ms: int
    rule_epoch: str
    artifact_tier: str
    target_rh_pct: float
    rh_band_half_width: float
    measured_rh_pct: float | None
    air_exchange_rate: float | None
    rh_deviation_pct: float | None
    volume_to_gel_ratio: float | None
    seasonal_temp_span_c: float | None
    buffered_capacity_index: float | None
    safety_margin_rank: int
    active_mask: bool
    relevance_label: float = 0.0
    mask_reason: str = ""

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.vitrine_id, self.grade_code, self.inspection_epoch_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vitrine_id": self.vitrine_id, "hall_id": self.hall_id,
            "grade_code": self.grade_code, "inspection_epoch_ms": self.inspection_epoch_ms,
            "rule_epoch": self.rule_epoch, "active_mask": self.active_mask,
            "mask_reason": self.mask_reason, "relevance_label": self.relevance_label,
        }


@dataclass(frozen=True)
class CatalogShardSlice:
    """Deterministic micro-batch or hall shard slice of candidate pairs."""

    shard_id: str
    hall_id: str
    rule_epoch: str
    records: tuple[CandidatePairRecord, ...]
    active_count: int
    masked_count: int


@dataclass(frozen=True)
class CatalogIngestReport:
    """Summary of window clipping, padding masking, and candidate pair assembly."""

    rule_epoch: str
    total_observations: int
    accepted_observations: int
    dropped_boundary_count: int
    masked_padding_pairs: int
    active_pairs: int
    records: tuple[CandidatePairRecord, ...]
    dropped_vitrine_ids: tuple[str, ...] = field(default_factory=tuple)
