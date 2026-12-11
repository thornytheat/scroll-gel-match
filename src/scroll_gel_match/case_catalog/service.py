"""Catalog ingestion, window clipping, padding mask, and deterministic micro-batch slicing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from .contracts import (
    CandidatePairRecord,
    CatalogIngestReport,
    CatalogShardSlice,
    InspectionWindow,
    SilicaGradeSpec,
    VitrineObservation,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "silica_grades.json"
SENTINEL_MISSING_VALUES = (-999.0, -9999.0, -99999.0)


def load_silica_grade_catalog(config_path: Path | str | None = None) -> tuple[SilicaGradeSpec, ...]:
    """Load silica-gel grade specifications from JSON configuration."""
    target = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    specs = [
        SilicaGradeSpec(
            grade_code=str(raw["grade_code"]).strip(),
            display_name=str(raw["display_name"]).strip(),
            nominal_rh_pct=float(raw["nominal_rh_pct"]),
            rh_band_width_pct=float(raw["rh_band_width_pct"]),
            buffering_index=float(raw["buffering_index"]),
            recommended_kg_per_m3=float(raw["recommended_kg_per_m3"]),
            suitable_tiers=tuple(str(t) for t in raw.get("suitable_tiers", [])),
            safety_margin_rank=int(raw.get("safety_margin_rank", 10)),
        )
        for raw in payload.get("grades", [])
    ]
    specs.sort(key=lambda item: (item.safety_margin_rank, item.grade_code))
    return tuple(specs)


def _is_missing_numeric(value: float | None) -> bool:
    if value is None or not isinstance(value, (int, float)):
        return True
    return math.isnan(value) or math.isinf(value) or float(value) in SENTINEL_MISSING_VALUES


def _compute_relevance_label(obs: VitrineObservation, grade: SilicaGradeSpec) -> float:
    if obs.preferred_grade_code:
        return 1.0 if obs.preferred_grade_code == grade.grade_code else 0.0
    rh_gap = abs(obs.target_rh_pct - grade.nominal_rh_pct)
    tier_match = 1.0 if (not grade.suitable_tiers or obs.artifact_tier in grade.suitable_tiers) else 0.25
    band_bonus = 0.2 if grade.rh_band_width_pct <= max(obs.rh_band_half_width * 1.4, 2.5) else 0.0
    return round(min(1.0, max(0.0, 1.0 - rh_gap / 10.0) * tier_match + band_bonus), 6)


class CaseCatalogService:
    """Ingests vitrine readings, clips inspection windows, masks padding, and slices batches."""

    def __init__(self, grades: Sequence[SilicaGradeSpec] | None = None) -> None:
        loaded = tuple(grades) if grades is not None else load_silica_grade_catalog()
        if not loaded:
            raise ValueError("Silica grade catalog cannot be empty")
        self._grades = tuple(sorted(loaded, key=lambda g: (g.safety_margin_rank, g.grade_code)))

    @property
    def grades(self) -> tuple[SilicaGradeSpec, ...]:
        return self._grades

    def _classify_slot_mask(self, obs: VitrineObservation, grade_code: str) -> tuple[bool, str]:
        if obs.is_padding:
            return False, "padding_slot"
        if not obs.slot_active:
            return False, "inactive_vitrine_slot"
        vid = obs.vitrine_id.strip()
        if not vid:
            return False, "empty_vitrine_id"
        if vid.upper().startswith(("PAD_", "EMPTY_", "DUMMY_")):
            return False, "placeholder_vitrine_prefix"
        if not grade_code.strip():
            return False, "empty_grade_code"
        return True, ""

    def ingest_observations(
        self,
        observations: Iterable[VitrineObservation],
        rule_epoch: str,
        window: InspectionWindow | None = None,
    ) -> CatalogIngestReport:
        """Expand vitrine observations into canonical candidate pairs with window clipping."""
        obs_list = list(observations)
        dropped_ids: list[str] = []
        accepted: list[VitrineObservation] = []
        for obs in obs_list:
            if window is not None and not window.contains(obs.inspection_epoch_ms):
                dropped_ids.append(obs.vitrine_id)
            else:
                accepted.append(obs)

        pairs: list[CandidatePairRecord] = []
        active_pairs = masked_pairs = 0
        for obs in accepted:
            for grade in self._grades:
                active_mask, mask_reason = self._classify_slot_mask(obs, grade.grade_code)
                rh_dev = None if _is_missing_numeric(obs.measured_rh_pct) else float(obs.measured_rh_pct) - float(grade.nominal_rh_pct)
                pairs.append(
                    CandidatePairRecord(
                        vitrine_id=obs.vitrine_id.strip(),
                        hall_id=obs.hall_id.strip() or "HALL-DEFAULT",
                        grade_code=grade.grade_code,
                        inspection_epoch_ms=int(obs.inspection_epoch_ms),
                        rule_epoch=rule_epoch,
                        artifact_tier=obs.artifact_tier.strip() or "general_calligraphy",
                        target_rh_pct=float(obs.target_rh_pct),
                        rh_band_half_width=float(obs.rh_band_half_width),
                        measured_rh_pct=obs.measured_rh_pct,
                        air_exchange_rate=obs.air_exchange_rate,
                        rh_deviation_pct=rh_dev,
                        volume_to_gel_ratio=obs.volume_to_gel_ratio,
                        seasonal_temp_span_c=obs.seasonal_temp_span_c,
                        buffered_capacity_index=float(grade.buffering_index) if active_mask else None,
                        safety_margin_rank=grade.safety_margin_rank,
                        active_mask=active_mask,
                        relevance_label=_compute_relevance_label(obs, grade) if active_mask else 0.0,
                        mask_reason=mask_reason,
                    )
                )
                if active_mask:
                    active_pairs += 1
                else:
                    masked_pairs += 1

        pairs.sort(key=lambda item: item.canonical_key)
        return CatalogIngestReport(
            rule_epoch=rule_epoch,
            total_observations=len(obs_list),
            accepted_observations=len(accepted),
            dropped_boundary_count=len(dropped_ids),
            masked_padding_pairs=masked_pairs,
            active_pairs=active_pairs,
            records=tuple(pairs),
            dropped_vitrine_ids=tuple(sorted(dropped_ids)),
        )

    def slice_micro_batches(
        self,
        records: Sequence[CandidatePairRecord],
        batch_size: int,
        rule_epoch: str,
        preserve_input_order: bool = False,
    ) -> tuple[CatalogShardSlice, ...]:
        """Partition candidate records into deterministic micro-batches."""
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        ordered = list(records) if preserve_input_order else sorted(records, key=lambda r: r.canonical_key)
        slices: list[CatalogShardSlice] = []
        for idx in range(0, len(ordered), batch_size):
            chunk = tuple(ordered[idx : idx + batch_size])
            active_cnt = sum(1 for item in chunk if item.active_mask)
            halls = sorted({item.hall_id for item in chunk})
            hall_tag = halls[0] if len(halls) == 1 else "MULTI-HALL"
            slices.append(CatalogShardSlice(f"{rule_epoch}:mb-{idx // batch_size:04d}", hall_tag, rule_epoch, chunk, active_cnt, len(chunk) - active_cnt))
        return tuple(slices)

    def partition_by_hall(self, records: Sequence[CandidatePairRecord], rule_epoch: str) -> tuple[CatalogShardSlice, ...]:
        """Group records by exhibition hall with canonical ordering inside each shard."""
        buckets: dict[str, list[CandidatePairRecord]] = {}
        for rec in records:
            buckets.setdefault(rec.hall_id, []).append(rec)
        shards: list[CatalogShardSlice] = []
        for hall_id in sorted(buckets):
            chunk = tuple(sorted(buckets[hall_id], key=lambda r: r.canonical_key))
            active_cnt = sum(1 for item in chunk if item.active_mask)
            shards.append(CatalogShardSlice(f"{rule_epoch}:hall-{hall_id}", hall_id, rule_epoch, chunk, active_cnt, len(chunk) - active_cnt))
        return tuple(shards)
