"""Safety adjudication, gasket-leak outlier damping, and rare silk scroll long-tail preservation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
from typing import Iterable, Sequence

from scroll_gel_match.rh_scaler.contracts import ScaledCandidateVector

from .contracts import (
    GuardAuditReport,
    GuardDecision,
    GuardIncident,
    VitrineSafetyPolicy,
)

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[3] / "config" / "vitrine_limits.json"
MAD_SCALE_FACTOR = 1.4826


def load_vitrine_safety_policy(config_path: Path | str | None = None) -> VitrineSafetyPolicy:
    """Load vitrine safety limits and rare conservation tiers from JSON."""
    target = Path(config_path) if config_path is not None else DEFAULT_POLICY_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    b = payload.get("physical_bounds", {})
    return VitrineSafetyPolicy(
        policy_version=str(payload.get("policy_version", "VITRINE-LIMITS-2026Q1")),
        min_rh_pct=float(b.get("min_rh_pct", 12.0)),
        max_rh_pct=float(b.get("max_rh_pct", 92.0)),
        min_air_exchange_rate=float(b.get("min_air_exchange_rate", 0.01)),
        max_air_exchange_rate=float(b.get("max_air_exchange_rate", 4.5)),
        max_rh_deviation_pct=float(b.get("max_rh_deviation_pct", 22.0)),
        min_volume_to_gel_ratio=float(b.get("min_volume_to_gel_ratio", 15.0)),
        max_volume_to_gel_ratio=float(b.get("max_volume_to_gel_ratio", 450.0)),
        max_seasonal_temp_span_c=float(b.get("max_seasonal_temp_span_c", 18.0)),
        protected_tiers=tuple(str(t) for t in payload.get("protected_tiers", ("song_yuan_silk", "tang_hemp_scroll", "rare_rubbing"))),
        narrow_band_threshold_pct=float(payload.get("narrow_band_threshold_pct", 2.5)),
        outlier_mad_sigma=float(payload.get("outlier_mad_sigma", 4.5)),
        outlier_damping_weight=float(payload.get("outlier_damping_weight", 0.12)),
    )


def _robust_axis_thresholds(vectors: Sequence[ScaledCandidateVector], sigma: float) -> tuple[tuple[float, float], ...]:
    """Compute per-axis (median, robust_scale) across active vectors."""
    if not vectors:
        return ()
    stats: list[tuple[float, float]] = []
    for axis in range(len(vectors[0].features)):
        vals = [v.features[axis] for v in vectors if v.active_mask and not v.missing_flags[axis]]
        if len(vals) < 4:
            stats.append((0.0, float("inf")))
            continue
        med = float(median(vals))
        mad = float(median([abs(x - med) for x in vals]))
        stats.append((med, max(mad * MAD_SCALE_FACTOR, 0.35) * sigma))
    return tuple(stats)


class MoldGuardService:
    """Evaluates vitrine candidate vectors for physical safety, probe spikes, and rare preservation."""

    def __init__(self, policy: VitrineSafetyPolicy | None = None) -> None:
        self._policy = policy if policy is not None else load_vitrine_safety_policy()

    @property
    def policy(self) -> VitrineSafetyPolicy:
        return self._policy

    def _is_protected_rare(self, vec: ScaledCandidateVector) -> bool:
        return vec.artifact_tier in self._policy.protected_tiers or vec.rh_band_half_width <= self._policy.narrow_band_threshold_pct

    def _check_hard_physical_violation(self, vec: ScaledCandidateVector) -> str | None:
        air_ex, rh_dev, vol_ratio, temp_span, _ = vec.raw_snapshot
        if air_ex is not None and not vec.missing_flags[0]:
            if air_ex < 0.0:
                return f"negative_air_exchange:{air_ex}"
            if air_ex > self._policy.max_air_exchange_rate * 2.5:
                return f"catastrophic_gasket_breach:{air_ex}"
        if rh_dev is not None and not vec.missing_flags[1] and abs(rh_dev) > self._policy.max_rh_deviation_pct * 2.0:
            return f"extreme_humidity_hazard:{rh_dev}"
        if vol_ratio is not None and not vec.missing_flags[2] and vol_ratio <= 0.0:
            return f"invalid_volume_ratio:{vol_ratio}"
        if temp_span is not None and not vec.missing_flags[3] and (temp_span < 0.0 or temp_span > self._policy.max_seasonal_temp_span_c * 2.5):
            return f"extreme_thermal_shock:{temp_span}"
        return None

    def _check_seal_or_probe_anomaly(
        self,
        vec: ScaledCandidateVector,
        robust_bounds: Sequence[tuple[float, float]],
        is_rare: bool,
    ) -> str | None:
        air_ex, rh_dev, vol_ratio, temp_span, _ = vec.raw_snapshot
        if air_ex is not None and not vec.missing_flags[0] and air_ex > self._policy.max_air_exchange_rate:
            return f"gasket_seal_leakage:{air_ex:.2f}"
        if rh_dev is not None and not vec.missing_flags[1] and abs(rh_dev) > self._policy.max_rh_deviation_pct:
            return f"probe_rh_spike:{rh_dev:.2f}"
        if temp_span is not None and not vec.missing_flags[3] and temp_span > self._policy.max_seasonal_temp_span_c:
            return f"seasonal_temp_spike:{temp_span:.2f}"
        if is_rare:
            return None
        if vol_ratio is not None and not vec.missing_flags[2] and vol_ratio > self._policy.max_volume_to_gel_ratio:
            return f"underfilled_gel_tray:{vol_ratio:.1f}"
        for idx, (med, limit) in enumerate(robust_bounds):
            if not math.isinf(limit) and not vec.missing_flags[idx] and abs(vec.features[idx] - med) > limit:
                return f"robust_spike_axis_{idx}"
        return None

    def audit_vectors(self, vectors: Iterable[ScaledCandidateVector]) -> GuardAuditReport:
        """Score reliability weights for all candidate vectors while protecting valid rare scrolls."""
        ordered = sorted(vectors, key=lambda v: v.canonical_key)
        robust_bounds = _robust_axis_thresholds(ordered, self._policy.outlier_mad_sigma)
        decisions: list[GuardDecision] = []
        incidents: list[GuardIncident] = []
        counts = {"normal": 0, "protected_rare": 0, "damped_outlier": 0, "quarantined": 0, "masked_padding": 0}

        for vec in ordered:
            if not vec.active_mask:
                status, weight, is_rare, reason = "masked_padding", 0.0, False, "inactive_or_padding_slot"
            else:
                is_rare = self._is_protected_rare(vec)
                hard_violation = self._check_hard_physical_violation(vec)
                if hard_violation is not None:
                    status, weight, reason = "quarantined", 0.0, hard_violation
                    incidents.append(GuardIncident(vec.vitrine_id, vec.hall_id, vec.grade_code, "critical", "PHYSICAL_BOUND_BREACH", hard_violation))
                else:
                    anomaly = self._check_seal_or_probe_anomaly(vec, robust_bounds, is_rare=is_rare)
                    if anomaly is not None:
                        status, weight, reason = "damped_outlier", self._policy.outlier_damping_weight, anomaly
                        incidents.append(GuardIncident(vec.vitrine_id, vec.hall_id, vec.grade_code, "warn", "SEAL_OR_PROBE_ANOMALY", anomaly))
                    elif is_rare:
                        status, weight, reason = "protected_rare", 1.0, f"protected_tier:{vec.artifact_tier}"
                    else:
                        status, weight, reason = "normal", 1.0, "within_conservation_bounds"
            counts[status] += 1
            decisions.append(GuardDecision(vec.canonical_key, vec.vitrine_id, vec.hall_id, vec.grade_code, status, weight, is_rare, reason))

        return GuardAuditReport(
            self._policy.policy_version, len(ordered), counts["normal"], counts["protected_rare"],
            counts["damped_outlier"], counts["quarantined"], counts["masked_padding"],
            tuple(decisions), tuple(incidents),
        )
