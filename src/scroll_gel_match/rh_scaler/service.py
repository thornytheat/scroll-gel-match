"""Feature scaling service with sentinel isolation, extreme-scale compression, and zero-variance guard."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from scroll_gel_match.case_catalog.contracts import CandidatePairRecord

from .contracts import (
    FEATURE_NAMES,
    FeatureAxisStats,
    ScaledCandidateVector,
    ScalerEpochMismatchError,
    ScalerProfile,
)

SENTINEL_CODES = frozenset({-999.0, -9999.0, -99999.0})
EXTREME_UPPER_THRESHOLD = 1e12
EXTREME_LOWER_THRESHOLD = 1e-12
ZERO_VARIANCE_EPS = 1e-15
DECIMAL_PRECISION = 50


def is_missing_sentinel(value: float | int | None) -> bool:
    """Return True if a raw sensor value is None, non-finite, or a known missing sentinel."""
    if value is None or isinstance(value, bool):
        return True
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return True
    return math.isnan(numeric) or math.isinf(numeric) or numeric in SENTINEL_CODES


def compress_extreme_scalar(value: float) -> tuple[float, bool]:
    """Map extreme-magnitude scalars smoothly into a finite safe range without overflow/underflow."""
    abs_val = abs(value)
    if abs_val == 0.0:
        return 0.0, False
    sign = -1.0 if value < 0.0 else 1.0
    if abs_val > EXTREME_UPPER_THRESHOLD:
        return sign * (12.0 + (math.log10(abs_val) - 12.0) * 1.5), True
    if abs_val < EXTREME_LOWER_THRESHOLD:
        return sign * (1e-6 / (1.0 + abs(math.log10(abs_val) + 12.0))), True
    return float(value), False


def _extract_raw_tuple(rec: CandidatePairRecord) -> tuple[float | None, ...]:
    return (
        rec.air_exchange_rate,
        rec.rh_deviation_pct,
        rec.volume_to_gel_ratio,
        rec.seasonal_temp_span_c,
        rec.buffered_capacity_index,
    )


def _compute_axis_moments_decimal(values: Sequence[float]) -> tuple[float, float, str]:
    """Compute exact shifted mean and population std in high-precision Decimal."""
    if not values:
        return 0.0, 0.0, "0"
    ordered = sorted(values)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        dec_vals = [Decimal(str(v)) for v in ordered]
        anchor = dec_vals[0]
        count = Decimal(len(dec_vals))
        shifted = [v - anchor for v in dec_vals]
        mean_shifted = sum(shifted, Decimal(0)) / count
        sq_dev = sum((s - mean_shifted) * (s - mean_shifted) for s in shifted)
        var_dec = max(Decimal(0), sq_dev / count)
        return float(anchor + mean_shifted), float(var_dec.sqrt()), format(anchor, "f")


class RhScalerService:
    """Fits versioned vitrine feature statistics and transforms candidate pairs deterministically."""

    def __init__(self, clip_z: float = 12.0) -> None:
        if clip_z <= 0.0:
            raise ValueError("clip_z must be positive")
        self._clip_z = float(clip_z)

    def fit(self, records: Iterable[CandidatePairRecord], rule_epoch: str) -> ScalerProfile:
        """Fit a rule-epoch-locked scaling profile using only active, non-missing entries."""
        ordered = sorted(records, key=lambda r: r.canonical_key)
        active_count = masked_count = 0
        buckets: list[list[float]] = [[] for _ in FEATURE_NAMES]
        missing_counts = [0] * len(FEATURE_NAMES)
        extreme_counts = [0] * len(FEATURE_NAMES)

        for rec in ordered:
            if rec.rule_epoch != rule_epoch:
                raise ScalerEpochMismatchError(f"Record epoch '{rec.rule_epoch}' != '{rule_epoch}'")
            if not rec.active_mask:
                masked_count += 1
                continue
            active_count += 1
            for idx, raw_val in enumerate(_extract_raw_tuple(rec)):
                if is_missing_sentinel(raw_val):
                    missing_counts[idx] += 1
                    continue
                compressed, was_extreme = compress_extreme_scalar(float(raw_val))
                extreme_counts[idx] += int(was_extreme)
                buckets[idx].append(compressed)

        axes: list[FeatureAxisStats] = []
        for idx, name in enumerate(FEATURE_NAMES):
            mean_val, std_val, anchor_str = _compute_axis_moments_decimal(buckets[idx])
            zero_var = std_val <= ZERO_VARIANCE_EPS or len(buckets[idx]) <= 1
            axes.append(
                FeatureAxisStats(
                    name, len(buckets[idx]), missing_counts[idx], mean_val,
                    0.0 if zero_var else std_val, zero_var, extreme_counts[idx], anchor_str,
                )
            )
        return ScalerProfile(rule_epoch, tuple(axes), active_count, masked_count)

    def transform_record(self, record: CandidatePairRecord, profile: ScalerProfile) -> ScaledCandidateVector:
        """Transform a single candidate pair under a locked ScalerProfile."""
        if record.rule_epoch != profile.rule_epoch:
            raise ScalerEpochMismatchError(
                f"Cannot transform epoch '{record.rule_epoch}' with profile '{profile.rule_epoch}'"
            )
        raw_tuple = _extract_raw_tuple(record)
        scaled: list[float] = []
        missing_flags: list[bool] = []
        extreme_flags: list[bool] = []

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            for idx, raw_val in enumerate(raw_tuple):
                axis = profile.axes[idx]
                if not record.active_mask or is_missing_sentinel(raw_val):
                    scaled.append(0.0)
                    missing_flags.append(True)
                    extreme_flags.append(False)
                    continue
                compressed, was_extreme = compress_extreme_scalar(float(raw_val))
                missing_flags.append(False)
                extreme_flags.append(was_extreme)
                if axis.zero_variance or axis.std <= ZERO_VARIANCE_EPS:
                    scaled.append(0.0)
                else:
                    z_dec = (Decimal(str(compressed)) - Decimal(str(axis.mean))) / Decimal(str(axis.std))
                    scaled.append(max(-self._clip_z, min(self._clip_z, float(z_dec))))

        return ScaledCandidateVector(
            record.vitrine_id, record.hall_id, record.grade_code, record.inspection_epoch_ms,
            record.rule_epoch, record.artifact_tier, record.rh_band_half_width, record.safety_margin_rank,
            record.active_mask, record.relevance_label, tuple(scaled), tuple(missing_flags),
            tuple(extreme_flags), raw_tuple,
        )

    def transform_batch(
        self,
        records: Iterable[CandidatePairRecord],
        profile: ScalerProfile,
        preserve_order: bool = False,
    ) -> tuple[ScaledCandidateVector, ...]:
        """Transform a collection of candidate pairs with deterministic ordering."""
        items = list(records) if preserve_order else sorted(records, key=lambda r: r.canonical_key)
        return tuple(self.transform_record(rec, profile) for rec in items)
