"""Canonical-order high-precision shifted-anchor moment reduction across hall shards."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
from typing import Iterable, Mapping, Sequence

from scroll_gel_match.rh_scaler.contracts import FEATURE_NAMES, ScaledCandidateVector

from .contracts import (
    AxisMomentAccumulator,
    HallShardDigest,
    ShardEpochConflictError,
    ShardMergeReceipt,
)

DECIMAL_PREC = 50
ZERO = Decimal(0)


def _fmt_dec(value: Decimal) -> str:
    norm = value.normalize()
    return "0" if norm == ZERO else format(norm, "f")


def _to_dec(value: float | str | Decimal) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(value if isinstance(value, str) else str(value))


def _canonical_digest_hash(
    rule_epoch: str,
    active_count: int,
    total_weight_str: str,
    weighted_label_sum_str: str,
    axes: Sequence[AxisMomentAccumulator],
) -> str:
    payload = {
        "rule_epoch": rule_epoch, "active_count": active_count,
        "total_weight": total_weight_str, "weighted_label_sum": weighted_label_sum_str,
        "axes": [
            {"n": ax.feature_name, "c": ax.active_count, "w": ax.weight_sum_str,
             "m": f"{ax.mean:.15e}", "v": f"{ax.variance:.15e}"}
            for ax in axes
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _reduce_axis_values(
    feature_name: str,
    weighted_points: Sequence[tuple[Decimal, Decimal]],
) -> AxisMomentAccumulator:
    """Reduce (value, weight) pairs around a deterministic anchor in high-precision Decimal."""
    if not weighted_points:
        return AxisMomentAccumulator(feature_name, 0, "0", "0", "0", "0", 0.0, 0.0)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        anchor = min(val for val, _ in weighted_points)
        weight_sum = sum((w for _, w in weighted_points), ZERO)
        if weight_sum <= ZERO:
            return AxisMomentAccumulator(feature_name, len(weighted_points), "0", _fmt_dec(anchor), "0", "0", 0.0, 0.0)
        shifted_sum = sum((w * (val - anchor) for val, w in weighted_points), ZERO)
        mean_shifted = shifted_sum / weight_sum
        sq_dev = sum((w * ((val - anchor) - mean_shifted) ** 2 for val, w in weighted_points), ZERO)
        sq_dev = max(ZERO, sq_dev)
        return AxisMomentAccumulator(
            feature_name, len(weighted_points), _fmt_dec(weight_sum), _fmt_dec(anchor),
            _fmt_dec(shifted_sum), _fmt_dec(sq_dev), float(anchor + mean_shifted), float(sq_dev / weight_sum),
        )


def _merge_two_axes(left: AxisMomentAccumulator, right: AxisMomentAccumulator) -> AxisMomentAccumulator:
    """Associatively combine two shifted-anchor moment accumulators via parallel-axis shift."""
    if left.feature_name != right.feature_name:
        raise ValueError(f"Axis mismatch: '{left.feature_name}' vs '{right.feature_name}'")
    if left.active_count == 0 or _to_dec(left.weight_sum_str) <= ZERO:
        return right
    if right.active_count == 0 or _to_dec(right.weight_sum_str) <= ZERO:
        return left

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        w_l, w_r = _to_dec(left.weight_sum_str), _to_dec(right.weight_sum_str)
        w_tot = w_l + w_r
        a_l, a_r = _to_dec(left.anchor_str), _to_dec(right.anchor_str)
        s_l, s_r = _to_dec(left.weighted_shifted_sum_str), _to_dec(right.weighted_shifted_sum_str)
        q_l, q_r = _to_dec(left.weighted_sq_dev_str), _to_dec(right.weighted_sq_dev_str)

        mean_l = a_l + (s_l / w_l)
        mean_r = a_r + (s_r / w_r)
        new_anchor = a_l if a_l <= a_r else a_r
        s_tot = (s_l + w_l * (a_l - new_anchor)) + (s_r + w_r * (a_r - new_anchor))
        diff = mean_r - mean_l
        q_tot = max(ZERO, q_l + q_r + (w_l * w_r / w_tot) * diff * diff)
        return AxisMomentAccumulator(
            left.feature_name, left.active_count + right.active_count, _fmt_dec(w_tot),
            _fmt_dec(new_anchor), _fmt_dec(s_tot), _fmt_dec(q_tot),
            float(new_anchor + s_tot / w_tot), float(q_tot / w_tot),
        )


class DesiccantSumService:
    """Reduces scaled vitrine micro-batches into order- and split-invariant hall shard digests."""

    def reduce_vectors(
        self,
        vectors: Iterable[ScaledCandidateVector],
        shard_id: str,
        rule_epoch: str,
        sample_weights: Mapping[tuple[str, str, int], float] | None = None,
        use_raw_values: bool = False,
    ) -> HallShardDigest:
        """Aggregate a slice of candidate vectors into a deterministic HallShardDigest."""
        ordered = sorted(vectors, key=lambda item: item.canonical_key)
        active_count = masked_count = 0
        hall_set: set[str] = set()
        member_keys: list[tuple[str, str, int]] = []
        axis_points: list[list[tuple[Decimal, Decimal]]] = [[] for _ in FEATURE_NAMES]

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            total_weight = weighted_label_sum = ZERO
            for vec in ordered:
                if vec.rule_epoch != rule_epoch:
                    raise ShardEpochConflictError(f"Vector epoch '{vec.rule_epoch}' != '{rule_epoch}'")
                rel_w = 1.0 if sample_weights is None else float(sample_weights.get(vec.canonical_key, 1.0))
                if not vec.active_mask or rel_w <= 0.0:
                    masked_count += 1
                    continue
                w_dec = _to_dec(rel_w)
                active_count += 1
                total_weight += w_dec
                weighted_label_sum += w_dec * _to_dec(vec.relevance_label)
                hall_set.add(vec.hall_id)
                member_keys.append(vec.canonical_key)
                source_vals = vec.raw_snapshot if use_raw_values else vec.features
                for idx in range(len(FEATURE_NAMES)):
                    val = source_vals[idx]
                    if val is not None and not vec.missing_flags[idx]:
                        axis_points[idx].append((_to_dec(val), w_dec))

            axes = tuple(_reduce_axis_values(FEATURE_NAMES[i], axis_points[i]) for i in range(len(FEATURE_NAMES)))
            w_str, lbl_str = _fmt_dec(total_weight), _fmt_dec(weighted_label_sum)
            digest_hash = _canonical_digest_hash(rule_epoch, active_count, w_str, lbl_str, axes)

        return HallShardDigest(
            shard_id, rule_epoch, tuple(sorted(hall_set)), active_count, masked_count,
            w_str, lbl_str, axes, digest_hash, tuple(member_keys),
        )

    def reduce_scalar_series(
        self,
        values: Sequence[float],
        feature_name: str = "rh_offset_probe",
        weights: Sequence[float] | None = None,
    ) -> AxisMomentAccumulator:
        """Directly compute shifted-anchor moments for high-offset numeric sequences."""
        if weights is not None and len(weights) != len(values):
            raise ValueError("weights length must match values length")
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            points = [
                (_to_dec(val), Decimal(1) if weights is None else _to_dec(weights[i]))
                for i, val in enumerate(values)
                if (weights is None or _to_dec(weights[i]) > ZERO)
            ]
        return _reduce_axis_values(feature_name, points)

    def merge_digests(
        self,
        digests: Sequence[HallShardDigest],
        merged_shard_id: str = "merged-hall-digest",
    ) -> ShardMergeReceipt:
        """Associatively and commutatively merge multiple hall shard digests."""
        if not digests:
            raise ValueError("Cannot merge an empty sequence of hall shard digests")
        ordered = sorted(digests, key=lambda d: (d.rule_epoch, d.shard_id, d.canonical_digest_sha256))
        target_epoch = ordered[0].rule_epoch
        for item in ordered[1:]:
            if item.rule_epoch != target_epoch:
                raise ShardEpochConflictError(f"Shard epoch '{item.rule_epoch}' != '{target_epoch}'")

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            combined_axes = list(ordered[0].axes)
            total_active, total_masked = ordered[0].active_count, ordered[0].masked_count
            total_weight, total_label = _to_dec(ordered[0].total_weight_str), _to_dec(ordered[0].weighted_label_sum_str)
            halls, keys = set(ordered[0].hall_ids), list(ordered[0].member_keys)

            for item in ordered[1:]:
                total_active += item.active_count
                total_masked += item.masked_count
                total_weight += _to_dec(item.total_weight_str)
                total_label += _to_dec(item.weighted_label_sum_str)
                halls.update(item.hall_ids)
                keys.extend(item.member_keys)
                for idx in range(len(FEATURE_NAMES)):
                    combined_axes[idx] = _merge_two_axes(combined_axes[idx], item.axes[idx])

            axes_tuple = tuple(combined_axes)
            w_str, lbl_str = _fmt_dec(total_weight), _fmt_dec(total_label)
            digest_hash = _canonical_digest_hash(target_epoch, total_active, w_str, lbl_str, axes_tuple)

        merged = HallShardDigest(
            merged_shard_id, target_epoch, tuple(sorted(halls)), total_active, total_masked,
            w_str, lbl_str, axes_tuple, digest_hash, tuple(sorted(keys)),
        )
        return ShardMergeReceipt(merged, tuple(d.shard_id for d in ordered), len(ordered), total_active, total_masked)
