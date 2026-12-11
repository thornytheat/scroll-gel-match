"""Public contracts for deterministic multi-hall shard moment aggregation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class ShardEpochConflictError(ValueError):
    """Raised when attempting to merge hall shards from incompatible rule epochs."""


@dataclass(frozen=True)
class AxisMomentAccumulator:
    """High-precision shifted first and second moment state for one feature axis."""

    feature_name: str
    active_count: int
    weight_sum_str: str
    anchor_str: str
    weighted_shifted_sum_str: str
    weighted_sq_dev_str: str
    mean: float
    variance: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HallShardDigest:
    """Order-invariant and split-invariant statistical digest for a hall micro-batch."""

    shard_id: str
    rule_epoch: str
    hall_ids: tuple[str, ...]
    active_count: int
    masked_count: int
    total_weight_str: str
    weighted_label_sum_str: str
    axes: tuple[AxisMomentAccumulator, ...]
    canonical_digest_sha256: str
    member_keys: tuple[tuple[str, str, int], ...] = ()

    @property
    def total_weight(self) -> float:
        return float(self.total_weight_str)

    @property
    def weighted_mean_label(self) -> float:
        w = float(self.total_weight_str)
        return 0.0 if w <= 0.0 else float(self.weighted_label_sum_str) / w

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id, "rule_epoch": self.rule_epoch,
            "hall_ids": list(self.hall_ids), "active_count": self.active_count,
            "masked_count": self.masked_count, "total_weight_str": self.total_weight_str,
            "weighted_label_sum_str": self.weighted_label_sum_str,
            "canonical_digest_sha256": self.canonical_digest_sha256,
            "axes": [axis.to_dict() for axis in self.axes],
        }


@dataclass(frozen=True)
class ShardMergeReceipt:
    """Summary of merging one or more hall shard digests into a unified digest."""

    merged_digest: HallShardDigest
    source_shard_ids: tuple[str, ...]
    source_shard_count: int
    total_active_count: int
    total_masked_count: int
