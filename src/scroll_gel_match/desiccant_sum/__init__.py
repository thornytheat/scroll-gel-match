"""Deterministic multi-hall shard moment reduction for vitrine micro-batches."""

from .contracts import (
    AxisMomentAccumulator,
    HallShardDigest,
    ShardEpochConflictError,
    ShardMergeReceipt,
)
from .service import DesiccantSumService

__all__ = [
    "AxisMomentAccumulator",
    "DesiccantSumService",
    "HallShardDigest",
    "ShardEpochConflictError",
    "ShardMergeReceipt",
]
