"""SQLite WAL conservation vault for rule versions, idempotent batch receipts, and rollback checkpoints."""

from .contracts import (
    BatchCommitReceipt,
    BatchConflictError,
    BatchReplayRecord,
    EffectiveBatchState,
    GalleryDbSummary,
    OptimisticLockError,
    RetractionReplayError,
    RuleVersionRecord,
    ShardNotFoundError,
    ShardRetractionPlan,
    ShardRetractionReceipt,
    WeightCheckpointRecord,
)
from .service import BatchReplayer, GalleryVaultRepository

__all__ = [
    "BatchCommitReceipt",
    "BatchConflictError",
    "BatchReplayRecord",
    "BatchReplayer",
    "EffectiveBatchState",
    "GalleryDbSummary",
    "GalleryVaultRepository",
    "OptimisticLockError",
    "RetractionReplayError",
    "RuleVersionRecord",
    "ShardNotFoundError",
    "ShardRetractionPlan",
    "ShardRetractionReceipt",
    "WeightCheckpointRecord",
]
