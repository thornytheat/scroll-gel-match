"""SQLite WAL conservation vault for rule versions, idempotent batch receipts, and rollback checkpoints."""

from .contracts import (
    BatchCommitReceipt,
    BatchConflictError,
    GalleryDbSummary,
    OptimisticLockError,
    RuleVersionRecord,
    ShardNotFoundError,
    ShardRetractionReceipt,
    WeightCheckpointRecord,
)
from .service import GalleryVaultRepository

__all__ = [
    "BatchCommitReceipt",
    "BatchConflictError",
    "GalleryDbSummary",
    "GalleryVaultRepository",
    "OptimisticLockError",
    "RuleVersionRecord",
    "ShardNotFoundError",
    "ShardRetractionReceipt",
    "WeightCheckpointRecord",
]
