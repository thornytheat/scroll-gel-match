"""Public contracts and exceptions for the SQLite WAL gallery conservation repository."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from scroll_gel_match.bead_ranker.contracts import RankerWeights


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint commit supplies a stale expected_version_seq."""


class BatchConflictError(ValueError):
    """Raised when an existing batch_id is replayed with a different payload digest."""


class ShardNotFoundError(KeyError):
    """Raised when retracting a hall shard that has no committed batch record."""


@dataclass(frozen=True)
class RuleVersionRecord:
    """Registered conservation curation rule version."""

    rule_epoch: str
    description: str
    active: bool
    created_at: str
    latest_version_seq: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WeightCheckpointRecord:
    """Persisted ranker weights snapshot with monotonic version sequence."""

    checkpoint_id: int
    rule_epoch: str
    version_seq: int
    weights: RankerWeights
    batch_id: str
    is_rollback: bool
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id, "rule_epoch": self.rule_epoch,
            "version_seq": self.version_seq, "batch_id": self.batch_id,
            "is_rollback": self.is_rollback, "created_at": self.created_at,
            "weights": self.weights.to_dict(),
        }


@dataclass(frozen=True)
class BatchCommitReceipt:
    """Receipt returned on fresh or idempotent replay batch commit."""

    batch_id: str
    shard_id: str
    rule_epoch: str
    payload_sha256: str
    version_seq: int
    idempotent_replay: bool
    status: str
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShardRetractionReceipt:
    """Audit record returned after retracting a late/faulty hall shard and rolling back weights."""

    shard_id: str
    rule_epoch: str
    reason: str
    retracted_batch_ids: tuple[str, ...]
    restored_from_version: int
    new_checkpoint_version: int
    restored_weights: RankerWeights

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id, "rule_epoch": self.rule_epoch, "reason": self.reason,
            "retracted_batch_ids": list(self.retracted_batch_ids),
            "restored_from_version": self.restored_from_version,
            "new_checkpoint_version": self.new_checkpoint_version,
            "restored_weights": self.restored_weights.to_dict(),
        }


@dataclass(frozen=True)
class GalleryDbSummary:
    """Snapshot summary of database mode, rules, batches, checkpoints, and retractions."""

    db_path: str
    journal_mode: str
    rule_count: int
    checkpoint_count: int
    committed_batch_count: int
    retracted_batch_count: int
    rules: tuple[RuleVersionRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path, "journal_mode": self.journal_mode,
            "rule_count": self.rule_count, "checkpoint_count": self.checkpoint_count,
            "committed_batch_count": self.committed_batch_count,
            "retracted_batch_count": self.retracted_batch_count,
            "rules": [r.to_dict() for r in self.rules],
        }
