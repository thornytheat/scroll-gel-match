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


class RetractionReplayError(ValueError):
    """Raised when a retraction cannot be reconstructed (missing replay payload or replayer).

    Retraction must never silently fall back to an unsafe rollback, so this is a hard error.
    """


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
    leaderboard: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id, "rule_epoch": self.rule_epoch,
            "version_seq": self.version_seq, "batch_id": self.batch_id,
            "is_rollback": self.is_rollback, "created_at": self.created_at,
            "weights": self.weights.to_dict(),
            "leaderboard": [dict(item) for item in self.leaderboard],
        }


@dataclass(frozen=True)
class BatchReplayRecord:
    """Durable per-batch artifact sufficient to deterministically rebuild the model.

    The replay payload is opaque to ``gallery_db`` (owned by the pipeline) and stores the
    canonicalized observations plus windowing and micro-batch parameters.  Keeping it in the
    same transaction as the checkpoint is what lets a retraction rebuild the surviving chain
    offline instead of trusting historical weight snapshots.
    """

    batch_id: str
    shard_id: str
    rule_epoch: str
    payload_sha256: str
    checkpoint_version: int
    pre_version_seq: int
    replay: dict[str, Any]
    status: str = "committed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id, "shard_id": self.shard_id,
            "rule_epoch": self.rule_epoch, "payload_sha256": self.payload_sha256,
            "checkpoint_version": self.checkpoint_version,
            "pre_version_seq": self.pre_version_seq, "status": self.status,
        }


@dataclass(frozen=True)
class EffectiveBatchState:
    """Current effective model state produced by a committed, non-retracted batch.

    After a retraction the surviving suffix is replayed, so this row (not the historical
    checkpoint) is the authoritative state for the batch and is what idempotent replays return.
    """

    batch_id: str
    rule_epoch: str
    version_seq: int
    weights: RankerWeights
    leaderboard: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id, "rule_epoch": self.rule_epoch,
            "version_seq": self.version_seq, "weights": self.weights.to_dict(),
            "leaderboard": [dict(item) for item in self.leaderboard],
        }


@dataclass(frozen=True)
class ShardRetractionPlan:
    """Read-only plan describing which batches survive and where replay must resume."""

    shard_id: str
    rule_epoch: str
    removed_batch_ids: tuple[str, ...]
    removed_checkpoint_versions: tuple[int, ...]
    restored_from_version: int
    earliest_removed_checkpoint_version: int
    start_batch_id: str
    start_weights: RankerWeights
    start_leaderboard: tuple[dict[str, Any], ...]
    replay_batches: tuple[BatchReplayRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id, "rule_epoch": self.rule_epoch,
            "removed_batch_ids": list(self.removed_batch_ids),
            "removed_checkpoint_versions": list(self.removed_checkpoint_versions),
            "restored_from_version": self.restored_from_version,
            "earliest_removed_checkpoint_version": self.earliest_removed_checkpoint_version,
            "start_batch_id": self.start_batch_id,
            "start_weights": self.start_weights.to_dict(),
            "start_leaderboard": [dict(item) for item in self.start_leaderboard],
            "replay_batches": [item.to_dict() for item in self.replay_batches],
        }


@dataclass(frozen=True)
class BatchCommitReceipt:
    """Receipt returned on fresh or idempotent replay batch commit.

    ``weights`` and ``leaderboard`` are always read from the *same* checkpoint version so a
    confirmation can never pair weights from one revision with a board from another.
    """

    batch_id: str
    shard_id: str
    rule_epoch: str
    payload_sha256: str
    version_seq: int
    idempotent_replay: bool
    status: str
    summary: dict[str, Any]
    weights: RankerWeights | None = None
    leaderboard: tuple[dict[str, Any], ...] = ()
    pre_version_seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id, "shard_id": self.shard_id,
            "rule_epoch": self.rule_epoch, "payload_sha256": self.payload_sha256,
            "version_seq": self.version_seq, "idempotent_replay": self.idempotent_replay,
            "status": self.status, "summary": self.summary,
            "weights": self.weights.to_dict() if self.weights is not None else None,
            "leaderboard": [dict(item) for item in self.leaderboard],
            "pre_version_seq": self.pre_version_seq,
        }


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
    restored_leaderboard: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id, "rule_epoch": self.rule_epoch, "reason": self.reason,
            "retracted_batch_ids": list(self.retracted_batch_ids),
            "restored_from_version": self.restored_from_version,
            "new_checkpoint_version": self.new_checkpoint_version,
            "restored_weights": self.restored_weights.to_dict(),
            "restored_leaderboard": [dict(item) for item in self.restored_leaderboard],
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
