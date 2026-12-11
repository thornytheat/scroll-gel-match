"""SQLite WAL repository for curation rule versions, idempotent batches, and rollback checkpoints."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

from scroll_gel_match.bead_ranker.contracts import RankerWeights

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

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS rule_versions (rule_epoch TEXT PRIMARY KEY, description TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS weight_checkpoints (checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_epoch TEXT NOT NULL, version_seq INTEGER NOT NULL, step_count INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, weights_sha256 TEXT NOT NULL, batch_id TEXT NOT NULL, is_rollback INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, FOREIGN KEY (rule_epoch) REFERENCES rule_versions(rule_epoch), UNIQUE(rule_epoch, version_seq));"
    "CREATE TABLE IF NOT EXISTS shard_batches (batch_id TEXT PRIMARY KEY, shard_id TEXT NOT NULL, rule_epoch TEXT NOT NULL, payload_sha256 TEXT NOT NULL, status TEXT NOT NULL, checkpoint_version INTEGER NOT NULL, pre_version_seq INTEGER NOT NULL, summary_json TEXT NOT NULL, created_at TEXT NOT NULL, FOREIGN KEY (rule_epoch) REFERENCES rule_versions(rule_epoch));"
    "CREATE TABLE IF NOT EXISTS shard_retractions (retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT NOT NULL, rule_epoch TEXT NOT NULL, reason TEXT NOT NULL, restored_from_version INTEGER NOT NULL, new_checkpoint_version INTEGER NOT NULL, created_at TEXT NOT NULL, FOREIGN KEY (rule_epoch) REFERENCES rule_versions(rule_epoch));"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class GalleryVaultRepository:
    """Thread-safe SQLite WAL repository with idempotent commits and optimistic locking."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.execute("PRAGMA journal_mode = WAL;")
        row = cur.fetchone()
        self._journal_mode = str(row[0]).lower() if row else "unknown"
        cur.execute("PRAGMA synchronous = NORMAL;")
        cur.execute("PRAGMA busy_timeout = 3000;")
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def _row_to_checkpoint(self, row: sqlite3.Row) -> WeightCheckpointRecord:
        rw = RankerWeights(str(row["rule_epoch"]), tuple(float(v) for v in json.loads(row["weights_json"])), float(row["bias"]), int(row["step_count"]), str(row["weights_sha256"]))
        return WeightCheckpointRecord(int(row["checkpoint_id"]), str(row["rule_epoch"]), int(row["version_seq"]), rw, str(row["batch_id"]), bool(row["is_rollback"]), str(row["created_at"]))

    def _insert_checkpoint(self, rule_epoch: str, version_seq: int, weights: RankerWeights, batch_id: str, is_rollback: bool, created_at: str) -> None:
        self._conn.execute(
            "INSERT INTO weight_checkpoints (rule_epoch, version_seq, step_count, weights_json, bias, weights_sha256, batch_id, is_rollback, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (rule_epoch, version_seq, weights.step_count, json.dumps(list(weights.weights)), weights.bias, weights.weights_sha256, batch_id, int(is_rollback), created_at),
        )

    def register_rule_version(self, rule_epoch: str, description: str, initial_weights: RankerWeights) -> RuleVersionRecord:
        """Create a curation rule version and seed version_seq=0 baseline checkpoint."""
        if initial_weights.rule_epoch != rule_epoch:
            raise ValueError(f"Initial weights epoch '{initial_weights.rule_epoch}' != '{rule_epoch}'")
        now = _utc_now()
        with self._lock:
            existing = self._conn.execute("SELECT rule_epoch, description, active, created_at FROM rule_versions WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
            if existing is None:
                self._conn.execute("INSERT INTO rule_versions (rule_epoch, description, active, created_at) VALUES (?, ?, 1, ?)", (rule_epoch, description, now))
                self._insert_checkpoint(rule_epoch, 0, initial_weights, "__seed__", False, now)
                self._conn.commit()
                return RuleVersionRecord(rule_epoch, description, True, now, 0)
            latest = self.get_latest_checkpoint(rule_epoch)
            return RuleVersionRecord(str(existing["rule_epoch"]), str(existing["description"]), bool(existing["active"]), str(existing["created_at"]), latest.version_seq if latest else 0)

    def get_latest_checkpoint(self, rule_epoch: str) -> WeightCheckpointRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_epoch = ? ORDER BY version_seq DESC LIMIT 1", (rule_epoch,)).fetchone()
            return self._row_to_checkpoint(row) if row is not None else None

    def get_checkpoint_by_version(self, rule_epoch: str, version_seq: int) -> WeightCheckpointRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_epoch = ? AND version_seq = ?", (rule_epoch, version_seq)).fetchone()
            return self._row_to_checkpoint(row) if row is not None else None

    def commit_batch_checkpoint(
        self, batch_id: str, shard_id: str, rule_epoch: str, payload_sha256: str,
        expected_version_seq: int, new_weights: RankerWeights, summary: dict[str, Any] | None = None,
    ) -> BatchCommitReceipt:
        """Atomically commit a ranker weight checkpoint with idempotency and optimistic lock."""
        if new_weights.rule_epoch != rule_epoch:
            raise ValueError(f"Weights epoch '{new_weights.rule_epoch}' != '{rule_epoch}'")
        summary_data = dict(summary or {})
        with self._lock:
            existing = self._conn.execute("SELECT * FROM shard_batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if existing is not None:
                if str(existing["payload_sha256"]) != payload_sha256:
                    raise BatchConflictError(f"Batch '{batch_id}' already committed with different payload digest")
                return BatchCommitReceipt(str(existing["batch_id"]), str(existing["shard_id"]), str(existing["rule_epoch"]), str(existing["payload_sha256"]), int(existing["checkpoint_version"]), True, str(existing["status"]), json.loads(existing["summary_json"]))
            latest = self.get_latest_checkpoint(rule_epoch)
            if latest is None:
                raise KeyError(f"Rule version '{rule_epoch}' is not registered")
            if latest.version_seq != expected_version_seq:
                raise OptimisticLockError(f"Optimistic lock mismatch for '{rule_epoch}': expected {expected_version_seq}, got {latest.version_seq}")
            next_version, now = latest.version_seq + 1, _utc_now()
            self._insert_checkpoint(rule_epoch, next_version, new_weights, batch_id, False, now)
            self._conn.execute(
                "INSERT INTO shard_batches (batch_id, shard_id, rule_epoch, payload_sha256, status, checkpoint_version, pre_version_seq, summary_json, created_at) VALUES (?, ?, ?, ?, 'committed', ?, ?, ?, ?)",
                (batch_id, shard_id, rule_epoch, payload_sha256, next_version, expected_version_seq, json.dumps(summary_data, ensure_ascii=False, sort_keys=True), now),
            )
            self._conn.commit()
            return BatchCommitReceipt(batch_id, shard_id, rule_epoch, payload_sha256, next_version, False, "committed", summary_data)

    def retract_hall_shard(self, shard_id: str, rule_epoch: str, reason: str = "late_hall_retraction") -> ShardRetractionReceipt:
        """Retract a committed hall shard and roll back active weights to its pre-shard snapshot."""
        with self._lock:
            rows = self._conn.execute("SELECT batch_id, pre_version_seq FROM shard_batches WHERE shard_id = ? AND rule_epoch = ? AND status = 'committed' ORDER BY checkpoint_version ASC", (shard_id, rule_epoch)).fetchall()
            if not rows:
                raise ShardNotFoundError(f"No committed batches for shard '{shard_id}' under '{rule_epoch}'")
            retracted_ids = tuple(str(r["batch_id"]) for r in rows)
            restore_ver = min(int(r["pre_version_seq"]) for r in rows)
            clean_cp, latest_cp = self.get_checkpoint_by_version(rule_epoch, restore_ver), self.get_latest_checkpoint(rule_epoch)
            if clean_cp is None or latest_cp is None:
                raise RuntimeError(f"Missing checkpoint version {restore_ver} for '{rule_epoch}'")
            new_ver, now = latest_cp.version_seq + 1, _utc_now()
            self._conn.execute("UPDATE shard_batches SET status = 'retracted' WHERE shard_id = ? AND rule_epoch = ? AND status = 'committed'", (shard_id, rule_epoch))
            self._insert_checkpoint(rule_epoch, new_ver, clean_cp.weights, f"rollback:{shard_id}", True, now)
            self._conn.execute("INSERT INTO shard_retractions (shard_id, rule_epoch, reason, restored_from_version, new_checkpoint_version, created_at) VALUES (?, ?, ?, ?, ?, ?)", (shard_id, rule_epoch, reason, restore_ver, new_ver, now))
            self._conn.commit()
            return ShardRetractionReceipt(shard_id, rule_epoch, reason, retracted_ids, restore_ver, new_ver, clean_cp.weights)

    def get_db_summary(self) -> GalleryDbSummary:
        """Return current vault counts and rule version states."""
        with self._lock:
            rule_rows = self._conn.execute("SELECT rule_epoch, description, active, created_at FROM rule_versions ORDER BY rule_epoch").fetchall()
            rules = tuple(RuleVersionRecord(str(r["rule_epoch"]), str(r["description"]), bool(r["active"]), str(r["created_at"]), (cp.version_seq if (cp := self.get_latest_checkpoint(str(r["rule_epoch"]))) else 0)) for r in rule_rows)
            cp_cnt = int(self._conn.execute("SELECT COUNT(*) FROM weight_checkpoints").fetchone()[0])
            com_cnt = int(self._conn.execute("SELECT COUNT(*) FROM shard_batches WHERE status = 'committed'").fetchone()[0])
            ret_cnt = int(self._conn.execute("SELECT COUNT(*) FROM shard_batches WHERE status = 'retracted'").fetchone()[0])
            return GalleryDbSummary(self._db_path, self._journal_mode, len(rules), cp_cnt, com_cnt, ret_cnt, rules)
