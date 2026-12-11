"""SQLite WAL repository for curation rule versions, idempotent batches, and rollback checkpoints.

Two correctness properties are enforced here and nowhere else:

* **Single-writer atomicity.**  Every state-changing operation (batch commit and shard
  retraction) runs inside one ``BEGIN IMMEDIATE`` transaction guarded by an ``RLock``.
  Weighting, leaderboard publication and the receipt therefore always describe the *same*
  checkpoint version, even when backfills and retractions race.
* **Counterfactual retraction.**  Each committed batch durably stores a replay payload.  A
  retraction removes the faulty shard's batches and then re-applies every surviving batch
  committed after the earliest removed one from the pre-shard model state.  The resulting
  weights and leaderboard are bit-for-bit what the model would hold had those batches never
  arrived, including later legitimate backfills that must stay on the books.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Iterator, Sequence

from scroll_gel_match.bead_ranker.contracts import RankerWeights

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

Leaderboard = dict[str, list[str]]

#: Rebuilds one batch's model contribution on top of a base model state.
#: Args: (replay_payload, base_weights, base_leaderboard) ->
#:       (new_weights, new_leaderboard, summary)
BatchReplayer = Callable[[dict[str, Any], RankerWeights, Leaderboard], tuple[RankerWeights, Leaderboard, dict[str, Any]]]

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS rule_versions (rule_epoch TEXT PRIMARY KEY, description TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS weight_checkpoints (checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_epoch TEXT NOT NULL, version_seq INTEGER NOT NULL, step_count INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, weights_sha256 TEXT NOT NULL, batch_id TEXT NOT NULL, is_rollback INTEGER NOT NULL DEFAULT 0, leaderboard_json TEXT NOT NULL DEFAULT '[]', pre_version_seq INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, FOREIGN KEY (rule_epoch) REFERENCES rule_versions(rule_epoch), UNIQUE(rule_epoch, version_seq));"
    "CREATE TABLE IF NOT EXISTS shard_batches (batch_id TEXT PRIMARY KEY, shard_id TEXT NOT NULL, rule_epoch TEXT NOT NULL, payload_sha256 TEXT NOT NULL, status TEXT NOT NULL, checkpoint_version INTEGER NOT NULL, pre_version_seq INTEGER NOT NULL, commit_seq INTEGER NOT NULL DEFAULT 0, summary_json TEXT NOT NULL, replay_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, FOREIGN KEY (rule_epoch) REFERENCES rule_versions(rule_epoch));"
    "CREATE TABLE IF NOT EXISTS shard_retractions (retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT NOT NULL, rule_epoch TEXT NOT NULL, reason TEXT NOT NULL, restored_from_version INTEGER NOT NULL, new_checkpoint_version INTEGER NOT NULL, created_at TEXT NOT NULL, FOREIGN KEY (rule_epoch) REFERENCES rule_versions(rule_epoch));"
    "CREATE INDEX IF NOT EXISTS idx_shard_batches_epoch_commit ON shard_batches(rule_epoch, commit_seq);"
)

# Columns added after the initial schema; applied lazily for already-created databases.
_MIGRATION_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("weight_checkpoints", "leaderboard_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("shard_batches", "replay_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("shard_batches", "commit_seq", "INTEGER NOT NULL DEFAULT 0"),
    ("weight_checkpoints", "pre_version_seq", "INTEGER NOT NULL DEFAULT 0"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _dump_board(board: Leaderboard) -> str:
    return json.dumps({str(k): list(v) for k, v in sorted(board.items())}, ensure_ascii=False, sort_keys=True)


def _load_board(raw: str | None) -> Leaderboard:
    if not raw:
        return {}
    data = json.loads(raw)
    return {str(k): [str(g) for g in v] for k, v in data.items()}


class GalleryVaultRepository:
    """Thread-safe SQLite WAL repository with idempotent commits, optimistic locking and replay-based retraction."""

    def __init__(self, db_path: str | Path = ":memory:", replayer: BatchReplayer | None = None) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._replayer = replayer
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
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
            self._apply_migrations()
            self._conn.commit()

    def _apply_migrations(self) -> None:
        for table, column, decl in _MIGRATION_COLUMNS:
            existing = {str(r["name"]) for r in self._conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """Run a unit of work under a single immediate write transaction (lock must be held)."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def set_replayer(self, replayer: BatchReplayer | None) -> None:
        """Register the deterministic model rebuild function used by retraction."""
        with self._lock:
            self._replayer = replayer

    def _row_to_checkpoint(self, row: sqlite3.Row) -> WeightCheckpointRecord:
        rw = RankerWeights(str(row["rule_epoch"]), tuple(float(v) for v in json.loads(row["weights_json"])), float(row["bias"]), int(row["step_count"]), str(row["weights_sha256"]))
        return WeightCheckpointRecord(
            int(row["checkpoint_id"]), str(row["rule_epoch"]), int(row["version_seq"]), rw,
            str(row["batch_id"]), bool(row["is_rollback"]), str(row["created_at"]),
            tuple({"vitrine_id": vid, "grade_order": list(order)} for vid, order in _load_board(row["leaderboard_json"]).items()),
        )

    def _insert_checkpoint(
        self, rule_epoch: str, version_seq: int, weights: RankerWeights, batch_id: str,
        is_rollback: bool, created_at: str, leaderboard: Leaderboard | None = None,
        pre_version_seq: int = 0,
    ) -> None:
        self._conn.execute(
            "INSERT INTO weight_checkpoints (rule_epoch, version_seq, step_count, weights_json, bias, weights_sha256, batch_id, is_rollback, leaderboard_json, created_at, pre_version_seq) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (rule_epoch, version_seq, weights.step_count, json.dumps(list(weights.weights)), weights.bias, weights.weights_sha256, batch_id, int(is_rollback), _dump_board(leaderboard or {}), created_at, pre_version_seq),
        )

    def _checkpoint_pre_version(self, rule_epoch: str, version_seq: int) -> int:
        row = self._conn.execute("SELECT pre_version_seq FROM weight_checkpoints WHERE rule_epoch = ? AND version_seq = ?", (rule_epoch, version_seq)).fetchone()
        return int(row[0]) if row is not None else 0

    def _checkpoint_state(self, rule_epoch: str, version_seq: int) -> tuple[RankerWeights, Leaderboard] | None:
        row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_epoch = ? AND version_seq = ?", (rule_epoch, version_seq)).fetchone()
        if row is None:
            return None
        return self._row_to_checkpoint(row).weights, _load_board(row["leaderboard_json"])

    def register_rule_version(self, rule_epoch: str, description: str, initial_weights: RankerWeights) -> RuleVersionRecord:
        """Create a curation rule version and seed version_seq=0 baseline checkpoint."""
        if initial_weights.rule_epoch != rule_epoch:
            raise ValueError(f"Initial weights epoch '{initial_weights.rule_epoch}' != '{rule_epoch}'")
        now = _utc_now()
        with self._lock, self._transaction():
            existing = self._conn.execute("SELECT rule_epoch, description, active, created_at FROM rule_versions WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
            if existing is None:
                self._conn.execute("INSERT INTO rule_versions (rule_epoch, description, active, created_at) VALUES (?, ?, 1, ?)", (rule_epoch, description, now))
                self._insert_checkpoint(rule_epoch, 0, initial_weights, "__seed__", False, now)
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

    def get_current_state(self, rule_epoch: str) -> WeightCheckpointRecord | None:
        """Return the latest published checkpoint (weights and leaderboard share this version)."""
        return self.get_latest_checkpoint(rule_epoch)

    def get_effective_batch_state(self, batch_id: str) -> EffectiveBatchState | None:
        """Return the *current* effective state for a batch after any later retractions/replays."""
        with self._lock:
            row = self._conn.execute("SELECT batch_id, rule_epoch, status, checkpoint_version FROM shard_batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                return None
            cp_row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_epoch = ? AND version_seq = ?", (str(row["rule_epoch"]), int(row["checkpoint_version"]))).fetchone()
            if cp_row is None:
                return None
            cp = self._row_to_checkpoint(cp_row)
            return EffectiveBatchState(str(row["batch_id"]), str(row["rule_epoch"]), cp.version_seq, cp.weights, cp.leaderboard)

    def _record_batch(
        self, batch_id: str, shard_id: str, rule_epoch: str, payload_sha256: str, status: str,
        checkpoint_version: int, pre_version_seq: int, commit_seq: int, summary: dict[str, Any],
        replay_payload: dict[str, Any] | None, created_at: str,
    ) -> None:
        self._conn.execute(
            "INSERT INTO shard_batches (batch_id, shard_id, rule_epoch, payload_sha256, status, checkpoint_version, pre_version_seq, commit_seq, summary_json, replay_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (batch_id, shard_id, rule_epoch, payload_sha256, status, checkpoint_version, pre_version_seq, commit_seq, json.dumps(summary, ensure_ascii=False, sort_keys=True), json.dumps(replay_payload or {}, ensure_ascii=False, sort_keys=True), created_at),
        )

    def _next_commit_seq(self, rule_epoch: str) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(commit_seq), 0) FROM shard_batches WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
        return int(row[0]) + 1

    def _existing_receipt(self, row: sqlite3.Row) -> BatchCommitReceipt:
        cp_row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_epoch = ? AND version_seq = ?", (str(row["rule_epoch"]), int(row["checkpoint_version"]))).fetchone()
        cp = self._row_to_checkpoint(cp_row) if cp_row is not None else None
        return BatchCommitReceipt(
            str(row["batch_id"]), str(row["shard_id"]), str(row["rule_epoch"]), str(row["payload_sha256"]),
            int(row["checkpoint_version"]), True, str(row["status"]), json.loads(row["summary_json"]),
            cp.weights if cp is not None else None, cp.leaderboard if cp is not None else (),
            int(row["pre_version_seq"]),
        )

    def commit_batch_checkpoint(
        self, batch_id: str, shard_id: str, rule_epoch: str, payload_sha256: str,
        expected_version_seq: int, new_weights: RankerWeights, summary: dict[str, Any] | None = None,
        leaderboard: Leaderboard | None = None, replay_payload: dict[str, Any] | None = None,
    ) -> BatchCommitReceipt:
        """Atomically commit precomputed ranker weights with idempotency and optimistic lock."""
        if new_weights.rule_epoch != rule_epoch:
            raise ValueError(f"Weights epoch '{new_weights.rule_epoch}' != '{rule_epoch}'")
        summary_data = dict(summary or {})
        board = dict(leaderboard or {})
        with self._lock, self._transaction():
            existing = self._conn.execute("SELECT * FROM shard_batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if existing is not None:
                if str(existing["payload_sha256"]) != payload_sha256:
                    raise BatchConflictError(f"Batch '{batch_id}' already committed with different payload digest")
                return self._existing_receipt(existing)
            latest = self.get_latest_checkpoint(rule_epoch)
            if latest is None:
                raise KeyError(f"Rule version '{rule_epoch}' is not registered")
            if latest.version_seq != expected_version_seq:
                raise OptimisticLockError(f"Optimistic lock mismatch for '{rule_epoch}': expected {expected_version_seq}, got {latest.version_seq}")
            next_version, now = latest.version_seq + 1, _utc_now()
            self._insert_checkpoint(rule_epoch, next_version, new_weights, batch_id, False, now, board, expected_version_seq)
            self._record_batch(batch_id, shard_id, rule_epoch, payload_sha256, "committed", next_version, expected_version_seq, self._next_commit_seq(rule_epoch), summary_data, replay_payload, now)
            return BatchCommitReceipt(batch_id, shard_id, rule_epoch, payload_sha256, next_version, False, "committed", summary_data, new_weights, tuple({"vitrine_id": k, "grade_order": list(v)} for k, v in sorted(board.items())), expected_version_seq)

    def apply_batch_checkpoint(
        self, batch_id: str, shard_id: str, rule_epoch: str, payload_sha256: str,
        expected_version_seq: int | None, compute: BatchReplayer | Callable[[RankerWeights, Leaderboard], tuple[RankerWeights, Leaderboard, dict[str, Any]]],
        replay_payload: dict[str, Any],
    ) -> tuple[BatchCommitReceipt, EffectiveBatchState, tuple[RankerWeights, Leaderboard, dict[str, Any]] | None]:
        """Compute and commit one batch atomically inside the write transaction.

        The model step is evaluated *while holding the write lock*, so a concurrent retraction
        cannot slip between "read latest weights" and "persist receipt".  Returns the receipt,
        the effective state it refers to, and the freshly computed step (``None`` on replay).
        """
        with self._lock, self._transaction():
            existing = self._conn.execute("SELECT * FROM shard_batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if existing is not None:
                if str(existing["payload_sha256"]) != payload_sha256:
                    raise BatchConflictError(f"Batch '{batch_id}' already committed with different payload digest")
                receipt = self._existing_receipt(existing)
                state = EffectiveBatchState(batch_id, rule_epoch, receipt.version_seq, receipt.weights or RankerWeights(rule_epoch, (), 0.0), receipt.leaderboard)
                return receipt, state, None
            latest = self.get_latest_checkpoint(rule_epoch)
            if latest is None:
                raise KeyError(f"Rule version '{rule_epoch}' is not registered")
            if expected_version_seq is not None and latest.version_seq != int(expected_version_seq):
                raise OptimisticLockError(f"Optimistic lock mismatch for '{rule_epoch}': expected {expected_version_seq}, got {latest.version_seq}")
            base_board = {str(item["vitrine_id"]): [str(g) for g in item["grade_order"]] for item in latest.leaderboard}
            new_weights, new_board, summary = compute(latest.weights, base_board)
            if new_weights.rule_epoch != rule_epoch:
                raise ValueError(f"Weights epoch '{new_weights.rule_epoch}' != '{rule_epoch}'")
            next_version, now = latest.version_seq + 1, _utc_now()
            self._insert_checkpoint(rule_epoch, next_version, new_weights, batch_id, False, now, new_board, latest.version_seq)
            self._record_batch(batch_id, shard_id, rule_epoch, payload_sha256, "committed", next_version, latest.version_seq, self._next_commit_seq(rule_epoch), summary, replay_payload, now)
            receipt = BatchCommitReceipt(batch_id, shard_id, rule_epoch, payload_sha256, next_version, False, "committed", summary, new_weights, tuple({"vitrine_id": k, "grade_order": list(v)} for k, v in sorted(new_board.items())), latest.version_seq)
            state = EffectiveBatchState(batch_id, rule_epoch, next_version, new_weights, receipt.leaderboard)
            return receipt, state, (new_weights, new_board, summary)

    # ------------------------------------------------------------------ retraction

    def _committed_shard_rows(self, shard_id: str, rule_epoch: str) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM shard_batches WHERE shard_id = ? AND rule_epoch = ? AND status = 'committed' ORDER BY commit_seq ASC",
            (shard_id, rule_epoch),
        ).fetchall()

    def _pre_state_for(self, rule_epoch: str, first_commit_seq: int) -> tuple[int, RankerWeights, Leaderboard]:
        """Model state immediately before the batch with the given commit sequence."""
        prior = self._conn.execute(
            "SELECT * FROM shard_batches WHERE rule_epoch = ? AND status = 'committed' AND commit_seq < ? ORDER BY commit_seq DESC LIMIT 1",
            (rule_epoch, first_commit_seq),
        ).fetchone()
        if prior is not None:
            state = self._checkpoint_state(rule_epoch, int(prior["checkpoint_version"]))
            if state is None:
                raise RuntimeError(f"Missing checkpoint version {int(prior['checkpoint_version'])} for '{rule_epoch}'")
            return int(prior["checkpoint_version"]), state[0], state[1]
        seed = self._checkpoint_state(rule_epoch, 0)
        if seed is None:
            raise RuntimeError(f"Missing seed checkpoint for '{rule_epoch}'")
        return 0, seed[0], seed[1]

    def plan_retraction(self, shard_id: str, rule_epoch: str) -> ShardRetractionPlan:
        """Read-only preview of the counterfactual rebuild a retraction would perform."""
        with self._lock:
            rows = self._committed_shard_rows(shard_id, rule_epoch)
            if not rows:
                raise ShardNotFoundError(f"No committed batches for shard '{shard_id}' under '{rule_epoch}'")
            first_seq = min(int(r["commit_seq"]) for r in rows)
            restore_ver, start_w, start_board = self._pre_state_for(rule_epoch, first_seq)
            survivors = self._conn.execute(
                "SELECT * FROM shard_batches WHERE rule_epoch = ? AND status = 'committed' AND commit_seq > ? ORDER BY commit_seq ASC",
                (rule_epoch, first_seq),
            ).fetchall()
            replay = tuple(
                BatchReplayRecord(str(r["batch_id"]), str(r["shard_id"]), str(r["rule_epoch"]), str(r["payload_sha256"]),
                                  int(r["checkpoint_version"]), int(r["pre_version_seq"]), json.loads(r["replay_json"]), str(r["status"]))
                for r in survivors
            )
            return ShardRetractionPlan(
                shard_id, rule_epoch,
                tuple(str(r["batch_id"]) for r in rows),
                tuple(int(r["checkpoint_version"]) for r in rows),
                restore_ver, min(int(r["checkpoint_version"]) for r in rows),
                str(survivors[0]["batch_id"]) if survivors else "",
                start_w, tuple({"vitrine_id": k, "grade_order": list(v)} for k, v in sorted(start_board.items())),
                replay,
            )

    def _prepare_retraction(self, shard_id: str, rule_epoch: str) -> dict[str, Any]:
        """Snapshot what a retraction of ``shard_id`` must remove and rebuild (lock held).

        Only batches committed *before* the snapshot are retracted.  Any batch that commits
        later — on any shard, including the same one — is a live backfill that must stay on the
        books, so it is treated as a survivor and replayed on top of the pre-retraction state.
        """
        rows = self._committed_shard_rows(shard_id, rule_epoch)
        if not rows:
            raise ShardNotFoundError(f"No committed batches for shard '{shard_id}' under '{rule_epoch}'")
        retracted_ids = tuple(str(r["batch_id"]) for r in rows)
        removed_seq = {str(r["batch_id"]): int(r["commit_seq"]) for r in rows}
        first_seq = min(removed_seq.values())
        restore_ver, base_weights, base_board = self._pre_state_for(rule_epoch, first_seq)
        latest = self.get_latest_checkpoint(rule_epoch)
        if latest is None:
            raise RuntimeError(f"No checkpoints for '{rule_epoch}'")
        survivors = self._committed_survivors(rule_epoch, first_seq, exclude_ids=retracted_ids)
        marker_row = self._conn.execute("SELECT COALESCE(MAX(retraction_id), 0) FROM shard_retractions WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
        return {
            "removed_batch_ids": retracted_ids,
            "removed_seq": removed_seq,
            "restored_from_version": restore_ver,
            "start_version": latest.version_seq,
            "start_commit_seq": first_seq,
            "retraction_marker": int(marker_row[0]),
            "base_weights": base_weights,
            "base_board": base_board,
            "replay_payloads": [(str(r["batch_id"]), json.loads(r["replay_json"] or "{}")) for r in survivors],
        }

    def _committed_survivors(self, rule_epoch: str, after_commit_seq: int, exclude_ids: Sequence[str] = ()) -> list[sqlite3.Row]:
        rows = self._conn.execute(
            "SELECT * FROM shard_batches WHERE rule_epoch = ? AND status = 'committed' AND commit_seq > ? ORDER BY commit_seq ASC",
            (rule_epoch, after_commit_seq),
        ).fetchall()
        excluded = set(exclude_ids)
        return [r for r in rows if str(r["batch_id"]) not in excluded]

    def _run_replay(self, replay_payloads: list[tuple[str, dict[str, Any]]], base_weights: RankerWeights, base_board: Leaderboard) -> list[tuple[str, RankerWeights, dict[str, Any], dict[str, list[str]]]]:
        """Replay surviving batches, returning per-step weights, summary and *leaderboard delta*.

        Only the changed leaderboard entries are retained per step, so replay memory stays
        proportional to the batches actually replayed rather than batches times board size.
        """
        if not replay_payloads:
            return []
        if self._replayer is None:
            raise RetractionReplayError("No batch replayer configured; refusing unsafe rollback without a replay function")
        weights, board = base_weights, {k: list(v) for k, v in base_board.items()}
        steps: list[tuple[str, RankerWeights, dict[str, Any], dict[str, list[str]]]] = []
        for batch_id, payload in replay_payloads:
            if not payload:
                raise RetractionReplayError(f"Batch '{batch_id}' lacks a replay payload; retraction cannot be reconstructed")
            new_weights, new_board, summary = self._replayer(payload, weights, board)
            delta = {k: list(v) for k, v in new_board.items() if board.get(k) != v}
            weights, board = new_weights, new_board
            steps.append((batch_id, weights, summary, delta))
        return steps

    def _publish_retraction(self, shard_id: str, rule_epoch: str, reason: str, prepared: dict[str, Any], steps: list[tuple[str, RankerWeights, dict[str, Any], dict[str, list[str]]]]) -> tuple[ShardRetractionReceipt, dict[str, Any]]:
        """Persist a prepared retraction atomically, re-applying batches committed meanwhile."""
        now = _utc_now()
        removed_ids = prepared["removed_batch_ids"]
        placeholders = ",".join("?" for _ in removed_ids)
        self._conn.execute(
            f"UPDATE shard_batches SET status = 'retracted' WHERE batch_id IN ({placeholders}) AND rule_epoch = ? AND status = 'committed'",
            (*removed_ids, rule_epoch),
        )
        latest = self.get_latest_checkpoint(rule_epoch)
        if latest is None:
            raise RuntimeError(f"No checkpoints for '{rule_epoch}'")
        work_version = latest.version_seq
        new_payloads = self._committed_survivors(rule_epoch, prepared["start_commit_seq"], exclude_ids=removed_ids)
        base_ids = {bid for bid, _ in prepared["replay_payloads"]}
        appended = [(str(r["batch_id"]), json.loads(r["replay_json"] or "{}")) for r in new_payloads if str(r["batch_id"]) not in base_ids]
        all_steps = steps
        if appended:
            tail_weights = steps[-1][1] if steps else prepared["base_weights"]
            tail_board = self._materialize(prepared["base_board"], steps)
            all_steps = steps + self._run_replay(appended, tail_weights, tail_board)

        board = {k: list(v) for k, v in prepared["base_board"].items()}
        for batch_id, weights, summary, delta in all_steps:
            board.update(delta)
            work_version += 1
            self._insert_checkpoint(rule_epoch, work_version, weights, batch_id, True, now, board, work_version - 1)
            self._conn.execute(
                "UPDATE shard_batches SET checkpoint_version = ?, pre_version_seq = ?, summary_json = ? WHERE batch_id = ?",
                (work_version, work_version - 1, json.dumps(summary, ensure_ascii=False, sort_keys=True), batch_id),
            )
        if not all_steps:
            work_version += 1
            self._insert_checkpoint(rule_epoch, work_version, prepared["base_weights"], f"rollback:{shard_id}", True, now, board, work_version - 1)
        self._conn.execute(
            "INSERT INTO shard_retractions (shard_id, rule_epoch, reason, restored_from_version, new_checkpoint_version, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (shard_id, rule_epoch, reason, prepared["restored_from_version"], work_version, now),
        )
        final_board = board
        final_weights = all_steps[-1][1] if all_steps else prepared["base_weights"]
        receipt = ShardRetractionReceipt(
            shard_id, rule_epoch, reason, prepared["removed_batch_ids"], prepared["restored_from_version"], work_version,
            final_weights, tuple({"vitrine_id": k, "grade_order": list(v)} for k, v in sorted(final_board.items())),
        )
        return receipt, {"start_version": prepared["start_version"], "end_version": work_version, "weights": final_weights, "board": final_board}

    @staticmethod
    def _materialize(base_board: Leaderboard, steps: Sequence[tuple[str, RankerWeights, dict[str, Any], dict[str, list[str]]]]) -> Leaderboard:
        board = {k: list(v) for k, v in base_board.items()}
        for _bid, _weights, _summary, delta in steps:
            board.update(delta)
        return board

    def retract_hall_shard(self, shard_id: str, rule_epoch: str, reason: str = "late_hall_retraction") -> ShardRetractionReceipt:
        """Remove a hall shard's batches and replay the surviving suffix to a counterfactual state.

        The expensive rebuild runs *outside* the global write lock so concurrent backfills keep
        committing promptly; publication re-checks for batches that landed during the replay and
        appends them, so the published weights and leaderboard still describe exactly one version.
        The whole publication is a single transaction: on interruption nothing changes and any
        previously confirmed retraction/backfill survives the restart untouched.
        """
        # Snapshot the work under the lock without holding it across the replay.
        with self._lock:
            prepared = self._prepare_retraction(shard_id, rule_epoch)
        steps = self._run_replay(prepared["replay_payloads"], prepared["base_weights"], prepared["base_board"])

        while True:
            retry = False
            with self._lock, self._transaction():
                marker_row = self._conn.execute("SELECT COALESCE(MAX(retraction_id), 0) FROM shard_retractions WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
                if int(marker_row[0]) != prepared["retraction_marker"]:
                    # Another retraction published while we replayed; rebuild from a new baseline
                    # outside the transaction so a potentially long replay never blocks commits.
                    retry = True
                else:
                    receipt, _info = self._publish_retraction(shard_id, rule_epoch, reason, prepared, steps)
                    return receipt
            if retry:
                with self._lock:
                    prepared = self._prepare_retraction(shard_id, rule_epoch)
                steps = self._run_replay(prepared["replay_payloads"], prepared["base_weights"], prepared["base_board"])

    def get_db_summary(self) -> GalleryDbSummary:
        """Return current vault counts and rule version states."""
        with self._lock:
            rule_rows = self._conn.execute("SELECT rule_epoch, description, active, created_at FROM rule_versions ORDER BY rule_epoch").fetchall()
            rules = tuple(RuleVersionRecord(str(r["rule_epoch"]), str(r["description"]), bool(r["active"]), str(r["created_at"]), (cp.version_seq if (cp := self.get_latest_checkpoint(str(r["rule_epoch"]))) else 0)) for r in rule_rows)
            cp_cnt = int(self._conn.execute("SELECT COUNT(*) FROM weight_checkpoints").fetchone()[0])
            com_cnt = int(self._conn.execute("SELECT COUNT(*) FROM shard_batches WHERE status = 'committed'").fetchone()[0])
            ret_cnt = int(self._conn.execute("SELECT COUNT(*) FROM shard_batches WHERE status = 'retracted'").fetchone()[0])
            return GalleryDbSummary(self._db_path, self._journal_mode, len(rules), cp_cnt, com_cnt, ret_cnt, rules)
