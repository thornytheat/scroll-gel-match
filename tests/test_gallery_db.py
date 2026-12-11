"""Unit tests for gallery_db SQLite WAL persistence, idempotency, optimistic locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from scroll_gel_match.bead_ranker import default_ranker_weights
from scroll_gel_match.gallery_db import (
    BatchConflictError,
    GalleryVaultRepository,
    OptimisticLockError,
    ShardNotFoundError,
)


class TestGalleryDb(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "gallery.sqlite3"
            repo = GalleryVaultRepository(db_path=db_path)
            try:
                self.assertEqual(repo.journal_mode, "wal")
                summary = repo.get_db_summary()
                self.assertEqual(summary.journal_mode, "wal")
            finally:
                repo.close()

    def test_register_rule_seeds_version_zero_checkpoint_idempotently(self) -> None:
        repo = GalleryVaultRepository(":memory:")
        try:
            w0 = default_ranker_weights("CURATION-2026Q1")
            r1 = repo.register_rule_version("CURATION-2026Q1", "Spring scroll rules", w0)
            r2 = repo.register_rule_version("CURATION-2026Q1", "Spring scroll rules", w0)
            self.assertEqual(r1.latest_version_seq, 0)
            self.assertEqual(r2.latest_version_seq, 0)
            cp = repo.get_latest_checkpoint("CURATION-2026Q1")
            self.assertIsNotNone(cp)
            assert cp is not None
            self.assertEqual(cp.weights.weights_sha256, w0.weights_sha256)
        finally:
            repo.close()

    def test_idempotent_batch_replay_returns_stored_receipt_without_advancing_version(self) -> None:
        repo = GalleryVaultRepository(":memory:")
        try:
            epoch = "CURATION-2026Q1"
            repo.register_rule_version(epoch, "Rule", default_ranker_weights(epoch))
            w1 = default_ranker_weights(epoch, weights=(-0.3, -0.5, -0.2, -0.1, 0.7), step_count=1)
            rec1 = repo.commit_batch_checkpoint("b-01", "shard-A", epoch, "sha-aaa", 0, w1, {"k": 1})
            rec2 = repo.commit_batch_checkpoint("b-01", "shard-A", epoch, "sha-aaa", 0, w1, {"k": 1})
            self.assertFalse(rec1.idempotent_replay)
            self.assertTrue(rec2.idempotent_replay)
            self.assertEqual(rec1.version_seq, 1)
            self.assertEqual(rec2.version_seq, 1)
            self.assertEqual(repo.get_latest_checkpoint(epoch).version_seq, 1)
        finally:
            repo.close()

    def test_conflicting_payload_same_batch_id_raises_conflict_error(self) -> None:
        repo = GalleryVaultRepository(":memory:")
        try:
            epoch = "CURATION-2026Q1"
            repo.register_rule_version(epoch, "Rule", default_ranker_weights(epoch))
            w1 = default_ranker_weights(epoch, step_count=1)
            repo.commit_batch_checkpoint("b-01", "shard-A", epoch, "sha-aaa", 0, w1)
            with self.assertRaises(BatchConflictError):
                repo.commit_batch_checkpoint("b-01", "shard-A", epoch, "sha-different", 1, w1)
        finally:
            repo.close()

    def test_optimistic_lock_rejects_stale_expected_version_seq(self) -> None:
        repo = GalleryVaultRepository(":memory:")
        try:
            epoch = "CURATION-2026Q1"
            repo.register_rule_version(epoch, "Rule", default_ranker_weights(epoch))
            w1 = default_ranker_weights(epoch, step_count=1)
            w2 = default_ranker_weights(epoch, step_count=2)
            repo.commit_batch_checkpoint("b-01", "shard-A", epoch, "sha-1", 0, w1)
            with self.assertRaises(OptimisticLockError):
                repo.commit_batch_checkpoint("b-02", "shard-B", epoch, "sha-2", 0, w2)
        finally:
            repo.close()

    def test_retract_hall_shard_rolls_back_weights_to_pre_shard_checkpoint(self) -> None:
        repo = GalleryVaultRepository(":memory:")
        try:
            epoch = "CURATION-2026Q1"
            w0 = default_ranker_weights(epoch)
            w1 = default_ranker_weights(epoch, weights=(-0.31, -0.52, -0.21, -0.17, 0.68), bias=0.16, step_count=1)
            w2 = default_ranker_weights(epoch, weights=(-0.99, -0.99, -0.99, -0.99, 0.99), bias=0.88, step_count=2)
            repo.register_rule_version(epoch, "Rule", w0)
            repo.commit_batch_checkpoint("b-clean", "shard-north", epoch, "sha-n", 0, w1)
            repo.commit_batch_checkpoint("b-bad", "shard-west-late", epoch, "sha-w", 1, w2)

            receipt = repo.retract_hall_shard("shard-west-late", epoch, reason="sensor_drift")
            self.assertEqual(receipt.restored_from_version, 1)
            self.assertEqual(receipt.new_checkpoint_version, 3)
            self.assertEqual(receipt.restored_weights.weights_sha256, w1.weights_sha256)

            latest = repo.get_latest_checkpoint(epoch)
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertTrue(latest.is_rollback)
            self.assertEqual(latest.weights.weights_sha256, w1.weights_sha256)

            with self.assertRaises(ShardNotFoundError):
                repo.retract_hall_shard("shard-west-late", epoch)
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main()
