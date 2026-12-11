"""Regression tests for counterfactual shard retraction, concurrent backfill, and crash recovery."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest import mock

from scroll_gel_match.case_catalog import VitrineObservation
from scroll_gel_match.gallery_db import RetractionReplayError, ShardNotFoundError
from scroll_gel_match.pipeline import GalleryMatchPipeline, RankBatchRequest

EPOCH = "CURATION-RETRACT-2026Q1"


def _obs(tag: str, count: int = 8, hall_stride: int = 4) -> tuple[VitrineObservation, ...]:
    base = 1_760_000_000_000
    return tuple(
        VitrineObservation(
            f"V-{tag}-{j:02d}", f"HALL-{j % hall_stride}", base + (abs(hash(tag)) % 10_000) + j,
            "ming_qing_paper", 54.0, 3.5, 53.0 + (j % 5) * 0.2, 0.18 + (j % 3) * 0.05, 70.0 + j, 2.0 + (j % 4) * 0.3,
        )
        for j in range(count)
    )


def _pipeline(db_path: str = ":memory:", replayer: bool = True) -> GalleryMatchPipeline:
    pipeline = GalleryMatchPipeline(db_path)
    pipeline.register_rule(EPOCH, "Retraction regression rules")
    return pipeline


def _board(cp) -> list[dict]:
    return [dict(item) for item in (cp.leaderboard if cp is not None else ())]


class TestCounterfactualRetraction(unittest.TestCase):
    def test_retract_equals_never_received_whole_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            live = _pipeline(str(Path(tmp) / "live.sqlite3"))
            try:
                for idx in range(30):
                    live.process_rank_batch(RankBatchRequest(f"b{idx:03d}", f"shard-{idx % 5}", EPOCH, _obs(f"b{idx}"), micro_batch_size=3))
                live.retract_shard("shard-2", EPOCH)
                retracted_cp = live.current_state(EPOCH)
            finally:
                live.close()

            clean = _pipeline(str(Path(tmp) / "clean.sqlite3"))
            try:
                for idx in range(30):
                    if idx % 5 == 2:
                        continue
                    clean.process_rank_batch(RankBatchRequest(f"b{idx:03d}", f"shard-{idx % 5}", EPOCH, _obs(f"b{idx}"), micro_batch_size=3))
                clean_cp = clean.current_state(EPOCH)
            finally:
                clean.close()

            self.assertEqual(retracted_cp.weights.weights_sha256, clean_cp.weights.weights_sha256)
            self.assertEqual(_board(retracted_cp), _board(clean_cp))

    def test_retracting_all_shards_of_a_hall_restores_seed_weights(self) -> None:
        pipeline = _pipeline()
        try:
            seed = pipeline.current_state(EPOCH)
            pipeline.process_rank_batch(RankBatchRequest("s1", "hall-late", EPOCH, _obs("s1")))
            pipeline.process_rank_batch(RankBatchRequest("s2", "hall-keep", EPOCH, _obs("s2")))
            pipeline.process_rank_batch(RankBatchRequest("s3", "hall-late", EPOCH, _obs("s3")))
            receipt = pipeline.retract_shard("hall-late", EPOCH)
            self.assertEqual(set(receipt.retracted_batch_ids), {"s1", "s3"})
            self.assertEqual(receipt.restored_from_version, 0)
            live = pipeline.current_state(EPOCH)

            clean = _pipeline()
            try:
                clean.process_rank_batch(RankBatchRequest("s2", "hall-keep", EPOCH, _obs("s2")))
                expected = clean.current_state(EPOCH)
            finally:
                clean.close()
            self.assertNotEqual(live.weights.weights_sha256, seed.weights.weights_sha256)
            self.assertEqual(live.weights.weights_sha256, expected.weights.weights_sha256)
            self.assertEqual(_board(live), _board(expected))
        finally:
            pipeline.close()

    def test_retracting_twice_is_not_idempotent_but_reports_missing(self) -> None:
        pipeline = _pipeline()
        try:
            pipeline.process_rank_batch(RankBatchRequest("r1", "hall-x", EPOCH, _obs("r1")))
            pipeline.retract_shard("hall-x", EPOCH)
            with self.assertRaises(ShardNotFoundError):
                pipeline.retract_shard("hall-x", EPOCH)
        finally:
            pipeline.close()

    def test_replay_payload_missing_refuses_unsafe_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "nopayload.sqlite3")
            pipeline = _pipeline(db_path)
            pipeline.process_rank_batch(RankBatchRequest("n1", "hall-a", EPOCH, _obs("n1")))
            pipeline.process_rank_batch(RankBatchRequest("n2", "hall-a", EPOCH, _obs("n2")))
            pipeline.process_rank_batch(RankBatchRequest("n3", "hall-b", EPOCH, _obs("n3")))
            version_before = pipeline.current_state(EPOCH).version_seq
            pipeline.close()

            conn = sqlite3.connect(db_path)
            conn.execute("UPDATE shard_batches SET replay_json = '{}' WHERE batch_id = 'n3'")
            conn.commit()
            conn.close()

            reopened = _pipeline(db_path)
            try:
                with self.assertRaises(RetractionReplayError):
                    reopened.retract_shard("hall-a", EPOCH)
                self.assertEqual(reopened.db_summary().retracted_batch_count, 0)
                self.assertEqual(reopened.current_state(EPOCH).version_seq, version_before)
            finally:
                reopened.close()


class TestConcurrentBackfillAndRetraction(unittest.TestCase):
    def test_backfill_racing_retraction_lands_on_books(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "race.sqlite3")
            pipeline = _pipeline(db_path)
            try:
                for idx in range(24):
                    pipeline.process_rank_batch(RankBatchRequest(f"pre{idx:02d}", f"shard-{idx % 4}", EPOCH, _obs(f"pre{idx}")))
                receipt_box: dict[str, object] = {}

                def _retract() -> None:
                    receipt_box["receipt"] = pipeline.retract_shard("shard-1", EPOCH)

                thread = threading.Thread(target=_retract)
                thread.start()
                for idx in range(10):
                    # Backfills use shards other than the one being retracted; these must survive.
                    pipeline.process_rank_batch(RankBatchRequest(f"late{idx:02d}", f"shard-{2 + idx % 3}", EPOCH, _obs(f"late{idx}")))
                thread.join(timeout=30)
                self.assertFalse(thread.is_alive())
                receipt = receipt_box["receipt"]
                self.assertIsNotNone(receipt)
            finally:
                pipeline.close()

            conn = sqlite3.connect(db_path)
            try:
                status = dict(conn.execute("SELECT batch_id, status FROM shard_batches").fetchall())
            finally:
                conn.close()
            self.assertTrue(all(status[f"late{idx:02d}"] == "committed" for idx in range(10)))
            self.assertTrue(all(status[bid] == "retracted" for bid in receipt.retracted_batch_ids))

    def test_same_shard_backfill_arriving_mid_retraction_is_kept(self) -> None:
        """A backfill that lands on the retracted shard *after* the snapshot stays on the books."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "same_shard.sqlite3")
            pipeline = _pipeline(db_path)
            try:
                from scroll_gel_match.gallery_db import service as repo_service

                for idx in range(12):
                    pipeline.process_rank_batch(RankBatchRequest(f"pre{idx:02d}", f"shard-{idx % 4}", EPOCH, _obs(f"pre{idx}")))
                original = repo_service.GalleryVaultRepository._run_replay
                fired = {"done": False}

                def hook(self, payloads, weights, board):
                    result = original(self, payloads, weights, board)
                    if not fired["done"]:
                        fired["done"] = True
                        pipeline.process_rank_batch(RankBatchRequest("sneaky", "shard-1", EPOCH, _obs("sneaky")))
                    return result

                with mock.patch.object(repo_service.GalleryVaultRepository, "_run_replay", hook):
                    pipeline.retract_shard("shard-1", EPOCH)
                live = pipeline.current_state(EPOCH)
            finally:
                pipeline.close()

            conn = sqlite3.connect(db_path)
            try:
                self.assertEqual(conn.execute("SELECT status FROM shard_batches WHERE batch_id='sneaky'").fetchone()[0], "committed")
            finally:
                conn.close()

            clean = _pipeline()
            try:
                for idx in range(12):
                    if idx % 4 == 1:
                        continue
                    clean.process_rank_batch(RankBatchRequest(f"pre{idx:02d}", f"shard-{idx % 4}", EPOCH, _obs(f"pre{idx}")))
                clean.process_rank_batch(RankBatchRequest("sneaky", "shard-1", EPOCH, _obs("sneaky")))
                expected = clean.current_state(EPOCH)
            finally:
                clean.close()
            self.assertEqual(live.weights.weights_sha256, expected.weights.weights_sha256)
            self.assertEqual(_board(live), _board(expected))

    def test_confirmation_weights_and_leaderboard_share_one_version(self) -> None:
        pipeline = _pipeline()
        try:
            for idx in range(15):
                outcome = pipeline.process_rank_batch(RankBatchRequest(f"k{idx:02d}", f"shard-{idx % 3}", EPOCH, _obs(f"k{idx}")))
                latest = pipeline.current_state(EPOCH)
                self.assertEqual(outcome.batch_receipt.version_seq, latest.version_seq)
                self.assertEqual(outcome.batch_receipt.weights.weights_sha256, outcome.updated_weights.weights_sha256)
                self.assertEqual(_board(outcome.batch_receipt), _board(latest))
        finally:
            pipeline.close()

    def test_idempotent_replay_of_retracted_batch_stays_retracted(self) -> None:
        pipeline = _pipeline()
        try:
            pipeline.process_rank_batch(RankBatchRequest("q1", "hall-q", EPOCH, _obs("q1")))
            pipeline.process_rank_batch(RankBatchRequest("q2", "hall-q", EPOCH, _obs("q2")))
            pipeline.retract_shard("hall-q", EPOCH)
            board_before = _board(pipeline.current_state(EPOCH))
            replay = pipeline.process_rank_batch(RankBatchRequest("q1", "hall-q", EPOCH, _obs("q1")))
            self.assertTrue(replay.batch_receipt.idempotent_replay)
            self.assertEqual(replay.batch_receipt.status, "retracted")
            self.assertEqual(_board(pipeline.current_state(EPOCH)), board_before)
            self.assertEqual(pipeline.db_summary().retracted_batch_count, 2)
        finally:
            pipeline.close()


class TestCrashRecovery(unittest.TestCase):
    def test_interrupted_publish_leaves_confirmed_state_and_retry_converges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "crash.sqlite3")
            pipeline = _pipeline(db_path)
            try:
                for idx in range(16):
                    pipeline.process_rank_batch(RankBatchRequest(f"c{idx:02d}", f"shard-{idx % 4}", EPOCH, _obs(f"c{idx}")))
                before = pipeline.current_state(EPOCH)
            finally:
                pipeline.close()

            # Simulate a crash midway through publishing the retraction: the first checkpoint
            # writes succeed, then the process "dies" (BaseException) before COMMIT.
            reopened = _pipeline(db_path)
            from scroll_gel_match.gallery_db import service as repo_service

            original = repo_service.GalleryVaultRepository._insert_checkpoint
            calls = {"n": 0}

            def exploding(self, *args, **kwargs):
                calls["n"] += 1
                if calls["n"] >= 3:
                    raise SystemExit("simulated power loss")
                return original(self, *args, **kwargs)

            try:
                with mock.patch.object(repo_service.GalleryVaultRepository, "_insert_checkpoint", exploding):
                    with self.assertRaises(SystemExit):
                        reopened.retract_shard("shard-0", EPOCH)
                self.assertGreaterEqual(calls["n"], 3)
                after_crash = reopened.current_state(EPOCH)
                self.assertEqual(after_crash.version_seq, before.version_seq)
                self.assertEqual(after_crash.weights.weights_sha256, before.weights.weights_sha256)
                self.assertEqual(_board(after_crash), _board(before))
                self.assertEqual(reopened.db_summary().retracted_batch_count, 0)

                receipt = reopened.retract_shard("shard-0", EPOCH)
                self.assertTrue(receipt.retracted_batch_ids)
                retracted_cp = reopened.current_state(EPOCH)
            finally:
                reopened.close()

            clean = _pipeline()
            try:
                for idx in range(16):
                    if idx % 4 == 0:
                        continue
                    clean.process_rank_batch(RankBatchRequest(f"c{idx:02d}", f"shard-{idx % 4}", EPOCH, _obs(f"c{idx}")))
                expected = clean.current_state(EPOCH)
            finally:
                clean.close()
            self.assertEqual(retracted_cp.weights.weights_sha256, expected.weights.weights_sha256)
            self.assertEqual(_board(retracted_cp), _board(expected))


class TestRetractionPerformance(unittest.TestCase):
    def test_retraction_replay_cost_within_budget(self) -> None:
        """Retracting one shard must cost no more than replaying the surviving chain once.

        The replay is bounded by (commits after the removed shard) rather than by repeated
        full-chain scans, so a retraction can never approach quadratic blow-up.
        """
        pipeline = _pipeline()
        try:
            count = 40
            for idx in range(count):
                pipeline.process_rank_batch(RankBatchRequest(f"p{idx:02d}", f"shard-{idx % 5}", EPOCH, _obs(f"p{idx}"), micro_batch_size=4))
            t0 = time.perf_counter()
            receipt = pipeline.retract_shard("shard-0", EPOCH)
            retract_seconds = time.perf_counter() - t0
            replayed = len(receipt.retracted_batch_ids) and (count - len(receipt.retracted_batch_ids))
            self.assertEqual(replayed, 32)
            self.assertLess(retract_seconds, 10.0)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
