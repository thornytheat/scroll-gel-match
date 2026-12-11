"""Integration tests for CLI commands and stdlib ThreadingHTTPServer API endpoints."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scroll_gel_match.cli import main as cli_main
from scroll_gel_match.http_api import create_server


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = str(Path(self._tmpdir.name) / "api_test.sqlite3")
        self.server = create_server(host="127.0.0.1", port=0, db_path=self._db_path)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self._thread.join(timeout=2.0)
        self._tmpdir.cleanup()

    def _request_json(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_endpoints(self) -> None:
        code, health = self._request_json("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["journal_mode"], "wal")

        code_r, routes = self._request_json("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/gallery/silica/rank", paths)
        self.assertIn("/gallery/shards/retract", paths)

    def test_register_rule_rank_batch_idempotency_and_conflict(self) -> None:
        code, rule = self._request_json(
            "POST",
            "/gallery/rules",
            {"rule_epoch": "API-2026Q1", "description": "API conservation rules"},
        )
        self.assertEqual(code, 201)
        self.assertEqual(rule["rule_epoch"], "API-2026Q1")

        rank_payload = {
            "batch_id": "api-batch-001",
            "shard_id": "hall-song-01",
            "rule_epoch": "API-2026Q1",
            "expected_version_seq": 0,
            "observations": [
                {
                    "vitrine_id": "VIT-101",
                    "hall_id": "HALL-SONG",
                    "inspection_epoch_ms": 1760000001000,
                    "artifact_tier": "song_yuan_silk",
                    "target_rh_pct": 50.0,
                    "rh_band_half_width": 2.0,
                    "measured_rh_pct": 50.3,
                    "air_exchange_rate": 0.12,
                    "volume_to_gel_ratio": 25.0,
                    "seasonal_temp_span_c": 1.9,
                },
                {
                    "vitrine_id": "VIT-102",
                    "hall_id": "HALL-MING",
                    "inspection_epoch_ms": 1760000002000,
                    "artifact_tier": "ming_qing_paper",
                    "target_rh_pct": 54.0,
                    "rh_band_half_width": 3.5,
                    "measured_rh_pct": 53.7,
                    "air_exchange_rate": 0.35,
                    "volume_to_gel_ratio": 115.0,
                    "seasonal_temp_span_c": 3.1,
                },
            ],
        }
        code1, out1 = self._request_json("POST", "/gallery/silica/rank", rank_payload)
        self.assertEqual(code1, 200)
        self.assertFalse(out1["batch_receipt"]["idempotent_replay"])
        self.assertEqual(out1["batch_receipt"]["version_seq"], 1)

        code2, out2 = self._request_json("POST", "/gallery/silica/rank", rank_payload)
        self.assertEqual(code2, 200)
        self.assertTrue(out2["batch_receipt"]["idempotent_replay"])

        conflict_payload = dict(rank_payload)
        conflict_payload["shard_id"] = "hall-different"
        code3, _ = self._request_json("POST", "/gallery/silica/rank", conflict_payload)
        self.assertEqual(code3, 409)

    def test_retract_shard_and_db_summary_endpoint(self) -> None:
        self._request_json("POST", "/gallery/rules", {"rule_epoch": "API-RET-1"})
        self._request_json(
            "POST",
            "/gallery/silica/rank",
            {
                "batch_id": "b-ret-1",
                "shard_id": "shard-late-west",
                "rule_epoch": "API-RET-1",
                "observations": [
                    {
                        "vitrine_id": "VIT-201",
                        "hall_id": "HALL-WEST",
                        "inspection_epoch_ms": 1760000005000,
                        "artifact_tier": "general_calligraphy",
                        "target_rh_pct": 55.0,
                        "rh_band_half_width": 4.0,
                        "measured_rh_pct": 55.5,
                        "air_exchange_rate": 0.4,
                        "volume_to_gel_ratio": 120.0,
                        "seasonal_temp_span_c": 3.5,
                    }
                ],
            },
        )
        code, ret = self._request_json(
            "POST",
            "/gallery/shards/retract",
            {"shard_id": "shard-late-west", "rule_epoch": "API-RET-1", "reason": "probe_drift"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(ret["restored_from_version"], 0)
        self.assertEqual(ret["new_checkpoint_version"], 2)

        code_db, db_info = self._request_json("GET", "/gallery/db")
        self.assertEqual(code_db, 200)
        self.assertEqual(db_info["retracted_batch_count"], 1)

    def test_cli_demo_command_succeeds_with_five_mode_parity(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["five_mode_parity"]["all_passed"])

    def test_cli_bench_command_outputs_json_metrics(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--cases", "30", "--batch-size", "10"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["num_cases"], 30)
        self.assertTrue(data["parity_verified"])
        self.assertIn("p95_ms", data)
        self.assertIn("peak_kb", data)

    def test_cli_fault_replay_command_verifies_protection_and_rollback(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["idempotent_replay_detected"])
        self.assertTrue(data["weights_restored_exactly"])
        self.assertTrue(data["rare_song_silk_protected"])


if __name__ == "__main__":
    unittest.main()
