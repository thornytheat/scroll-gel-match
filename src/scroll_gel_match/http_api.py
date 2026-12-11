"""Stdlib ThreadingHTTPServer API for vitrine silica-gel grade ranking and vault management."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from scroll_gel_match.bead_ranker.contracts import RankerEpochMismatchError
from scroll_gel_match.case_catalog.contracts import InspectionWindow
from scroll_gel_match.desiccant_sum.contracts import ShardEpochConflictError
from scroll_gel_match.gallery_db.contracts import (
    BatchConflictError,
    OptimisticLockError,
    RetractionReplayError,
    ShardNotFoundError,
)
from scroll_gel_match.rh_scaler.contracts import ScalerEpochMismatchError

from .pipeline import GalleryMatchPipeline, RankBatchRequest, parse_observation_dict

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API endpoints"},
    {"method": "GET", "path": "/gallery/db", "summary": "Inspect conservation rule versions and checkpoint counts"},
    {"method": "POST", "path": "/gallery/rules", "summary": "Register a new curation rule epoch and baseline weights"},
    {"method": "POST", "path": "/gallery/silica/rank", "summary": "Ingest vitrine batch, rank silica grades, and commit checkpoint"},
    {"method": "POST", "path": "/gallery/shards/retract", "summary": "Retract a late/faulty hall shard and roll back weights"},
)


class GalleryHttpServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared GalleryMatchPipeline instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: GalleryMatchPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, GalleryApiHandler)


class GalleryApiHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler for scroll_gel_match endpoints."""

    server: GalleryHttpServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length", "0")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object")
        return data

    def do_GET(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path == "/healthz":
            summary = self.server.pipeline.db_summary()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "scroll_gel_match",
                    "journal_mode": summary.journal_mode,
                    "rule_count": summary.rule_count,
                },
            )
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)})
            return
        if path == "/gallery/db":
            summary = self.server.pipeline.db_summary()
            self._send_json(HTTPStatus.OK, summary.to_dict())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            payload = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        try:
            if path == "/gallery/rules":
                self._handle_register_rule(payload)
                return
            if path == "/gallery/silica/rank":
                self._handle_rank_batch(payload)
                return
            if path == "/gallery/shards/retract":
                self._handle_retract_shard(payload)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except (OptimisticLockError, BatchConflictError) as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except ShardNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except (
            ValueError,
            KeyError,
            RetractionReplayError,
            ScalerEpochMismatchError,
            ShardEpochConflictError,
            RankerEpochMismatchError,
        ) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def _handle_register_rule(self, payload: dict[str, Any]) -> None:
        rule_epoch = str(payload.get("rule_epoch", "")).strip()
        if not rule_epoch:
            raise ValueError("rule_epoch is required")
        description = str(payload.get("description", "Conservation rule epoch")).strip()
        weights = payload.get("weights")
        bias = float(payload.get("bias", 0.15))
        record = self.server.pipeline.register_rule(
            rule_epoch=rule_epoch,
            description=description,
            weights=weights,
            bias=bias,
        )
        self._send_json(HTTPStatus.CREATED, record.to_dict())

    def _handle_rank_batch(self, payload: dict[str, Any]) -> None:
        batch_id = str(payload.get("batch_id", "")).strip()
        shard_id = str(payload.get("shard_id", "hall-shard-default")).strip()
        rule_epoch = str(payload.get("rule_epoch", "")).strip()
        raw_obs = payload.get("observations")
        if not batch_id or not rule_epoch or not isinstance(raw_obs, list) or not raw_obs:
            raise ValueError("batch_id, rule_epoch, and non-empty observations list are required")

        window = None
        if isinstance(payload.get("window"), dict):
            w = payload["window"]
            window = InspectionWindow(
                window_id=str(w.get("window_id", "API-WINDOW")),
                start_ms=int(w["start_ms"]),
                end_ms=int(w["end_ms"]),
            )
        observations = tuple(parse_observation_dict(item) for item in raw_obs)
        expected_ver = payload.get("expected_version_seq")
        req = RankBatchRequest(
            batch_id=batch_id,
            shard_id=shard_id,
            rule_epoch=rule_epoch,
            observations=observations,
            expected_version_seq=None if expected_ver is None else int(expected_ver),
            window=window,
            micro_batch_size=int(payload.get("micro_batch_size", 4)),
        )
        outcome = self.server.pipeline.process_rank_batch(req)
        self._send_json(HTTPStatus.OK, outcome.to_dict())

    def _handle_retract_shard(self, payload: dict[str, Any]) -> None:
        shard_id = str(payload.get("shard_id", "")).strip()
        rule_epoch = str(payload.get("rule_epoch", "")).strip()
        reason = str(payload.get("reason", "late_hall_retraction")).strip()
        if not shard_id or not rule_epoch:
            raise ValueError("shard_id and rule_epoch are required")
        if bool(payload.get("dry_run", False)):
            plan = self.server.pipeline.plan_retraction(shard_id, rule_epoch)
            self._send_json(HTTPStatus.OK, {"dry_run": True, "plan": plan.to_dict()})
            return
        receipt = self.server.pipeline.retract_shard(
            shard_id=shard_id,
            rule_epoch=rule_epoch,
            reason=reason,
        )
        self._send_json(HTTPStatus.OK, receipt.to_dict())


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str = ":memory:",
) -> GalleryHttpServer:
    """Create a configured GalleryHttpServer backed by GalleryMatchPipeline."""
    pipeline = GalleryMatchPipeline(db_path=db_path)
    return GalleryHttpServer((host, port), pipeline)
