"""End-to-end orchestration pipeline combining catalog, scaling, reduction, guarding, ranking, and WAL DB."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from scroll_gel_match.bead_ranker.contracts import RankerWeights, VitrineRankingResult
from scroll_gel_match.bead_ranker.service import BeadRankerService, default_ranker_weights
from scroll_gel_match.case_catalog.contracts import InspectionWindow, VitrineObservation
from scroll_gel_match.case_catalog.service import CaseCatalogService
from scroll_gel_match.desiccant_sum.contracts import HallShardDigest
from scroll_gel_match.desiccant_sum.service import DesiccantSumService
from scroll_gel_match.gallery_db.contracts import (
    BatchCommitReceipt,
    GalleryDbSummary,
    RuleVersionRecord,
    ShardRetractionPlan,
    ShardRetractionReceipt,
    WeightCheckpointRecord,
)
from scroll_gel_match.gallery_db.service import GalleryVaultRepository
from scroll_gel_match.humidity_eval.contracts import FiveModeParityReport, ThroughputBenchReport
from scroll_gel_match.humidity_eval.service import HumidityEvalService, generate_synthetic_vitrines
from scroll_gel_match.mold_guard.contracts import GuardAuditReport
from scroll_gel_match.mold_guard.service import MoldGuardService
from scroll_gel_match.rh_scaler.service import RhScalerService


@dataclass(frozen=True)
class RankBatchRequest:
    """Input payload for a gallery silica-gel matching micro-batch."""

    batch_id: str
    shard_id: str
    rule_epoch: str
    observations: tuple[VitrineObservation, ...]
    expected_version_seq: int | None = None
    window: InspectionWindow | None = None
    micro_batch_size: int = 4


@dataclass(frozen=True)
class RankBatchOutcome:
    """Structured result of running one silica-gel ranking batch through the pipeline.

    ``updated_weights``, ``rankings`` and ``batch_receipt`` all describe the same checkpoint
    version, so a confirmation can never pair weights from one revision with a board from another.
    """

    batch_receipt: BatchCommitReceipt
    shard_digest: HallShardDigest
    guard_report: GuardAuditReport
    updated_weights: RankerWeights
    rankings: tuple[VitrineRankingResult, ...]
    dropped_boundary_count: int
    masked_padding_pairs: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_receipt": self.batch_receipt.to_dict(),
            "shard_digest": self.shard_digest.to_dict(),
            "guard_report": self.guard_report.to_dict(),
            "updated_weights": self.updated_weights.to_dict(),
            "leaderboard": [dict(item) for item in self.batch_receipt.leaderboard],
            "dropped_boundary_count": self.dropped_boundary_count,
            "masked_padding_pairs": self.masked_padding_pairs,
            "rankings": [r.to_dict() for r in self.rankings],
        }


@dataclass(frozen=True)
class _BatchEvaluation:
    """Deterministic model step for one batch, independent of any persisted state."""

    weights: RankerWeights
    batch_board: dict[str, list[str]]
    summary: dict[str, Any]
    shard_digest: HallShardDigest
    guard_report: GuardAuditReport
    rankings: tuple[VitrineRankingResult, ...]
    dropped_boundary_count: int
    masked_padding_pairs: int


def _observation_to_payload(obs: VitrineObservation) -> dict[str, Any]:
    return {
        "vitrine_id": obs.vitrine_id, "hall_id": obs.hall_id, "inspection_epoch_ms": obs.inspection_epoch_ms,
        "artifact_tier": obs.artifact_tier, "target_rh_pct": obs.target_rh_pct,
        "rh_band_half_width": obs.rh_band_half_width, "measured_rh_pct": obs.measured_rh_pct,
        "air_exchange_rate": obs.air_exchange_rate, "volume_to_gel_ratio": obs.volume_to_gel_ratio,
        "seasonal_temp_span_c": obs.seasonal_temp_span_c, "slot_active": obs.slot_active,
        "is_padding": obs.is_padding, "preferred_grade_code": obs.preferred_grade_code,
    }


def _request_from_replay(payload: dict[str, Any]) -> RankBatchRequest:
    window = None
    raw_window = payload.get("window")
    if isinstance(raw_window, dict):
        window = InspectionWindow(str(raw_window["window_id"]), int(raw_window["start_ms"]), int(raw_window["end_ms"]))
    return RankBatchRequest(
        batch_id=str(payload["batch_id"]), shard_id=str(payload["shard_id"]),
        rule_epoch=str(payload["rule_epoch"]),
        observations=tuple(parse_observation_dict(item) for item in payload.get("observations", [])),
        window=window, micro_batch_size=int(payload.get("micro_batch_size", 4)),
    )


def _board_from_items(items: Sequence[dict[str, Any]] | None) -> dict[str, list[str]]:
    return {str(item["vitrine_id"]): [str(g) for g in item["grade_order"]] for item in (items or ())}


def _payload_digest(request: RankBatchRequest) -> str:
    canonical_obs = sorted(
        (
            {
                "vitrine_id": o.vitrine_id, "hall_id": o.hall_id, "epoch_ms": o.inspection_epoch_ms,
                "tier": o.artifact_tier, "target_rh": o.target_rh_pct, "half_width": o.rh_band_half_width,
                "measured_rh": o.measured_rh_pct, "air_ex": o.air_exchange_rate,
                "vol_ratio": o.volume_to_gel_ratio, "temp_span": o.seasonal_temp_span_c,
                "slot_active": o.slot_active, "is_padding": o.is_padding, "preferred": o.preferred_grade_code,
            }
            for o in request.observations
        ),
        key=lambda item: (item["vitrine_id"], item["hall_id"], item["epoch_ms"]),
    )
    payload = {"batch_id": request.batch_id, "shard_id": request.shard_id, "rule_epoch": request.rule_epoch, "observations": canonical_obs}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def parse_observation_dict(raw: dict[str, Any]) -> VitrineObservation:
    """Convert an API/CLI JSON dict into a typed VitrineObservation."""
    opt_float = lambda key: None if raw.get(key) is None else float(raw[key])
    return VitrineObservation(
        vitrine_id=str(raw.get("vitrine_id", "")),
        hall_id=str(raw.get("hall_id", "HALL-DEFAULT")),
        inspection_epoch_ms=int(raw.get("inspection_epoch_ms", 1_760_000_000_000)),
        artifact_tier=str(raw.get("artifact_tier", "general_calligraphy")),
        target_rh_pct=float(raw.get("target_rh_pct", 50.0)),
        rh_band_half_width=float(raw.get("rh_band_half_width", 3.5)),
        measured_rh_pct=opt_float("measured_rh_pct"),
        air_exchange_rate=opt_float("air_exchange_rate"),
        volume_to_gel_ratio=opt_float("volume_to_gel_ratio"),
        seasonal_temp_span_c=opt_float("seasonal_temp_span_c"),
        slot_active=bool(raw.get("slot_active", True)),
        is_padding=bool(raw.get("is_padding", False)),
        preferred_grade_code=None if raw.get("preferred_grade_code") is None else str(raw["preferred_grade_code"]),
    )


class GalleryMatchPipeline:
    """Coordinates vitrine ingestion, robust scaling, shard reduction, ranking, and WAL storage."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._catalog = CaseCatalogService()
        self._scaler = RhScalerService()
        self._reducer = DesiccantSumService()
        self._guard = MoldGuardService()
        self._repo = GalleryVaultRepository(db_path=db_path)
        self._eval = HumidityEvalService(self._catalog, self._scaler, self._reducer, self._guard)
        self._repo.set_replayer(self._replay_payload)

    def close(self) -> None:
        self._repo.close()

    @property
    def repository(self) -> GalleryVaultRepository:
        return self._repo

    @property
    def evaluator(self) -> HumidityEvalService:
        return self._eval

    def register_rule(
        self,
        rule_epoch: str,
        description: str,
        weights: Sequence[float] | None = None,
        bias: float = 0.15,
    ) -> RuleVersionRecord:
        init_w = default_ranker_weights(rule_epoch=rule_epoch, weights=weights, bias=bias)
        return self._repo.register_rule_version(rule_epoch, description, init_w)

    def _evaluate_batch(
        self,
        request: RankBatchRequest,
        base_weights: RankerWeights,
        base_board: dict[str, list[str]] | None = None,
    ) -> _BatchEvaluation:
        """Deterministically derive one batch's model step from a given base model state."""
        ingest = self._catalog.ingest_observations(request.observations, request.rule_epoch, window=request.window)
        scaled = self._scaler.transform_batch(ingest.records, self._scaler.fit(ingest.records, request.rule_epoch))
        guard_report = self._guard.audit_vectors(scaled)
        weight_map = guard_report.weight_map()

        slices = self._catalog.slice_micro_batches(ingest.records, max(1, request.micro_batch_size), request.rule_epoch)
        vec_by_key = {v.canonical_key: v for v in scaled}
        shard_digests: list[HallShardDigest] = []
        ranker = BeadRankerService(request.rule_epoch, initial_weights=base_weights)
        for sl in slices:
            sub_vecs = [vec_by_key[r.canonical_key] for r in sl.records]
            shard_digests.append(self._reducer.reduce_vectors(sub_vecs, sl.shard_id, request.rule_epoch, sample_weights=weight_map))
            ranker.accumulate_micro_batch(sub_vecs, sample_weights=weight_map)

        merged_digest = (
            self._reducer.merge_digests(shard_digests, merged_shard_id=request.shard_id).merged_digest
            if shard_digests
            else self._reducer.reduce_vectors((), request.shard_id, request.rule_epoch)
        )
        updated_weights = ranker.apply_accumulated_step()
        rankings = ranker.score_and_rank(scaled, guard_report=guard_report, weights_override=updated_weights)
        batch_board = {r.vitrine_id: [c.grade_code for c in r.candidates] for r in rankings}
        return _BatchEvaluation(
            updated_weights,
            self._compose_board(base_board or {}, batch_board),
            {
                "active_pairs": ingest.active_pairs, "masked_padding_pairs": ingest.masked_padding_pairs,
                "dropped_boundary_count": ingest.dropped_boundary_count,
                "digest_sha256": merged_digest.canonical_digest_sha256,
                "top_recommendations": {r.vitrine_id: r.top_grade_code for r in rankings},
            },
            merged_digest, guard_report, rankings, ingest.dropped_boundary_count, ingest.masked_padding_pairs,
        )

    @staticmethod
    def _compose_board(base_board: dict[str, list[str]], batch_board: dict[str, list[str]]) -> dict[str, list[str]]:
        merged = {vid: list(order) for vid, order in base_board.items()}
        merged.update({vid: list(order) for vid, order in batch_board.items()})
        return merged

    def _replay_payload(self, replay_payload: dict[str, Any], base_weights: RankerWeights, base_board: dict[str, list[str]]) -> tuple[RankerWeights, dict[str, list[str]], dict[str, Any]]:
        """Rebuild one batch's leaderboard entries from replayed weights only."""
        request = _request_from_replay(replay_payload)
        if request.rule_epoch != base_weights.rule_epoch:
            raise ValueError(f"Replay epoch '{request.rule_epoch}' != base epoch '{base_weights.rule_epoch}'")
        evaluated = self._evaluate_batch(request, base_weights, base_board)
        return evaluated.weights, evaluated.batch_board, evaluated.summary

    def process_rank_batch(self, request: RankBatchRequest) -> RankBatchOutcome:
        """Run a full micro-batch matching pass and persist the versioned checkpoint."""
        if self._repo.get_latest_checkpoint(request.rule_epoch) is None:
            self.register_rule(request.rule_epoch, f"Auto-registered conservation rule {request.rule_epoch}")

        replay_payload = {
            "batch_id": request.batch_id, "shard_id": request.shard_id, "rule_epoch": request.rule_epoch,
            "micro_batch_size": max(1, request.micro_batch_size),
            "window": None if request.window is None else {
                "window_id": request.window.window_id, "start_ms": request.window.start_ms, "end_ms": request.window.end_ms,
            },
            "observations": [_observation_to_payload(o) for o in request.observations],
        }
        evaluated: _BatchEvaluation | None = None

        def compute(base_weights: RankerWeights, current_board: dict[str, list[str]]):
            nonlocal evaluated
            evaluated = self._evaluate_batch(request, base_weights, current_board)
            return evaluated.weights, evaluated.batch_board, evaluated.summary

        receipt, _state, computed = self._repo.apply_batch_checkpoint(
            request.batch_id, request.shard_id, request.rule_epoch, _payload_digest(request),
            request.expected_version_seq, compute, replay_payload,
        )
        if computed is None:
            # Idempotent replay: report the stored artifacts of the committed version, recomputing
            # display values under the committed weights so weights and rankings share one version.
            stored_summary = dict(receipt.summary)
            evaluation = self._evaluate_batch(request, receipt.weights or default_ranker_weights(request.rule_epoch))
            return RankBatchOutcome(
                receipt, evaluation.shard_digest, evaluation.guard_report, receipt.weights or evaluation.weights,
                evaluation.rankings, int(stored_summary.get("dropped_boundary_count", evaluation.dropped_boundary_count)),
                int(stored_summary.get("masked_padding_pairs", evaluation.masked_padding_pairs)),
            )
        assert evaluated is not None
        if evaluated.batch_board != _board_from_items(receipt.leaderboard):
            raise RuntimeError(f"Committed leaderboard diverged from computed step for batch '{receipt.batch_id}'")
        return RankBatchOutcome(
            receipt, evaluated.shard_digest, evaluated.guard_report, evaluated.weights,
            evaluated.rankings, evaluated.dropped_boundary_count, evaluated.masked_padding_pairs,
        )

    def retract_shard(self, shard_id: str, rule_epoch: str, reason: str = "late_hall_retraction") -> ShardRetractionReceipt:
        return self._repo.retract_hall_shard(shard_id, rule_epoch, reason=reason)

    def plan_retraction(self, shard_id: str, rule_epoch: str) -> ShardRetractionPlan:
        return self._repo.plan_retraction(shard_id, rule_epoch)

    def current_state(self, rule_epoch: str) -> WeightCheckpointRecord | None:
        return self._repo.get_current_state(rule_epoch)

    def leaderboard(self, rule_epoch: str) -> tuple[dict[str, Any], ...]:
        cp = self._repo.get_current_state(rule_epoch)
        return cp.leaderboard if cp is not None else ()

    def db_summary(self) -> GalleryDbSummary:
        return self._repo.get_db_summary()

    def run_demo_scenario(self) -> dict[str, Any]:
        """Run an end-to-end demonstration including five-mode parity verification."""
        epoch = "CURATION-2026Q1"
        self.register_rule(epoch, "宋元书画与碑帖展厅春季恒湿调湿配对规则")
        obs = generate_synthetic_vitrines(num_cases=10, seed=1423)
        outcome = self.process_rank_batch(RankBatchRequest("demo-batch-001", "hall-spring-demo", epoch, obs, micro_batch_size=4))
        parity: FiveModeParityReport = self._eval.verify_five_mode_parity(
            self._catalog.ingest_observations(obs, rule_epoch=epoch).records, rule_epoch=epoch, micro_batch_size=3
        )
        return {
            "rule_epoch": epoch, "vitrines_evaluated": len(obs),
            "version_seq": outcome.batch_receipt.version_seq,
            "digest_sha256": outcome.shard_digest.canonical_digest_sha256,
            "guard_summary": outcome.guard_report.to_dict(),
            "five_mode_parity": parity.to_dict(),
            "sample_recommendations": [r.to_dict() for r in outcome.rankings[:3]],
        }

    def run_fault_replay_scenario(self) -> dict[str, Any]:
        """Replay real-world faults: gasket leak, missing sentinels, padding slots, idempotency, rollback."""
        epoch = "CURATION-FAULT-2026Q1"
        self.register_rule(epoch, "故障回放与撤回回滚验证规则")
        window = InspectionWindow("SHIFT-AM", start_ms=1_760_000_000_000, end_ms=1_760_000_060_000)
        clean_obs = (
            VitrineObservation("VIT-SONG-01", "HALL-SONG", 1_760_000_000_000, "song_yuan_silk", 50.0, 2.0, 50.4, 0.14, 24.0, 1.8),
            VitrineObservation("VIT-MING-02", "HALL-MING", 1_760_000_015_000, "ming_qing_paper", 54.0, 3.5, 53.6, 0.35, 110.0, 3.2),
            VitrineObservation("PAD_SLOT_99", "HALL-MING", 1_760_000_020_000, "general_calligraphy", 55.0, 4.0, -999.0, -999.0, -999.0, -999.0, slot_active=False, is_padding=True),
            VitrineObservation("VIT-BOUNDARY-EX", "HALL-MING", 1_760_000_060_000, "general_calligraphy", 55.0, 4.0, 55.0, 0.4, 120.0, 3.0),
        )
        first = self.process_rank_batch(RankBatchRequest("fault-b1", "shard-clean", epoch, clean_obs, window=window))
        replay = self.process_rank_batch(RankBatchRequest("fault-b1", "shard-clean", epoch, clean_obs, window=window))
        faulty_obs = (
            VitrineObservation("VIT-LEAK-03", "HALL-WEST", 1_760_000_030_000, "general_calligraphy", 55.0, 4.0, 81.5, 6.8, 180.0, 5.5),
            VitrineObservation("VIT-PROBE-04", "HALL-WEST", 1_760_000_035_000, "ming_qing_paper", 54.0, 3.5, -999.0, 0.42, 125.0, 3.1),
        )
        second = self.process_rank_batch(RankBatchRequest("fault-b2", "shard-west-fault", epoch, faulty_obs, window=window))
        retraction = self.retract_shard("shard-west-fault", epoch, reason="gasket_probe_fault_detected")
        restored = self.current_state(epoch)
        # A legitimate backfill for a healthy hall arrives after recovery and must land on the books.
        backfill_obs = (
            VitrineObservation("VIT-SILK-REM-01", "HALL-SONG", 1_760_000_045_000, "rare_rubbing", 48.0, 2.2, 48.3, 0.22, 32.0, 2.4),
        )
        backfill = self.process_rank_batch(RankBatchRequest("fault-b3-backfill", "shard-clean", epoch, backfill_obs, window=window))
        effective_backfill = self._repo.get_effective_batch_state(backfill.batch_receipt.batch_id)
        latest = self.current_state(epoch)
        offset_moments = self._reducer.reduce_scalar_series([1e9 + 1e-4, 1e9 + 2e-4, 1e9 + 3e-4])
        return {
            "rule_epoch": epoch, "first_commit_version": first.batch_receipt.version_seq,
            "idempotent_replay_detected": replay.batch_receipt.idempotent_replay,
            "dropped_boundary_count": first.dropped_boundary_count,
            "masked_padding_pairs": first.masked_padding_pairs,
            "rare_song_silk_protected": first.guard_report.protected_rare_count > 0,
            "fault_damped_or_quarantined": second.guard_report.damped_outlier_count + second.guard_report.quarantined_count,
            "retracted_restored_version": retraction.restored_from_version,
            "rollback_checkpoint_version": retraction.new_checkpoint_version,
            "weights_restored_exactly": retraction.restored_weights.weights_sha256 == restored.weights.weights_sha256
            and retraction.restored_weights.weights_sha256 == first.updated_weights.weights_sha256,
            "backfill_survived_retraction": effective_backfill is not None
            and effective_backfill.weights.weights_sha256 == latest.weights.weights_sha256
            and latest.version_seq == backfill.batch_receipt.version_seq,
            "receipt_matches_live_version": backfill.batch_receipt.weights.weights_sha256 == latest.weights.weights_sha256
            and backfill.batch_receipt.leaderboard == latest.leaderboard,
            "large_offset_variance": offset_moments.variance,
        }

    def run_benchmark(self, num_cases: int = 300, batch_size: int = 16) -> ThroughputBenchReport:
        return self._eval.run_throughput_benchmark(num_cases=num_cases, batch_size=batch_size)
