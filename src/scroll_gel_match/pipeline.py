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
    ShardRetractionReceipt,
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
    """Structured result of running one silica-gel ranking batch through the pipeline."""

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
            "dropped_boundary_count": self.dropped_boundary_count,
            "masked_padding_pairs": self.masked_padding_pairs,
            "rankings": [r.to_dict() for r in self.rankings],
        }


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

    def process_rank_batch(self, request: RankBatchRequest) -> RankBatchOutcome:
        """Run a full micro-batch matching pass and persist the versioned checkpoint."""
        latest_cp = self._repo.get_latest_checkpoint(request.rule_epoch)
        if latest_cp is None:
            self.register_rule(request.rule_epoch, f"Auto-registered conservation rule {request.rule_epoch}")
            latest_cp = self._repo.get_latest_checkpoint(request.rule_epoch)
        assert latest_cp is not None

        expected_ver = latest_cp.version_seq if request.expected_version_seq is None else int(request.expected_version_seq)
        ingest = self._catalog.ingest_observations(request.observations, request.rule_epoch, window=request.window)
        scaled = self._scaler.transform_batch(ingest.records, self._scaler.fit(ingest.records, request.rule_epoch))
        guard_report = self._guard.audit_vectors(scaled)
        weight_map = guard_report.weight_map()

        slices = self._catalog.slice_micro_batches(ingest.records, max(1, request.micro_batch_size), request.rule_epoch)
        vec_by_key = {v.canonical_key: v for v in scaled}
        shard_digests: list[HallShardDigest] = []
        ranker = BeadRankerService(request.rule_epoch, initial_weights=latest_cp.weights)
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

        receipt = self._repo.commit_batch_checkpoint(
            request.batch_id, request.shard_id, request.rule_epoch, _payload_digest(request),
            expected_ver, updated_weights,
            {
                "active_pairs": ingest.active_pairs, "masked_padding_pairs": ingest.masked_padding_pairs,
                "dropped_boundary_count": ingest.dropped_boundary_count,
                "digest_sha256": merged_digest.canonical_digest_sha256,
                "top_recommendations": {r.vitrine_id: r.top_grade_code for r in rankings},
            },
        )
        final_cp = self._repo.get_checkpoint_by_version(request.rule_epoch, receipt.version_seq)
        return RankBatchOutcome(
            receipt, merged_digest, guard_report, final_cp.weights if final_cp is not None else updated_weights,
            rankings, ingest.dropped_boundary_count, ingest.masked_padding_pairs,
        )

    def retract_shard(self, shard_id: str, rule_epoch: str, reason: str = "late_hall_retraction") -> ShardRetractionReceipt:
        return self._repo.retract_hall_shard(shard_id, rule_epoch, reason=reason)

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
            "weights_restored_exactly": retraction.restored_weights.weights_sha256 == first.updated_weights.weights_sha256,
            "large_offset_variance": offset_moments.variance,
        }

    def run_benchmark(self, num_cases: int = 300, batch_size: int = 16) -> ThroughputBenchReport:
        return self._eval.run_throughput_benchmark(num_cases=num_cases, batch_size=batch_size)
