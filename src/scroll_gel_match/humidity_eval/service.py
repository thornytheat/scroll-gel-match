"""Equivalence validator, ranking reconciliation, and O(N) benchmark service."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from scroll_gel_match.bead_ranker.contracts import RankerWeights, VitrineRankingResult
from scroll_gel_match.bead_ranker.service import BeadRankerService, default_ranker_weights
from scroll_gel_match.case_catalog.contracts import CandidatePairRecord, VitrineObservation
from scroll_gel_match.case_catalog.service import CaseCatalogService
from scroll_gel_match.desiccant_sum.service import DesiccantSumService
from scroll_gel_match.mold_guard.service import MoldGuardService
from scroll_gel_match.rh_scaler.contracts import ScaledCandidateVector
from scroll_gel_match.rh_scaler.service import RhScalerService

from .contracts import (
    FiveModeParityReport,
    ModeParityEntry,
    RankingDriftReport,
    ThroughputBenchReport,
)

TIERS = ("song_yuan_silk", "tang_hemp_scroll", "rare_rubbing", "ming_qing_paper", "general_calligraphy")
HALLS = ("HALL-NORTH-SONG", "HALL-EAST-RUBBING", "HALL-WEST-SCROLL", "HALL-MING-QING")


def generate_synthetic_vitrines(
    num_cases: int,
    seed: int = 202611,
    base_epoch_ms: int = 1_760_000_000_000,
) -> tuple[VitrineObservation, ...]:
    """Generate deterministic realistic vitrine observations for evaluation and benchmarking."""
    rng = random.Random(seed)
    items: list[VitrineObservation] = []
    for idx in range(num_cases):
        tier = TIERS[idx % len(TIERS)]
        is_rare = tier in ("song_yuan_silk", "tang_hemp_scroll", "rare_rubbing")
        target_rh = 50.0 if tier == "song_yuan_silk" else (48.0 if tier == "tang_hemp_scroll" else 52.0)
        items.append(VitrineObservation(f"VIT-{idx + 1:05d}", HALLS[idx % len(HALLS)], base_epoch_ms + idx * 1000, tier, target_rh, 2.0 if is_rare else 3.8, round(target_rh + rng.uniform(-3.2, 3.2), 3), round(rng.uniform(0.08, 0.85), 4), round(rng.uniform(22.0, 65.0) if is_rare else rng.uniform(70.0, 195.0), 3), round(rng.uniform(1.2, 6.5), 3)))
    return tuple(items)


def _max_weight_diff(a: RankerWeights, b: RankerWeights) -> float:
    return max([abs(x - y) for x, y in zip(a.weights, b.weights)] + [abs(a.bias - b.bias)])


def _percentile_95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]


class HumidityEvalService:
    """Verifies ranking reconciliation, five-mode batch parity, and O(N) performance."""

    def __init__(
        self,
        catalog: CaseCatalogService | None = None,
        scaler: RhScalerService | None = None,
        reducer: DesiccantSumService | None = None,
        guard: MoldGuardService | None = None,
    ) -> None:
        self._catalog = catalog if catalog is not None else CaseCatalogService()
        self._scaler = scaler if scaler is not None else RhScalerService()
        self._reducer = reducer if reducer is not None else DesiccantSumService()
        self._guard = guard if guard is not None else MoldGuardService()

    def reconcile_rankings(
        self,
        baseline: Sequence[VitrineRankingResult],
        candidate: Sequence[VitrineRankingResult],
        baseline_label: str = "baseline",
        candidate_label: str = "candidate",
        tolerance: float = 1e-12,
    ) -> RankingDriftReport:
        """Compare candidate grade rankings and score residuals between two runs."""
        base_map = {r.vitrine_id: r for r in baseline}
        cand_map = {r.vitrine_id: r for r in candidate}
        common_ids = sorted(set(base_map) & set(cand_map))
        if not common_ids:
            return RankingDriftReport(baseline_label, candidate_label, 0, 0, 1.0, 0.0, 0.0, True)

        exact_matches = top1_matches = 0
        residuals: list[float] = []
        for vid in common_ids:
            b_res, c_res = base_map[vid], cand_map[vid]
            if [i.grade_code for i in b_res.candidates] == [i.grade_code for i in c_res.candidates]:
                exact_matches += 1
            if b_res.top_grade_code == c_res.top_grade_code:
                top1_matches += 1
            b_scores = {i.grade_code: i.score for i in b_res.candidates}
            c_scores = {i.grade_code: i.score for i in c_res.candidates}
            residuals.extend(abs(b_scores[g] - c_scores[g]) for g in set(b_scores) & set(c_scores))

        max_res = max(residuals) if residuals else 0.0
        mean_res = (sum(residuals) / len(residuals)) if residuals else 0.0
        passed = len(common_ids) == len(base_map) == len(cand_map) and exact_matches == len(common_ids) and max_res <= tolerance
        return RankingDriftReport(
            baseline_label, candidate_label, len(common_ids), exact_matches,
            round(top1_matches / len(common_ids), 6), max_res, mean_res, passed,
        )

    def _run_partitioned_mode(
        self,
        shards: Sequence[Sequence[ScaledCandidateVector]],
        rule_epoch: str,
        weight_map: dict[tuple[str, str, int], float],
        base_weights: RankerWeights,
    ) -> tuple[str, RankerWeights, tuple[VitrineRankingResult, ...]]:
        ranker = BeadRankerService(rule_epoch=rule_epoch, initial_weights=base_weights)
        digests, grad_shards, flat_vecs = [], [], []
        for idx, shard in enumerate(shards):
            flat_vecs.extend(shard)
            digests.append(self._reducer.reduce_vectors(shard, f"shard-{idx:04d}", rule_epoch, sample_weights=weight_map))
            grad_shards.append(ranker.compute_shard_gradient(shard, sample_weights=weight_map))
        merged_digest = self._reducer.merge_digests(digests).merged_digest
        updated_w = ranker.apply_accumulated_step(ranker.merge_accumulators(grad_shards))
        return merged_digest.canonical_digest_sha256, updated_w, ranker.score_and_rank(flat_vecs, weights_override=updated_w)

    def verify_five_mode_parity(
        self,
        records: Sequence[CandidatePairRecord],
        rule_epoch: str,
        micro_batch_size: int = 3,
        tolerance: float = 1e-12,
        seed: int = 42,
    ) -> FiveModeParityReport:
        """Verify strict parity across single, micro-batch, merged, shuffled, and hall-sharded modes."""
        profile = self._scaler.fit(records, rule_epoch=rule_epoch)
        scaled = self._scaler.transform_batch(records, profile)
        weight_map = self._guard.audit_vectors(scaled).weight_map()
        base_weights = default_ranker_weights(rule_epoch)
        base_digest, base_updated, base_rankings = self._run_partitioned_mode([scaled], rule_epoch, weight_map, base_weights)

        shuffled_list = list(scaled)
        random.Random(seed).shuffle(shuffled_list)
        hall_buckets: dict[str, list[ScaledCandidateVector]] = {}
        for vec in scaled:
            hall_buckets.setdefault(vec.hall_id, []).append(vec)

        mode_specs = (
            ("merged_full", [scaled]),
            ("single_record", [[vec] for vec in scaled]),
            ("micro_batch", [list(scaled[i : i + micro_batch_size]) for i in range(0, len(scaled), micro_batch_size)]),
            ("shuffled_order", [shuffled_list[i : i + max(2, micro_batch_size)] for i in range(0, len(shuffled_list), max(2, micro_batch_size))]),
            ("hall_shards", [hall_buckets[h] for h in sorted(hall_buckets)]),
        )

        entries: list[ModeParityEntry] = []
        for mode_name, shards in mode_specs:
            d_sha, upd_w, rankings = self._run_partitioned_mode(shards, rule_epoch, weight_map, base_weights)
            drift = self.reconcile_rankings(base_rankings, rankings, "merged_full", mode_name, tolerance)
            entries.append(
                ModeParityEntry(
                    mode_name, len(shards), d_sha == base_digest,
                    _max_weight_diff(base_updated, upd_w), drift.max_score_residual, drift.passed, upd_w.weights_sha256,
                )
            )

        all_ok = all(e.digest_matches and e.max_weight_residual <= tolerance and e.max_score_residual <= tolerance and e.exact_ranking_match for e in entries)
        return FiveModeParityReport(
            rule_epoch, tolerance, sum(1 for v in scaled if v.active_mask),
            base_digest, base_updated.weights_sha256, tuple(entries), all_ok,
        )

    def run_throughput_benchmark(
        self,
        num_cases: int = 300,
        batch_size: int = 16,
        rule_epoch: str = "CURATION-BENCH-2026Q1",
    ) -> ThroughputBenchReport:
        """Measure O(N) end-to-end throughput, per-batch P95 latency, and peak tracemalloc KB."""
        if num_cases <= 0 or batch_size <= 0:
            raise ValueError("num_cases and batch_size must be positive")
        observations = generate_synthetic_vitrines(num_cases=num_cases)

        tracemalloc.start()
        t_start = time.perf_counter()
        ingest = self._catalog.ingest_observations(observations, rule_epoch=rule_epoch)
        scaled = self._scaler.transform_batch(ingest.records, self._scaler.fit(ingest.records, rule_epoch=rule_epoch))
        guard_report = self._guard.audit_vectors(scaled)
        weight_map = guard_report.weight_map()

        ranker = BeadRankerService(rule_epoch=rule_epoch)
        batch_latencies_ms, digests = [], []
        for idx in range(0, len(scaled), batch_size):
            t_b0 = time.perf_counter()
            chunk = scaled[idx : idx + batch_size]
            digests.append(self._reducer.reduce_vectors(chunk, f"bench-{idx // batch_size:04d}", rule_epoch, sample_weights=weight_map))
            ranker.accumulate_micro_batch(chunk, sample_weights=weight_map)
            batch_latencies_ms.append((time.perf_counter() - t_b0) * 1000.0)

        merged = self._reducer.merge_digests(digests).merged_digest
        ranker.apply_accumulated_step()
        ranker.score_and_rank(scaled, guard_report=guard_report)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        full_digest = self._reducer.reduce_vectors(scaled, "bench-full", rule_epoch, sample_weights=weight_map)
        elapsed_sec = max(elapsed_ms / 1000.0, 1e-6)
        return ThroughputBenchReport(
            num_cases, batch_size, len(scaled), elapsed_ms, num_cases / elapsed_sec,
            len(scaled) / elapsed_sec, _percentile_95(batch_latencies_ms), peak_bytes / 1024.0,
            merged.canonical_digest_sha256 == full_digest.canonical_digest_sha256,
        )
