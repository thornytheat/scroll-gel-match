"""Unit tests for humidity_eval five-mode parity validator, ranking reconciliation, and benchmark."""

from __future__ import annotations

import unittest

from scroll_gel_match.bead_ranker import BeadRankerService, default_ranker_weights
from scroll_gel_match.case_catalog import CaseCatalogService, VitrineObservation
from scroll_gel_match.humidity_eval import HumidityEvalService, generate_synthetic_vitrines
from scroll_gel_match.rh_scaler import RhScalerService


class TestHumidityEval(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = CaseCatalogService()
        self.scaler = RhScalerService()
        self.eval = HumidityEvalService(catalog=self.catalog, scaler=self.scaler)

    def test_five_mode_parity_passes_strictly_across_all_modes(self) -> None:
        obs = generate_synthetic_vitrines(num_cases=12, seed=1423)
        recs = self.catalog.ingest_observations(obs, rule_epoch="E1").records
        report = self.eval.verify_five_mode_parity(recs, rule_epoch="E1", micro_batch_size=3)
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.modes), 5)
        for entry in report.modes:
            self.assertTrue(entry.digest_matches)
            self.assertTrue(entry.exact_ranking_match)
            self.assertLessEqual(entry.max_weight_residual, 1e-12)
            self.assertLessEqual(entry.max_score_residual, 1e-12)

    def test_five_mode_parity_remains_invariant_with_padding_slots(self) -> None:
        base_obs = list(generate_synthetic_vitrines(num_cases=8, seed=77))
        padded_obs = base_obs + [
            VitrineObservation("PAD_1", "HALL-NORTH-SONG", 1_760_000_099_000, "general_calligraphy", 55.0, 4.0, -999.0, -999.0, -999.0, -999.0, is_padding=True),
            VitrineObservation("PAD_2", "HALL-EAST-RUBBING", 1_760_000_099_500, "general_calligraphy", 55.0, 4.0, 88.0, 9.0, 500.0, 20.0, slot_active=False),
        ]
        r_clean = self.eval.verify_five_mode_parity(
            self.catalog.ingest_observations(base_obs, rule_epoch="E1").records,
            rule_epoch="E1",
        )
        r_pad = self.eval.verify_five_mode_parity(
            self.catalog.ingest_observations(padded_obs, rule_epoch="E1").records,
            rule_epoch="E1",
        )
        self.assertTrue(r_clean.all_passed and r_pad.all_passed)
        self.assertEqual(r_clean.baseline_digest_sha256, r_pad.baseline_digest_sha256)
        self.assertEqual(r_clean.baseline_weights_sha256, r_pad.baseline_weights_sha256)

    def test_reconcile_rankings_detects_exact_match_and_drift(self) -> None:
        obs = generate_synthetic_vitrines(num_cases=6, seed=11)
        recs = self.catalog.ingest_observations(obs, rule_epoch="E1").records
        vecs = self.scaler.transform_batch(recs, self.scaler.fit(recs, rule_epoch="E1"))

        w_a = default_ranker_weights("E1", weights=(-0.3, -0.5, -0.2, -0.1, 0.7))
        w_b = default_ranker_weights("E1", weights=(0.8, 0.6, 0.5, 0.4, -0.9))
        ranker = BeadRankerService("E1", initial_weights=w_a)
        rank_a = ranker.score_and_rank(vecs, weights_override=w_a)
        rank_b = ranker.score_and_rank(vecs, weights_override=w_b)

        same_report = self.eval.reconcile_rankings(rank_a, rank_a)
        drift_report = self.eval.reconcile_rankings(rank_a, rank_b)
        self.assertTrue(same_report.passed)
        self.assertEqual(same_report.max_score_residual, 0.0)
        self.assertFalse(drift_report.passed)
        self.assertGreater(drift_report.max_score_residual, 0.01)

    def test_throughput_benchmark_reports_positive_metrics_and_parity(self) -> None:
        bench = self.eval.run_throughput_benchmark(num_cases=40, batch_size=8)
        self.assertTrue(bench.parity_verified)
        self.assertEqual(bench.num_cases, 40)
        self.assertGreater(bench.throughput_cases_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_ms, 0.0)
        self.assertGreater(bench.peak_kb, 0.0)

    def test_synthetic_vitrine_generator_is_deterministic(self) -> None:
        a = generate_synthetic_vitrines(num_cases=10, seed=555)
        b = generate_synthetic_vitrines(num_cases=10, seed=555)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 10)

    def test_benchmark_rejects_non_positive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.eval.run_throughput_benchmark(num_cases=0, batch_size=8)
        with self.assertRaises(ValueError):
            self.eval.run_throughput_benchmark(num_cases=10, batch_size=0)


if __name__ == "__main__":
    unittest.main()
