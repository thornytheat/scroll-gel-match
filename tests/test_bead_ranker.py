"""Unit tests for bead_ranker epoch locking, gradient clipping, micro-batch parity, and tie-breaking."""

from __future__ import annotations

import math
import random
import unittest

from scroll_gel_match.bead_ranker import (
    BeadRankerService,
    RankerConfig,
    RankerEpochMismatchError,
    default_ranker_weights,
)
from scroll_gel_match.case_catalog import CaseCatalogService, VitrineObservation
from scroll_gel_match.rh_scaler import RhScalerService, ScaledCandidateVector


class TestBeadRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = CaseCatalogService()
        self.scaler = RhScalerService()

    def _vectors(self, epoch: str = "E1"):
        obs = [
            VitrineObservation("V1", "HALL-A", 1000, "song_yuan_silk", 50.0, 2.0, 50.2, 0.12, 22.0, 1.8),
            VitrineObservation("V2", "HALL-B", 1001, "ming_qing_paper", 55.0, 3.5, 54.4, 0.44, 115.0, 3.6),
            VitrineObservation("V3", "HALL-C", 1002, "rare_rubbing", 48.0, 2.1, 48.5, 0.21, 35.0, 2.3),
        ]
        recs = self.catalog.ingest_observations(obs, rule_epoch=epoch).records
        prof = self.scaler.fit(recs, rule_epoch=epoch)
        return self.scaler.transform_batch(recs, prof)

    def test_micro_batch_single_and_shuffled_produce_identical_weights(self) -> None:
        vecs = self._vectors("E1")
        init_w = default_ranker_weights("E1")

        r_full = BeadRankerService("E1", initial_weights=init_w)
        r_full.accumulate_micro_batch(vecs)
        w_full = r_full.apply_accumulated_step()

        r_single = BeadRankerService("E1", initial_weights=init_w)
        for v in vecs:
            r_single.accumulate_micro_batch([v])
        w_single = r_single.apply_accumulated_step()

        shuffled = list(vecs)
        random.Random(99).shuffle(shuffled)
        r_shuf = BeadRankerService("E1", initial_weights=init_w)
        for i in range(0, len(shuffled), 4):
            r_shuf.accumulate_micro_batch(shuffled[i : i + 4])
        w_shuf = r_shuf.apply_accumulated_step()

        self.assertEqual(w_full.weights_sha256, w_single.weights_sha256)
        self.assertEqual(w_full.weights_sha256, w_shuf.weights_sha256)

    def test_rule_epoch_rollover_forcibly_clears_pending_gradients(self) -> None:
        vecs_e1 = self._vectors("E1")
        vecs_e2 = self._vectors("E2")
        ranker = BeadRankerService("E1")
        ranker.accumulate_micro_batch(vecs_e1)
        self.assertGreater(ranker.pending_accumulator.active_count, 0)

        ranker.switch_rule_epoch("E2")
        self.assertEqual(ranker.rule_epoch, "E2")
        self.assertEqual(ranker.pending_accumulator.active_count, 0)
        self.assertEqual(ranker.pending_accumulator.total_weight_str, "0")
        self.assertTrue(all(g == "0" for g in ranker.pending_accumulator.grad_weights_str))

        ranker.accumulate_micro_batch(vecs_e2)
        w_after_switch = ranker.apply_accumulated_step()

        fresh_e2 = BeadRankerService("E2")
        fresh_e2.accumulate_micro_batch(vecs_e2)
        w_fresh = fresh_e2.apply_accumulated_step()
        self.assertEqual(w_after_switch.weights_sha256, w_fresh.weights_sha256)

    def test_cross_epoch_accumulation_raises_mismatch_error(self) -> None:
        vecs_e2 = self._vectors("E2")
        ranker = BeadRankerService("E1")
        with self.assertRaises(RankerEpochMismatchError):
            ranker.accumulate_micro_batch(vecs_e2)

    def test_gradient_norm_clipping_bounds_step_under_extreme_features(self) -> None:
        extreme_vec = ScaledCandidateVector(
            vitrine_id="V-EXT",
            hall_id="HALL-X",
            grade_code="PRO-50-FINE",
            inspection_epoch_ms=1000,
            rule_epoch="E1",
            artifact_tier="general_calligraphy",
            rh_band_half_width=3.5,
            safety_margin_rank=1,
            active_mask=True,
            relevance_label=1.0,
            features=(1e4, -1e4, 1e4, -1e4, 1e4),
            missing_flags=(False, False, False, False, False),
            extreme_flags=(True, True, True, True, True),
            raw_snapshot=(0.5, 1.0, 100.0, 3.0, 9.0),
        )
        cfg = RankerConfig(learning_rate=0.1, l2_reg=0.01, max_grad_norm=1.0)
        ranker = BeadRankerService("E1", config=cfg)
        before = ranker.weights
        ranker.accumulate_micro_batch([extreme_vec])
        after = ranker.apply_accumulated_step()

        delta_sq = sum((a - b) ** 2 for a, b in zip(after.weights, before.weights)) + (after.bias - before.bias) ** 2
        self.assertLessEqual(math.sqrt(delta_sq), cfg.learning_rate * cfg.max_grad_norm + 1e-9)
        self.assertTrue(all(math.isfinite(x) for x in after.weights))
        self.assertTrue(math.isfinite(after.bias))

    def test_deterministic_tie_breaking_uses_safety_margin_rank_and_grade_code(self) -> None:
        zero_weights = default_ranker_weights("E1", weights=(0.0, 0.0, 0.0, 0.0, 0.0), bias=0.0)
        ranker = BeadRankerService("E1", initial_weights=zero_weights)
        tied_vecs = [
            ScaledCandidateVector("V-TIE", "H1", "GRADE-Z", 1000, "E1", "ming_qing_paper", 3.0, 2, True, 0.5, (0.0,) * 5, (False,) * 5, (False,) * 5, (0.2, 0.0, 100.0, 2.0, 8.0)),
            ScaledCandidateVector("V-TIE", "H1", "GRADE-A", 1000, "E1", "ming_qing_paper", 3.0, 2, True, 0.5, (0.0,) * 5, (False,) * 5, (False,) * 5, (0.2, 0.0, 100.0, 2.0, 8.0)),
            ScaledCandidateVector("V-TIE", "H1", "GRADE-M", 1000, "E1", "ming_qing_paper", 3.0, 1, True, 0.5, (0.0,) * 5, (False,) * 5, (False,) * 5, (0.2, 0.0, 100.0, 2.0, 8.0)),
        ]
        res_a = ranker.score_and_rank(tied_vecs)[0]
        res_b = ranker.score_and_rank(list(reversed(tied_vecs)))[0]
        order_a = [c.grade_code for c in res_a.candidates]
        order_b = [c.grade_code for c in res_b.candidates]
        self.assertEqual(order_a, ["GRADE-M", "GRADE-A", "GRADE-Z"])
        self.assertEqual(order_a, order_b)

    def test_padding_vectors_ignored_during_gradient_update_and_scoring(self) -> None:
        vecs = list(self._vectors("E1"))
        pad_vec = ScaledCandidateVector(
            vitrine_id="PAD_99",
            hall_id="H1",
            grade_code="PRO-50-FINE",
            inspection_epoch_ms=1099,
            rule_epoch="E1",
            artifact_tier="general_calligraphy",
            rh_band_half_width=4.0,
            safety_margin_rank=1,
            active_mask=False,
            relevance_label=1.0,
            features=(9.0, 9.0, 9.0, 9.0, 9.0),
            missing_flags=(False,) * 5,
            extreme_flags=(False,) * 5,
            raw_snapshot=(1.0, 1.0, 100.0, 2.0, 8.0),
        )
        r1 = BeadRankerService("E1")
        r1.accumulate_micro_batch(vecs)
        w1 = r1.apply_accumulated_step()

        r2 = BeadRankerService("E1")
        r2.accumulate_micro_batch(vecs + [pad_vec])
        w2 = r2.apply_accumulated_step()
        self.assertEqual(w1.weights_sha256, w2.weights_sha256)
        scored = r2.score_and_rank(vecs + [pad_vec])
        self.assertNotIn("PAD_99", {r.vitrine_id for r in scored})


if __name__ == "__main__":
    unittest.main()
