"""Unit tests for desiccant_sum deterministic five-mode shard reduction and large-offset stability."""

from __future__ import annotations

import random
import unittest

from scroll_gel_match.case_catalog import CaseCatalogService, VitrineObservation
from scroll_gel_match.desiccant_sum import DesiccantSumService, ShardEpochConflictError
from scroll_gel_match.rh_scaler import RhScalerService


class TestDesiccantSum(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = CaseCatalogService()
        self.scaler = RhScalerService()
        self.reducer = DesiccantSumService()

    def _make_vectors(self, include_padding: bool = False):
        obs = [
            VitrineObservation("V1", "HALL-A", 1000, "song_yuan_silk", 50.0, 2.0, 50.3, 0.14, 24.0, 1.8),
            VitrineObservation("V2", "HALL-B", 1001, "rare_rubbing", 48.0, 2.2, 48.7, 0.24, 38.0, 2.5),
            VitrineObservation("V3", "HALL-A", 1002, "ming_qing_paper", 54.0, 3.5, 53.1, 0.45, 112.0, 3.8),
            VitrineObservation("V4", "HALL-C", 1003, "general_calligraphy", 55.0, 4.0, 56.2, 0.62, 165.0, 5.1),
        ]
        if include_padding:
            obs.append(
                VitrineObservation("PAD_X", "HALL-B", 1004, "general_calligraphy", 55.0, 4.0, 80.0, 5.0, 300.0, 10.0, is_padding=True)
            )
        recs = self.catalog.ingest_observations(obs, rule_epoch="E1").records
        prof = self.scaler.fit(recs, rule_epoch="E1")
        return self.scaler.transform_batch(recs, prof)

    def test_five_state_digest_invariance(self) -> None:
        vecs = self._make_vectors(include_padding=True)
        merged_full = self.reducer.reduce_vectors(vecs, shard_id="full", rule_epoch="E1")

        single_digests = [
            self.reducer.reduce_vectors([v], shard_id=f"s-{i}", rule_epoch="E1")
            for i, v in enumerate(vecs)
        ]
        from_single = self.reducer.merge_digests(single_digests).merged_digest

        micro_digests = [
            self.reducer.reduce_vectors(vecs[i : i + 3], shard_id=f"m-{i}", rule_epoch="E1")
            for i in range(0, len(vecs), 3)
        ]
        from_micro = self.reducer.merge_digests(micro_digests).merged_digest

        shuffled = list(vecs)
        random.Random(1423).shuffle(shuffled)
        shuf_digests = [
            self.reducer.reduce_vectors(shuffled[i : i + 4], shard_id=f"sh-{i}", rule_epoch="E1")
            for i in range(0, len(shuffled), 4)
        ]
        from_shuf = self.reducer.merge_digests(shuf_digests).merged_digest

        by_hall: dict[str, list] = {}
        for v in vecs:
            by_hall.setdefault(v.hall_id, []).append(v)
        hall_digests = [
            self.reducer.reduce_vectors(by_hall[h], shard_id=f"hall-{h}", rule_epoch="E1")
            for h in sorted(by_hall)
        ]
        from_halls = self.reducer.merge_digests(hall_digests).merged_digest

        for other in (from_single, from_micro, from_shuf, from_halls):
            self.assertEqual(merged_full.canonical_digest_sha256, other.canonical_digest_sha256)
            self.assertEqual(merged_full.active_count, other.active_count)
            for a, b in zip(merged_full.axes, other.axes):
                self.assertAlmostEqual(a.mean, b.mean, places=12)
                self.assertAlmostEqual(a.variance, b.variance, places=12)

    def test_large_offset_1e9_plus_delta_avoids_catastrophic_cancellation(self) -> None:
        base = 1_000_000_000.0
        series = [base + 1e-4, base + 2e-4, base + 3e-4]
        acc = self.reducer.reduce_scalar_series(series)
        expected_var = 2.0 / 3.0 * 1e-8  # variance of [1e-4, 2e-4, 3e-4]
        self.assertAlmostEqual(acc.mean, base + 2e-4, places=9)
        self.assertAlmostEqual(acc.variance, expected_var, places=18)

    def test_padding_slots_excluded_from_numerator_and_denominator(self) -> None:
        vecs_clean = self._make_vectors(include_padding=False)
        vecs_padded = self._make_vectors(include_padding=True)
        d_clean = self.reducer.reduce_vectors(vecs_clean, shard_id="clean", rule_epoch="E1")
        d_pad = self.reducer.reduce_vectors(vecs_padded, shard_id="padded", rule_epoch="E1")
        self.assertEqual(d_clean.active_count, d_pad.active_count)
        self.assertEqual(d_clean.canonical_digest_sha256, d_pad.canonical_digest_sha256)
        self.assertGreater(d_pad.masked_count, 0)

    def test_merge_rejects_mixed_rule_epochs(self) -> None:
        vecs = self._make_vectors()
        d1 = self.reducer.reduce_vectors(vecs[:3], shard_id="s1", rule_epoch="E1")
        obs_e2 = [VitrineObservation("V9", "HALL-A", 1009, "ming_qing_paper", 54.0, 3.5, 53.0, 0.3, 100.0, 3.0)]
        r_e2 = self.catalog.ingest_observations(obs_e2, rule_epoch="E2").records
        v_e2 = self.scaler.transform_batch(r_e2, self.scaler.fit(r_e2, rule_epoch="E2"))
        d2 = self.reducer.reduce_vectors(v_e2, shard_id="s2", rule_epoch="E2")
        with self.assertRaises(ShardEpochConflictError):
            self.reducer.merge_digests([d1, d2])

    def test_shard_merge_order_is_commutative_and_associative(self) -> None:
        vecs = self._make_vectors()
        d1 = self.reducer.reduce_vectors(vecs[:5], shard_id="a", rule_epoch="E1")
        d2 = self.reducer.reduce_vectors(vecs[5:12], shard_id="b", rule_epoch="E1")
        d3 = self.reducer.reduce_vectors(vecs[12:], shard_id="c", rule_epoch="E1")
        m_abc = self.reducer.merge_digests([d1, d2, d3]).merged_digest
        m_cba = self.reducer.merge_digests([d3, d2, d1]).merged_digest
        m_assoc = self.reducer.merge_digests([self.reducer.merge_digests([d1, d2]).merged_digest, d3]).merged_digest
        self.assertEqual(m_abc.canonical_digest_sha256, m_cba.canonical_digest_sha256)
        self.assertEqual(m_abc.canonical_digest_sha256, m_assoc.canonical_digest_sha256)

    def test_empty_and_zero_weight_shard_reduction(self) -> None:
        vecs = self._make_vectors()[:5]
        zero_weights = {v.canonical_key: 0.0 for v in vecs}
        digest = self.reducer.reduce_vectors(vecs, shard_id="z", rule_epoch="E1", sample_weights=zero_weights)
        self.assertEqual(digest.active_count, 0)
        self.assertEqual(digest.total_weight, 0.0)
        self.assertEqual(digest.weighted_mean_label, 0.0)


if __name__ == "__main__":
    unittest.main()
