"""Unit tests for mold_guard gasket leakage damping, physical bounds, and rare silk scroll protection."""

from __future__ import annotations

import unittest

from scroll_gel_match.case_catalog import CaseCatalogService, VitrineObservation
from scroll_gel_match.mold_guard import MoldGuardService, load_vitrine_safety_policy
from scroll_gel_match.rh_scaler import RhScalerService


class TestMoldGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = CaseCatalogService()
        self.scaler = RhScalerService()
        self.guard = MoldGuardService()

    def _audit(self, obs_list: list[VitrineObservation]):
        recs = self.catalog.ingest_observations(obs_list, rule_epoch="E1").records
        prof = self.scaler.fit(recs, rule_epoch="E1")
        vecs = self.scaler.transform_batch(recs, prof)
        return self.guard.audit_vectors(vecs)

    def test_loads_default_vitrine_safety_policy(self) -> None:
        policy = load_vitrine_safety_policy()
        self.assertIn("song_yuan_silk", policy.protected_tiers)
        self.assertGreater(policy.outlier_damping_weight, 0.0)
        self.assertLessEqual(policy.outlier_damping_weight, 0.2)

    def test_damps_gasket_seal_leakage_without_dropping_normal_halls(self) -> None:
        obs = [
            VitrineObservation("V-NORM-1", "H1", 1000, "ming_qing_paper", 54.0, 3.5, 53.5, 0.32, 110.0, 3.0),
            VitrineObservation("V-NORM-2", "H1", 1001, "ming_qing_paper", 54.0, 3.5, 54.2, 0.36, 120.0, 3.2),
            VitrineObservation("V-LEAK-3", "H2", 1002, "general_calligraphy", 55.0, 4.0, 56.0, 6.5, 130.0, 3.5),
        ]
        report = self._audit(obs)
        by_vid = {}
        for dec in report.decisions:
            by_vid.setdefault(dec.vitrine_id, []).append(dec)

        self.assertTrue(all(d.reliability_weight == 1.0 for d in by_vid["V-NORM-1"]))
        self.assertTrue(all(d.status == "damped_outlier" for d in by_vid["V-LEAK-3"]))
        self.assertTrue(all(d.reliability_weight <= 0.15 for d in by_vid["V-LEAK-3"]))
        self.assertGreater(len(report.incidents), 0)

    def test_quarantines_catastrophic_physical_bound_breach(self) -> None:
        obs = [
            VitrineObservation("V-NORM", "H1", 1000, "ming_qing_paper", 54.0, 3.5, 54.0, 0.3, 110.0, 3.0),
            VitrineObservation("V-BROKEN", "H2", 1001, "general_calligraphy", 55.0, 4.0, 99.0, -0.5, -10.0, 60.0),
        ]
        report = self._audit(obs)
        broken = [d for d in report.decisions if d.vitrine_id == "V-BROKEN"]
        self.assertTrue(all(d.status == "quarantined" for d in broken))
        self.assertTrue(all(d.reliability_weight == 0.0 for d in broken))
        self.assertGreaterEqual(report.quarantined_count, len(self.catalog.grades))

    def test_preserves_song_yuan_silk_narrow_band_long_tail_at_full_weight(self) -> None:
        # Majority of vitrines are standard paper scrolls with high volume-to-gel ratio (~140);
        # one Song/Yuan silk scroll packs extra conditioned silica gel (ratio 18.0) with tight ±1.8% RH band.
        obs = [
            VitrineObservation(f"V-PAPER-{i}", "H1", 1000 + i, "ming_qing_paper", 54.0, 3.8, 54.0, 0.42, 140.0 + i, 3.5)
            for i in range(8)
        ]
        obs.append(
            VitrineObservation("V-SONG-SILK", "H-RARE", 1099, "song_yuan_silk", 50.0, 1.8, 50.1, 0.08, 18.0, 1.2)
        )
        report = self._audit(obs)
        silk_decisions = [d for d in report.decisions if d.vitrine_id == "V-SONG-SILK"]
        self.assertGreater(len(silk_decisions), 0)
        self.assertTrue(all(d.status == "protected_rare" for d in silk_decisions))
        self.assertTrue(all(d.protected_rare for d in silk_decisions))
        self.assertTrue(all(d.reliability_weight == 1.0 for d in silk_decisions))

    def test_rare_scroll_still_quarantined_on_hard_physical_violation(self) -> None:
        obs = [
            VitrineObservation("V-SONG-HAZARD", "H-RARE", 1000, "song_yuan_silk", 50.0, 1.8, 99.5, 18.0, 20.0, 2.0),
        ]
        report = self._audit(obs)
        decisions = [d for d in report.decisions if d.vitrine_id == "V-SONG-HAZARD"]
        self.assertTrue(all(d.status == "quarantined" for d in decisions))
        self.assertTrue(all(d.reliability_weight == 0.0 for d in decisions))

    def test_padding_slots_receive_zero_weight_without_incident_noise(self) -> None:
        obs = [
            VitrineObservation("V-OK", "H1", 1000, "ming_qing_paper", 54.0, 3.5, 54.0, 0.3, 110.0, 3.0),
            VitrineObservation("PAD_EMPTY", "H1", 1001, "general_calligraphy", 55.0, 4.0, 99.0, 20.0, -5.0, 90.0, is_padding=True),
        ]
        report = self._audit(obs)
        pad_dec = [d for d in report.decisions if d.vitrine_id == "PAD_EMPTY"]
        self.assertTrue(all(d.status == "masked_padding" and d.reliability_weight == 0.0 for d in pad_dec))
        self.assertEqual(len(report.incidents), 0)


if __name__ == "__main__":
    unittest.main()
