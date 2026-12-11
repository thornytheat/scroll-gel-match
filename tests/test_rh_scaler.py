"""Unit tests for rh_scaler versioned scaling, sentinel isolation, and extreme-scale stability."""

from __future__ import annotations

import math
import unittest

from scroll_gel_match.case_catalog import CaseCatalogService, VitrineObservation
from scroll_gel_match.rh_scaler import (
    RhScalerService,
    ScalerEpochMismatchError,
    compress_extreme_scalar,
    is_missing_sentinel,
)


class TestRhScaler(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = CaseCatalogService()
        self.scaler = RhScalerService()

    def _build_pair_records(self, obs_list: list[VitrineObservation], epoch: str = "E1"):
        return self.catalog.ingest_observations(obs_list, rule_epoch=epoch).records

    def test_missing_sentinels_isolated_from_axis_moments(self) -> None:
        clean_obs = [
            VitrineObservation("V1", "H1", 1000, "song_yuan_silk", 50.0, 2.0, 50.0, 0.2, 30.0, 2.0),
            VitrineObservation("V2", "H1", 1001, "ming_qing_paper", 54.0, 3.5, 54.0, 0.6, 90.0, 4.0),
        ]
        with_sentinels = clean_obs + [
            VitrineObservation("V3", "H1", 1002, "ming_qing_paper", 54.0, 3.5, -999.0, -9999.0, float("nan"), None),
            VitrineObservation("V4", "H1", 1003, "ming_qing_paper", 54.0, 3.5, float("inf"), None, -999.0, float("-inf")),
        ]
        prof_clean = self.scaler.fit(self._build_pair_records(clean_obs), rule_epoch="E1")
        prof_dirty = self.scaler.fit(self._build_pair_records(with_sentinels), rule_epoch="E1")

        # Means and stds of air_exchange_rate / volume_to_gel_ratio / temp_span must remain untouched
        for idx in (0, 1, 2, 3):
            self.assertAlmostEqual(prof_clean.axes[idx].mean, prof_dirty.axes[idx].mean, places=12)
            self.assertAlmostEqual(prof_clean.axes[idx].std, prof_dirty.axes[idx].std, places=12)
        self.assertGreater(prof_dirty.axes[0].missing_count, 0)
        self.assertTrue(is_missing_sentinel(-999.0))
        self.assertTrue(is_missing_sentinel(float("nan")))

    def test_extreme_scales_1e120_and_1e_minus_120_remain_finite(self) -> None:
        obs = [
            VitrineObservation("V1", "H1", 1000, "ming_qing_paper", 52.0, 3.0, 52.0, 1e120, 1e-120, 3.0),
            VitrineObservation("V2", "H1", 1001, "ming_qing_paper", 52.0, 3.0, 53.0, -1e120, 5e-120, 4.0),
            VitrineObservation("V3", "H1", 1002, "ming_qing_paper", 52.0, 3.0, 51.0, 0.4, 80.0, 2.5),
        ]
        records = self._build_pair_records(obs)
        profile = self.scaler.fit(records, rule_epoch="E1")
        vectors = self.scaler.transform_batch(records, profile)

        for axis in profile.axes:
            self.assertTrue(math.isfinite(axis.mean))
            self.assertTrue(math.isfinite(axis.std))
        for vec in vectors:
            for val in vec.features:
                self.assertTrue(math.isfinite(val))
        hi, hi_flag = compress_extreme_scalar(1e120)
        lo, lo_flag = compress_extreme_scalar(1e-120)
        self.assertTrue(hi_flag and lo_flag)
        self.assertTrue(math.isfinite(hi) and lo > 0.0)

    def test_zero_variance_axis_maps_cleanly_without_division_error(self) -> None:
        obs = [
            VitrineObservation("V1", "H1", 1000, "ming_qing_paper", 52.0, 3.0, 52.0, 0.25, 100.0, 3.0),
            VitrineObservation("V2", "H1", 1001, "ming_qing_paper", 52.0, 3.0, 52.0, 0.25, 100.0, 3.0),
        ]
        records = self._build_pair_records(obs)
        profile = self.scaler.fit(records, rule_epoch="E1")
        self.assertTrue(profile.axes[0].zero_variance)
        self.assertEqual(profile.axes[0].std, 0.0)
        vectors = self.scaler.transform_batch(records, profile)
        self.assertTrue(all(v.features[0] == 0.0 for v in vectors))

    def test_rule_epoch_mismatch_raises_on_fit_and_transform(self) -> None:
        obs = [VitrineObservation("V1", "H1", 1000, "ming_qing_paper", 52.0, 3.0, 52.0, 0.25, 100.0, 3.0)]
        rec_e1 = self._build_pair_records(obs, epoch="EPOCH-1")
        rec_e2 = self._build_pair_records(obs, epoch="EPOCH-2")
        with self.assertRaises(ScalerEpochMismatchError):
            self.scaler.fit(rec_e1, rule_epoch="EPOCH-2")
        prof_e1 = self.scaler.fit(rec_e1, rule_epoch="EPOCH-1")
        with self.assertRaises(ScalerEpochMismatchError):
            self.scaler.transform_batch(rec_e2, prof_e1)

    def test_padding_slots_do_not_shift_fitted_profile(self) -> None:
        real_obs = [
            VitrineObservation("V1", "H1", 1000, "song_yuan_silk", 50.0, 2.0, 50.2, 0.15, 25.0, 2.0),
            VitrineObservation("V2", "H1", 1001, "ming_qing_paper", 55.0, 3.5, 54.8, 0.55, 120.0, 4.5),
        ]
        padded_obs = real_obs + [
            VitrineObservation("PAD_1", "H1", 1002, "general_calligraphy", 55.0, 4.0, 88.0, 9.0, 999.0, 25.0, is_padding=True),
        ]
        p_real = self.scaler.fit(self._build_pair_records(real_obs), rule_epoch="E1")
        p_pad = self.scaler.fit(self._build_pair_records(padded_obs), rule_epoch="E1")
        for a, b in zip(p_real.axes, p_pad.axes):
            self.assertAlmostEqual(a.mean, b.mean, places=12)
            self.assertAlmostEqual(a.std, b.std, places=12)
        self.assertGreater(p_pad.masked_record_count, 0)

    def test_order_invariant_fit_and_transform(self) -> None:
        obs = [
            VitrineObservation("V3", "H2", 1003, "rare_rubbing", 48.0, 2.2, 48.5, 0.22, 35.0, 2.4),
            VitrineObservation("V1", "H1", 1001, "song_yuan_silk", 50.0, 2.0, 50.1, 0.12, 22.0, 1.7),
            VitrineObservation("V2", "H1", 1002, "ming_qing_paper", 55.0, 3.5, 53.9, 0.48, 115.0, 3.9),
        ]
        r_fwd = self._build_pair_records(obs)
        r_rev = tuple(reversed(r_fwd))
        p_fwd = self.scaler.fit(r_fwd, rule_epoch="E1")
        p_rev = self.scaler.fit(r_rev, rule_epoch="E1")
        self.assertEqual(p_fwd, p_rev)


if __name__ == "__main__":
    unittest.main()
