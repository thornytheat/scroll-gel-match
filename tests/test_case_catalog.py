"""Unit tests for case_catalog ingestion, window clipping, padding masking, and slicing."""

from __future__ import annotations

import unittest

from scroll_gel_match.case_catalog import (
    CaseCatalogService,
    InspectionWindow,
    VitrineObservation,
    load_silica_grade_catalog,
)


def _obs(
    vid: str,
    epoch_ms: int,
    hall: str = "HALL-SONG",
    tier: str = "song_yuan_silk",
    slot_active: bool = True,
    is_padding: bool = False,
    measured_rh: float | None = 50.2,
) -> VitrineObservation:
    return VitrineObservation(
        vitrine_id=vid,
        hall_id=hall,
        inspection_epoch_ms=epoch_ms,
        artifact_tier=tier,
        target_rh_pct=50.0,
        rh_band_half_width=2.0,
        measured_rh_pct=measured_rh,
        air_exchange_rate=0.18,
        volume_to_gel_ratio=28.0,
        seasonal_temp_span_c=2.1,
        slot_active=slot_active,
        is_padding=is_padding,
    )


class TestCaseCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CaseCatalogService()

    def test_loads_default_silica_grade_catalog(self) -> None:
        grades = load_silica_grade_catalog()
        self.assertGreaterEqual(len(grades), 5)
        ranks = [g.safety_margin_rank for g in grades]
        self.assertEqual(ranks, sorted(ranks))

    def test_half_open_window_includes_start_and_excludes_end(self) -> None:
        win = InspectionWindow("SHIFT-01", start_ms=1000, end_ms=2000)
        observations = [
            _obs("VIT-BEFORE", 999),
            _obs("VIT-AT-START", 1000),
            _obs("VIT-INSIDE", 1500),
            _obs("VIT-AT-END", 2000),
            _obs("VIT-AFTER", 2001),
        ]
        report = self.service.ingest_observations(observations, rule_epoch="E1", window=win)
        self.assertEqual(report.accepted_observations, 2)
        self.assertEqual(report.dropped_boundary_count, 3)
        accepted_vids = {r.vitrine_id for r in report.records}
        self.assertEqual(accepted_vids, {"VIT-AT-START", "VIT-INSIDE"})
        self.assertIn("VIT-AT-END", report.dropped_vitrine_ids)

    def test_adjacent_windows_never_double_count_boundary_event(self) -> None:
        w1 = InspectionWindow("S1", start_ms=1000, end_ms=2000)
        w2 = InspectionWindow("S2", start_ms=2000, end_ms=3000)
        boundary = [_obs("VIT-EDGE", 2000)]
        r1 = self.service.ingest_observations(boundary, rule_epoch="E1", window=w1)
        r2 = self.service.ingest_observations(boundary, rule_epoch="E1", window=w2)
        self.assertEqual(r1.accepted_observations, 0)
        self.assertEqual(r2.accepted_observations, 1)

    def test_masks_padding_inactive_and_placeholder_slots(self) -> None:
        observations = [
            _obs("VIT-REAL-01", 1000),
            _obs("VIT-PAD-01", 1001, is_padding=True),
            _obs("VIT-OFF-02", 1002, slot_active=False),
            _obs("PAD_EMPTY_03", 1003, slot_active=True, is_padding=False),
            _obs("   ", 1004, slot_active=True, is_padding=False),
        ]
        report = self.service.ingest_observations(observations, rule_epoch="E1")
        grade_cnt = len(self.service.grades)
        self.assertEqual(report.active_pairs, grade_cnt)
        self.assertEqual(report.masked_padding_pairs, 4 * grade_cnt)
        masked = [r for r in report.records if not r.active_mask]
        self.assertTrue(all(r.mask_reason != "" for r in masked))

    def test_canonical_sorting_and_micro_batch_slicing(self) -> None:
        obs_a = [_obs("VIT-B", 2000), _obs("VIT-A", 1000)]
        obs_b = [_obs("VIT-A", 1000), _obs("VIT-B", 2000)]
        rep_a = self.service.ingest_observations(obs_a, rule_epoch="E1")
        rep_b = self.service.ingest_observations(obs_b, rule_epoch="E1")
        self.assertEqual([r.canonical_key for r in rep_a.records], [r.canonical_key for r in rep_b.records])
        slices = self.service.slice_micro_batches(rep_a.records, batch_size=3, rule_epoch="E1")
        self.assertEqual(sum(len(s.records) for s in slices), len(rep_a.records))
        self.assertTrue(all(len(s.records) <= 3 for s in slices))

    def test_partition_by_hall_groups_and_counts_accurately(self) -> None:
        observations = [
            _obs("VIT-N1", 1000, hall="HALL-NORTH"),
            _obs("VIT-E1", 1001, hall="HALL-EAST"),
            _obs("VIT-E2", 1002, hall="HALL-EAST", is_padding=True),
        ]
        rep = self.service.ingest_observations(observations, rule_epoch="E1")
        shards = self.service.partition_by_hall(rep.records, rule_epoch="E1")
        self.assertEqual([s.hall_id for s in shards], ["HALL-EAST", "HALL-NORTH"])
        east = shards[0]
        self.assertEqual(east.active_count, len(self.service.grades))
        self.assertEqual(east.masked_count, len(self.service.grades))

    def test_invalid_window_and_batch_size_raise(self) -> None:
        with self.assertRaises(ValueError):
            InspectionWindow("BAD", start_ms=2000, end_ms=2000)
        with self.assertRaises(ValueError):
            self.service.slice_micro_batches((), batch_size=0, rule_epoch="E1")


if __name__ == "__main__":
    unittest.main()
