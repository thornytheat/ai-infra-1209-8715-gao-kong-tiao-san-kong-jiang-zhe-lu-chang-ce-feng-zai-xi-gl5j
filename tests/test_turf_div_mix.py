"""Unit tests for turf_div_mix Hamilton quota conservation and sliding-window scatter."""

from __future__ import annotations

from collections import Counter
import unittest

from dropzone_pad_rank.landing_match_ranker.contracts import CalibratedPadScore
from dropzone_pad_rank.turf_div_mix.contracts import TurfDivMixError
from dropzone_pad_rank.turf_div_mix.service import TurfDivMixService


def _make_score(pad_id: str, surface: str, affinity: float) -> CalibratedPadScore:
    return CalibratedPadScore(
        pad_id=pad_id,
        surface_type=surface,
        raw_logits=(affinity, 0.1, -0.2, -0.8),
        calibrated_probs=(0.7, 0.2, 0.08, 0.02),
        primary_prob=0.7,
        affinity_score=affinity,
        free_energy=-1.5,
        feature_radius=0.8,
        is_ood=False,
        ood_reason=None,
        config_hash="hash-div",
    )


class TestTurfDivMix(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = TurfDivMixService()

    def test_hamilton_largest_remainder_conserves_exact_slot_sum(self) -> None:
        weights = {"turf": 0.40, "packed_sand": 0.25, "gravel_pad": 0.20, "pea_gravel": 0.15}
        for total in (0, 1, 3, 6, 7, 11, 17):
            plan = self.svc.allocate_surface_quotas(total, surface_weights=weights)
            self.assertEqual(sum(plan.quotas.values()), total)
        plan7 = self.svc.allocate_surface_quotas(7, surface_weights=weights)
        self.assertEqual(plan7.quotas, {"turf": 3, "packed_sand": 2, "gravel_pad": 1, "pea_gravel": 1})

    def test_hamilton_deterministic_tie_breaking(self) -> None:
        equal_weights = {"turf": 1.0, "packed_sand": 1.0, "gravel_pad": 1.0, "pea_gravel": 1.0}
        plan = self.svc.allocate_surface_quotas(5, surface_weights=equal_weights)
        self.assertEqual(sum(plan.quotas.values()), 5)
        self.assertEqual(plan.quotas["gravel_pad"], 2)

    def test_sliding_window_prevents_consecutive_surface_clustering(self) -> None:
        pool = [
            _make_score("T1", "turf", 0.99),
            _make_score("T2", "turf", 0.98),
            _make_score("S1", "packed_sand", 0.92),
            _make_score("S2", "packed_sand", 0.90),
            _make_score("G1", "gravel_pad", 0.88),
            _make_score("P1", "pea_gravel", 0.86),
        ]
        res = self.svc.scatter_with_sliding_window(
            pool,
            total_slots=6,
            window_size=3,
            max_per_surface_in_window=1,
        )
        self.assertEqual(len(res.slots), 6)
        self.assertEqual(res.relaxed_positions, ())
        surfaces = [slot.surface_type for slot in res.slots]
        for idx in range(len(surfaces) - 2):
            window_counts = Counter(surfaces[idx : idx + 3])
            self.assertLessEqual(max(window_counts.values()), 1)

    def test_supply_redistribution_conserves_total_available_slots(self) -> None:
        pool = [
            _make_score("T1", "turf", 0.95),
            _make_score("T2", "turf", 0.92),
            _make_score("T3", "turf", 0.90),
            _make_score("S1", "packed_sand", 0.89),
            _make_score("S2", "packed_sand", 0.87),
        ]
        res = self.svc.scatter_with_sliding_window(
            pool,
            total_slots=5,
            window_size=2,
            max_per_surface_in_window=1,
        )
        self.assertEqual(sum(res.effective_quotas.values()), 5)
        self.assertEqual(len(res.slots), 5)

    def test_relaxation_flag_recorded_when_single_surface_monopolizes_pool(self) -> None:
        pool = [
            _make_score("T1", "turf", 0.95),
            _make_score("T2", "turf", 0.91),
            _make_score("T3", "turf", 0.85),
        ]
        res = self.svc.scatter_with_sliding_window(
            pool,
            total_slots=3,
            window_size=3,
            max_per_surface_in_window=1,
        )
        self.assertEqual(len(res.slots), 3)
        self.assertEqual(res.relaxed_positions, (1, 2))
        self.assertTrue(res.slots[1].diversity_relaxed)

    def test_rejects_negative_slots_and_invalid_window(self) -> None:
        with self.assertRaises(TurfDivMixError):
            self.svc.allocate_surface_quotas(-1)
        with self.assertRaises(TurfDivMixError):
            self.svc.scatter_with_sliding_window([], total_slots=3, window_size=0)
