"""Unit tests for windcone_maint_rerank half-open intervals and freshness decay."""

from __future__ import annotations

import unittest

from dropzone_pad_rank.jumper_pref_prep.contracts import (
    CrosswindWindow,
    JumperDispatchProfile,
    LandingPadCandidate,
    MaintenanceWindow,
)
from dropzone_pad_rank.turf_div_mix.contracts import ScatteredPadSlot
from dropzone_pad_rank.windcone_maint_rerank.contracts import WindconeRerankError
from dropzone_pad_rank.windcone_maint_rerank.service import (
    WindconeMaintRerankService,
    is_in_half_open_window,
)


class TestWindconeMaintRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = WindconeMaintRerankService(cache_store={})
        self.policy = {"freshness_half_life_sec": 300.0, "freshness_weight": 0.40, "top_k": 4}
        self.profile = JumperDispatchProfile(
            callsign="VIPER-04",
            license_tier="B",
            exit_weight_lb=180.0,
            canopy_area_sqft=170.0,
            wing_loading_lb_sqft=1.0588,
            wing_loading_margin=0.2412,
            crosswind_limit_kt=15.0,
            max_wing_loading_lb_sqft=1.30,
            min_clearance_m=95.0,
            target_landing_utc=1733581000,
        )

    def test_half_open_interval_excludes_start_and_permits_end(self) -> None:
        self.assertTrue(is_in_half_open_window(1000, 1000, 1300))
        self.assertTrue(is_in_half_open_window(1299, 1000, 1300))
        self.assertFalse(is_in_half_open_window(1300, 1000, 1300))
        self.assertFalse(is_in_half_open_window(999, 1000, 1300))

    def test_rerank_excludes_start_boundary_maintenance_and_keeps_end_boundary(self) -> None:
        cand_start = LandingPadCandidate(
            pad_id="PAD-START-EXCL",
            surface_type="turf",
            base_suitability=0.95,
            surface_gust_shear_kt=4.0,
            turbulence_index=0.15,
            obstacle_clearance_m=150.0,
            instant_crosswind_kt=8.0,
            telemetry_utc=1733580990,
            maintenance_windows=(MaintenanceWindow(start_utc=1733581000, end_utc=1733581300, reason="sock_swap"),),
        )
        cand_end = LandingPadCandidate(
            pad_id="PAD-END-OPEN",
            surface_type="packed_sand",
            base_suitability=0.88,
            surface_gust_shear_kt=4.5,
            turbulence_index=0.18,
            obstacle_clearance_m=145.0,
            instant_crosswind_kt=9.0,
            telemetry_utc=1733580980,
            maintenance_windows=(MaintenanceWindow(start_utc=1733580700, end_utc=1733581000, reason="done"),),
        )
        slots = [
            ScatteredPadSlot(0, "PAD-START-EXCL", "turf", 0.90, 0.80, -1.8, "h1"),
            ScatteredPadSlot(1, "PAD-END-OPEN", "packed_sand", 0.85, 0.75, -1.6, "h1"),
        ]
        outcome = self.svc.rerank_slots(
            slots,
            {"PAD-START-EXCL": cand_start, "PAD-END-OPEN": cand_end},
            self.profile,
            self.policy,
            "h1",
        )
        self.assertEqual([p.pad_id for p in outcome.ranked_pads], ["PAD-END-OPEN"])
        self.assertEqual([e.pad_id for e in outcome.excluded_pads], ["PAD-START-EXCL"])

    def test_excludes_exceeding_crosswind_shear_window_only_above_limit(self) -> None:
        cand_over = LandingPadCandidate(
            pad_id="PAD-CW-OVER",
            surface_type="gravel_pad",
            base_suitability=0.90,
            surface_gust_shear_kt=5.0,
            turbulence_index=0.20,
            obstacle_clearance_m=140.0,
            instant_crosswind_kt=10.0,
            telemetry_utc=1733580950,
            crosswind_windows=(CrosswindWindow(start_utc=1733580900, end_utc=1733581200, peak_crosswind_kt=17.5),),
        )
        cand_safe = LandingPadCandidate(
            pad_id="PAD-CW-SAFE",
            surface_type="pea_gravel",
            base_suitability=0.86,
            surface_gust_shear_kt=4.2,
            turbulence_index=0.16,
            obstacle_clearance_m=140.0,
            instant_crosswind_kt=10.0,
            telemetry_utc=1733580950,
            crosswind_windows=(CrosswindWindow(start_utc=1733580900, end_utc=1733581200, peak_crosswind_kt=14.5),),
        )
        slots = [
            ScatteredPadSlot(0, "PAD-CW-OVER", "gravel_pad", 0.88, 0.76, -1.7, "h1"),
            ScatteredPadSlot(1, "PAD-CW-SAFE", "pea_gravel", 0.84, 0.72, -1.5, "h1"),
        ]
        outcome = self.svc.rerank_slots(
            slots,
            {"PAD-CW-OVER": cand_over, "PAD-CW-SAFE": cand_safe},
            self.profile,
            self.policy,
            "h1",
        )
        self.assertEqual([p.pad_id for p in outcome.ranked_pads], ["PAD-CW-SAFE"])
        self.assertEqual(outcome.excluded_pads[0].reason, "crosswind_shear_window_exceeded")

    def test_freshness_decay_halves_at_half_life(self) -> None:
        decay_0, age_0 = self.svc.compute_freshness_decay(
            target_landing_utc=1733581000, telemetry_utc=1733581000, half_life_sec=300.0
        )
        decay_half, age_half = self.svc.compute_freshness_decay(
            target_landing_utc=1733581000, telemetry_utc=1733580700, half_life_sec=300.0
        )
        self.assertEqual(age_0, 0)
        self.assertEqual(age_half, 300)
        self.assertAlmostEqual(decay_0, 1.0, places=9)
        self.assertAlmostEqual(decay_half, 0.5, places=9)

    def test_cache_invalidation_clears_compiled_decay_policy(self) -> None:
        _, hit1 = self.svc.compile_policy(self.policy, "hash-dec-1")
        _, hit2 = self.svc.compile_policy(self.policy, "hash-dec-1")
        self.assertFalse(hit1)
        self.assertTrue(hit2)
        cleared = self.svc.invalidate_cache("hash-dec-2", reason="rollback")
        self.assertEqual(cleared, 1)
        _, hit3 = self.svc.compile_policy(self.policy, "hash-dec-1")
        self.assertFalse(hit3)

    def test_rejects_inverted_window_and_invalid_half_life(self) -> None:
        with self.assertRaises(WindconeRerankError):
            is_in_half_open_window(1000, 1200, 1100)
        with self.assertRaises(WindconeRerankError):
            self.svc.compute_freshness_decay(
                target_landing_utc=1000, telemetry_utc=900, half_life_sec=0.0
            )
