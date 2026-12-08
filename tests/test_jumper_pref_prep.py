"""Unit tests for jumper_pref_prep sortie sanitization and canopy license envelopes."""

from __future__ import annotations

import math
import unittest

from dropzone_pad_rank.jumper_pref_prep.contracts import JumperPrepError
from dropzone_pad_rank.jumper_pref_prep.service import JumperPrefPrepService


class TestJumperPrefPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = JumperPrefPrepService()

    def test_wing_loading_and_license_tier_cap(self) -> None:
        profile = self.svc.prepare_jumper_profile(
            {
                "callsign": "EAGLE-01",
                "license_tier": "B",
                "exit_weight_lb": 195.0,
                "canopy_area_sqft": 170.0,
                "requested_crosswind_limit_kt": 20.0,
                "target_landing_utc": 1733580100,
            }
        )
        self.assertEqual(profile.license_tier, "B")
        self.assertAlmostEqual(profile.wing_loading_lb_sqft, 195.0 / 170.0, places=5)
        self.assertEqual(profile.crosswind_limit_kt, 15.0)

    def test_sanitizes_bom_zero_width_fullwidth_and_emoji(self) -> None:
        profile = self.svc.prepare_jumper_profile(
            {
                "callsign": "\ufeff\u200bＳＫＹ－０９🪂",
                "license_tier": "ｃ",
                "exit_weight_lb": 180.0,
                "canopy_area_sqft": 150.0,
                "requested_crosswind_limit_kt": 14.0,
                "target_landing_utc": 1733580200,
            }
        )
        self.assertEqual(profile.callsign, "SKY-09")
        self.assertEqual(profile.license_tier, "C")
        self.assertIn("stripped_bom", profile.sanitized_flags)
        self.assertIn("stripped_zero_width", profile.sanitized_flags)
        self.assertIn("nfkc_folded", profile.sanitized_flags)

    def test_parses_iso8601_utc_timestamp(self) -> None:
        ts = self.svc.parse_utc_seconds("2026-12-07T14:00:00Z")
        self.assertEqual(ts, 1796652000)

    def test_rejects_invalid_canopy_area_and_tier(self) -> None:
        with self.assertRaises(JumperPrepError):
            self.svc.prepare_jumper_profile(
                {
                    "callsign": "BAD-01",
                    "license_tier": "A",
                    "exit_weight_lb": 180.0,
                    "canopy_area_sqft": 0.0,
                    "target_landing_utc": 1733580000,
                }
            )
        with self.assertRaises(JumperPrepError):
            self.svc.prepare_jumper_profile(
                {
                    "callsign": "BAD-02",
                    "license_tier": "Z",
                    "exit_weight_lb": 180.0,
                    "canopy_area_sqft": 190.0,
                    "target_landing_utc": 1733580000,
                }
            )

    def test_rejects_non_finite_telemetry_values(self) -> None:
        with self.assertRaises(JumperPrepError):
            self.svc.prepare_candidate(
                {
                    "pad_id": "PAD-NAN",
                    "surface_type": "turf",
                    "surface_gust_shear_kt": math.nan,
                    "turbulence_index": 0.2,
                    "obstacle_clearance_m": 150.0,
                    "telemetry_utc": 1733580000,
                }
            )

    def test_lenient_sortie_drops_corrupt_candidate_and_keeps_valid(self) -> None:
        ctx = self.svc.prepare_sortie(
            {
                "sortie_id": "S-100",
                "jumper": {
                    "callsign": "HAWK-1",
                    "license_tier": "D",
                    "exit_weight_lb": 200.0,
                    "canopy_area_sqft": 120.0,
                    "target_landing_utc": 1733580000,
                },
                "candidates": [
                    {
                        "pad_id": "PAD-GOOD",
                        "surface_type": "Ｔｕｒｆ",
                        "surface_gust_shear_kt": 4.0,
                        "turbulence_index": 0.2,
                        "obstacle_clearance_m": 140.0,
                        "telemetry_utc": 1733579900,
                    },
                    {
                        "pad_id": "PAD-BAD-SURFACE",
                        "surface_type": "concrete_runway",
                        "surface_gust_shear_kt": 4.0,
                        "turbulence_index": 0.2,
                        "obstacle_clearance_m": 140.0,
                        "telemetry_utc": 1733579900,
                    },
                ],
            }
        )
        self.assertEqual(len(ctx.candidates), 1)
        self.assertEqual(ctx.candidates[0].surface_type, "turf")
        self.assertEqual(len(ctx.dropped_candidates), 1)
