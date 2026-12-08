"""Unit tests for gust_welford_norm single-pass Welford standardization."""

from __future__ import annotations

import math
import unittest

from dropzone_pad_rank.gust_welford_norm.contracts import GustWelfordError
from dropzone_pad_rank.gust_welford_norm.service import GustWelfordNormService, WelfordAccumulator


class TestGustWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = GustWelfordNormService(ddof=0)

    def test_offset_cancellation_immunity_at_1e5(self) -> None:
        acc = WelfordAccumulator("surface_gust_shear_kt")
        offsets = [100000.0 + 1.0, 100000.0 + 2.0, 100000.0 + 3.0, 100000.0 + 4.0]
        acc.update_many(offsets)
        stats = acc.snapshot(ddof=0)
        self.assertAlmostEqual(stats.mean, 100002.5, places=9)
        self.assertAlmostEqual(stats.variance, 1.25, places=9)
        self.assertAlmostEqual(stats.std, math.sqrt(1.25), places=9)
        self.assertFalse(stats.zero_variance)

    def test_zero_variance_slice_returns_safe_zero_zscore(self) -> None:
        candidates = [
            {
                "pad_id": "P1",
                "surface_gust_shear_kt": 5.0,
                "turbulence_index": 0.25,
                "obstacle_clearance_m": 160.0,
            },
            {
                "pad_id": "P2",
                "surface_gust_shear_kt": 5.0,
                "turbulence_index": 0.25,
                "obstacle_clearance_m": 160.0,
            },
        ]
        batch = self.svc.fit_and_transform(candidates)
        self.assertTrue(batch.shear_stats.zero_variance)
        for item in batch.standardized_pads:
            self.assertEqual(item.shear_z, 0.0)
            self.assertEqual(item.turbulence_z, 0.0)
            self.assertEqual(item.clearance_z, 0.0)
            self.assertEqual(
                set(item.zero_variance_features),
                {"surface_gust_shear_kt", "turbulence_index", "obstacle_clearance_m"},
            )

    def test_single_candidate_does_not_divide_by_zero(self) -> None:
        batch = self.svc.fit_and_transform(
            [
                {
                    "pad_id": "SOLO",
                    "surface_gust_shear_kt": 4.5,
                    "turbulence_index": 0.19,
                    "obstacle_clearance_m": 150.0,
                }
            ]
        )
        self.assertTrue(batch.shear_stats.zero_variance)
        self.assertEqual(batch.standardized_pads[0].shear_z, 0.0)

    def test_parallel_welford_merge_matches_single_pass(self) -> None:
        vals = [3.1, 4.7, 5.2, 6.8, 7.9, 8.4]
        full = WelfordAccumulator("surface_gust_shear_kt")
        full.update_many(vals)

        left = WelfordAccumulator("surface_gust_shear_kt")
        left.update_many(vals[:3])
        right = WelfordAccumulator("surface_gust_shear_kt")
        right.update_many(vals[3:])
        merged = left.merge(right)

        self.assertAlmostEqual(merged.mean, full.mean, places=10)
        self.assertAlmostEqual(merged.variance(ddof=1), full.variance(ddof=1), places=10)

    def test_rejects_non_finite_and_empty_inputs(self) -> None:
        with self.assertRaises(GustWelfordError):
            self.svc.fit_and_transform([])
        with self.assertRaises(GustWelfordError):
            self.svc.fit_and_transform(
                [
                    {
                        "pad_id": "INF",
                        "surface_gust_shear_kt": math.inf,
                        "turbulence_index": 0.2,
                        "obstacle_clearance_m": 100.0,
                    }
                ]
            )

    def test_standardized_batch_preserves_zero_mean_unit_std(self) -> None:
        candidates = [
            {"pad_id": "A", "surface_gust_shear_kt": 2.0, "turbulence_index": 0.1, "obstacle_clearance_m": 120.0},
            {"pad_id": "B", "surface_gust_shear_kt": 4.0, "turbulence_index": 0.2, "obstacle_clearance_m": 140.0},
            {"pad_id": "C", "surface_gust_shear_kt": 6.0, "turbulence_index": 0.3, "obstacle_clearance_m": 160.0},
        ]
        batch = self.svc.fit_and_transform(candidates)
        mean_z = sum(p.shear_z for p in batch.standardized_pads) / len(batch.standardized_pads)
        self.assertAlmostEqual(mean_z, 0.0, places=10)
        self.assertAlmostEqual(batch.standardized_pads[0].shear_z, -batch.standardized_pads[2].shear_z, places=10)
