"""Unit tests for pad_ranking_eval NDCG@k, surface entropy, and window compliance."""

from __future__ import annotations

import math
import unittest

from dropzone_pad_rank.jumper_pref_prep.contracts import (
    CrosswindWindow,
    LandingPadCandidate,
    MaintenanceWindow,
)
from dropzone_pad_rank.pad_ranking_eval.contracts import EvalThresholds, PadEvalError
from dropzone_pad_rank.pad_ranking_eval.service import PadRankingEvalService
from dropzone_pad_rank.windcone_maint_rerank.contracts import RerankedPadEntry


class TestPadRankingEval(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PadRankingEvalService()

    def test_ndcg_at_k_equals_one_for_ideal_order(self) -> None:
        grades = {"P1": 3, "P2": 2, "P3": 1, "P4": 0}
        score = self.svc.ndcg_at_k(["P1", "P2", "P3", "P4"], grades, k=4)
        self.assertAlmostEqual(score, 1.0, places=9)
        zero_score = self.svc.ndcg_at_k(["P4"], {"P4": 0}, k=1)
        self.assertEqual(zero_score, 0.0)

    def test_surface_entropy_maximal_for_uniform_four_surfaces(self) -> None:
        entropy, evenness = self.svc.surface_entropy(
            ["turf", "packed_sand", "gravel_pad", "pea_gravel"]
        )
        self.assertAlmostEqual(entropy, 2.0, places=9)
        self.assertAlmostEqual(evenness, 1.0, places=9)

    def test_quota_l1_deviation_measures_surface_mismatch(self) -> None:
        dev_exact = self.svc.quota_l1_deviation(
            ["turf", "turf", "packed_sand"],
            {"turf": 2, "packed_sand": 1},
        )
        dev_skewed = self.svc.quota_l1_deviation(
            ["turf", "turf", "turf"],
            {"turf": 2, "packed_sand": 1},
        )
        self.assertEqual(dev_exact, 0)
        self.assertEqual(dev_skewed, 2)

    def test_crosswind_compliance_flags_half_open_maintenance_violation(self) -> None:
        cands = {
            "P-MAINT": LandingPadCandidate(
                pad_id="P-MAINT",
                surface_type="turf",
                base_suitability=0.9,
                surface_gust_shear_kt=4.0,
                turbulence_index=0.15,
                obstacle_clearance_m=150.0,
                instant_crosswind_kt=9.0,
                telemetry_utc=1733580000,
                maintenance_windows=(MaintenanceWindow(1733580100, 1733580400, "beacon"),),
            ),
            "P-OK": LandingPadCandidate(
                pad_id="P-OK",
                surface_type="packed_sand",
                base_suitability=0.85,
                surface_gust_shear_kt=4.5,
                turbulence_index=0.18,
                obstacle_clearance_m=150.0,
                instant_crosswind_kt=9.0,
                telemetry_utc=1733580000,
                crosswind_windows=(CrosswindWindow(1733579800, 1733580100, 20.0),),
            ),
        }
        rate, violations = self.svc.check_crosswind_compliance(
            ["P-MAINT", "P-OK"],
            cands,
            target_landing_utc=1733580100,
            crosswind_limit_kt=15.0,
        )
        self.assertAlmostEqual(rate, 0.5, places=6)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].pad_id, "P-MAINT")

    def test_evaluate_slate_combines_all_gates(self) -> None:
        cands = {
            "P1": LandingPadCandidate("P1", "turf", 0.9, 4.0, 0.1, 160.0, 8.0, 1733580000),
            "P2": LandingPadCandidate("P2", "packed_sand", 0.85, 4.5, 0.2, 150.0, 9.0, 1733580000),
            "P3": LandingPadCandidate("P3", "pea_gravel", 0.82, 4.2, 0.18, 155.0, 8.5, 1733580000),
        }
        entries = [
            RerankedPadEntry(1, "P1", "turf", 1.2, 0.9, 0.95, 10, False, "h1"),
            RerankedPadEntry(2, "P2", "packed_sand", 1.1, 0.85, 0.92, 20, False, "h1"),
            RerankedPadEntry(3, "P3", "pea_gravel", 1.0, 0.80, 0.90, 30, False, "h1"),
        ]
        report = self.svc.evaluate_slate(
            entries,
            cands,
            relevance_grades={"P1": 3, "P2": 2, "P3": 1},
            target_quotas={"turf": 1, "packed_sand": 1, "pea_gravel": 1},
            target_landing_utc=1733580050,
            crosswind_limit_kt=15.0,
            k=3,
            thresholds=EvalThresholds(min_ndcg_at_k=0.9, min_surface_entropy=1.5, min_compliance_rate=1.0),
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.quota_l1_deviation, 0)
        self.assertGreater(report.surface_entropy, math.log2(2.9))

    def test_rejects_invalid_k_and_negative_relevance(self) -> None:
        with self.assertRaises(PadEvalError):
            self.svc.ndcg_at_k(["P1"], {"P1": 1}, k=0)
        with self.assertRaises(PadEvalError):
            self.svc.compute_dcg([-1.0], k=1)
