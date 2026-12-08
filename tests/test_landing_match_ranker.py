"""Unit tests for landing_match_ranker LogSumExp stability, OOD gate, and batch invariance."""

from __future__ import annotations

import math
import unittest

from dropzone_pad_rank.gust_welford_norm.contracts import StandardizedPadFeatures
from dropzone_pad_rank.jumper_pref_prep.contracts import JumperDispatchProfile, LandingPadCandidate
from dropzone_pad_rank.landing_match_ranker.contracts import MatchRankerError
from dropzone_pad_rank.landing_match_ranker.service import (
    LandingMatchRankerService,
    free_energy_score,
    shifted_logsumexp,
    shifted_softmax,
)


class TestLandingMatchRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = LandingMatchRankerService(cache_store={})
        self.policy = {
            "temperature": 1.25,
            "energy_ood_threshold": 2.40,
            "max_feature_radius": 4.20,
            "min_calibrated_confidence": 0.22,
            "logit_weights": {
                "shear_z": -0.85,
                "turbulence_z": -0.95,
                "clearance_z": 0.75,
                "wing_loading_margin": 0.90,
                "base_suitability": 2.10,
            },
        }
        self.profile = JumperDispatchProfile(
            callsign="FALCON-07",
            license_tier="C",
            exit_weight_lb=195.0,
            canopy_area_sqft=150.0,
            wing_loading_lb_sqft=1.30,
            wing_loading_margin=0.25,
            crosswind_limit_kt=16.0,
            max_wing_loading_lb_sqft=1.55,
            min_clearance_m=75.0,
            target_landing_utc=1733580120,
        )

    def test_shifted_logsumexp_and_softmax_extreme_500_logits(self) -> None:
        logits = [500.0, 499.0, -500.0, -498.5]
        lse = shifted_logsumexp(logits)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, 500.0 + math.log(1.0 + math.exp(-1.0)), places=9)
        probs = shifted_softmax(logits, temperature=1.0)
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        self.assertGreater(probs[0], probs[1])
        self.assertEqual(probs[2], 0.0)

    def test_free_energy_ood_rejects_extreme_radial_and_high_energy_inputs(self) -> None:
        cand = LandingPadCandidate(
            pad_id="PAD-OOD",
            surface_type="turf",
            base_suitability=0.40,
            surface_gust_shear_kt=35.0,
            turbulence_index=0.95,
            obstacle_clearance_m=70.0,
            instant_crosswind_kt=24.0,
            telemetry_utc=1733580000,
        )
        std = StandardizedPadFeatures(
            pad_id="PAD-OOD",
            shear_z=5.5,
            turbulence_z=4.2,
            clearance_z=-2.1,
        )
        scored = self.svc.score_single(cand, std, self.profile, self.policy, "hash-v1")
        self.assertTrue(scored.is_ood)
        self.assertIsNotNone(scored.ood_reason)
        self.assertIn("feature_radius", scored.ood_reason or "")

    def test_batch_invariant_single_vs_batch_scoring(self) -> None:
        cand_a = LandingPadCandidate(
            pad_id="PAD-A",
            surface_type="turf",
            base_suitability=0.92,
            surface_gust_shear_kt=4.1,
            turbulence_index=0.18,
            obstacle_clearance_m=165.0,
            instant_crosswind_kt=8.5,
            telemetry_utc=1733580090,
        )
        cand_b = LandingPadCandidate(
            pad_id="PAD-B",
            surface_type="packed_sand",
            base_suitability=0.84,
            surface_gust_shear_kt=5.8,
            turbulence_index=0.27,
            obstacle_clearance_m=138.0,
            instant_crosswind_kt=11.0,
            telemetry_utc=1733580050,
        )
        std_map = {
            "PAD-A": StandardizedPadFeatures("PAD-A", -0.5, -0.4, 0.7),
            "PAD-B": StandardizedPadFeatures("PAD-B", 0.5, 0.4, -0.7),
        }
        single_a = self.svc.score_single(cand_a, std_map["PAD-A"], self.profile, self.policy, "hash-inv")
        batch = self.svc.score_batch([cand_a, cand_b], std_map, self.profile, self.policy, "hash-inv")
        batch_a = next(item for item in batch.eligible_scores if item.pad_id == "PAD-A")
        for x, y in zip(single_a.raw_logits, batch_a.raw_logits):
            self.assertAlmostEqual(x, y, places=12)
        self.assertAlmostEqual(single_a.affinity_score, batch_a.affinity_score, places=12)
        self.assertAlmostEqual(single_a.free_energy, batch_a.free_energy, places=12)

    def test_temperature_scaling_flattens_probabilities_and_keeps_finite_energy(self) -> None:
        logits = [3.0, 1.0, -1.0, -2.0]
        sharp = shifted_softmax(logits, temperature=0.5)
        smooth = shifted_softmax(logits, temperature=2.5)
        self.assertGreater(sharp[0], smooth[0])
        energy = free_energy_score([500.0, 498.0, -500.0, -500.0], temperature=1.5)
        self.assertTrue(math.isfinite(energy))

    def test_policy_cache_hit_and_invalidation(self) -> None:
        _, hit1 = self.svc.compile_policy(self.policy, "hash-cache-1")
        _, hit2 = self.svc.compile_policy(self.policy, "hash-cache-1")
        self.assertFalse(hit1)
        self.assertTrue(hit2)
        cleared = self.svc.invalidate_cache("hash-cache-2", reason="test_publish")
        self.assertEqual(cleared, 1)
        _, hit3 = self.svc.compile_policy(self.policy, "hash-cache-1")
        self.assertFalse(hit3)

    def test_rejects_invalid_temperature_and_empty_logits(self) -> None:
        with self.assertRaises(MatchRankerError):
            shifted_logsumexp([])
        with self.assertRaises(MatchRankerError):
            shifted_softmax([1.0, 2.0], temperature=0.0)
