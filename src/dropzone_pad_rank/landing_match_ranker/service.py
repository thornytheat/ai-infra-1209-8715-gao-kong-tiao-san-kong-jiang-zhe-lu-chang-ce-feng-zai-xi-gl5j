"""Numerically stable LogSumExp/Softmax, temperature calibration, and OOD energy gate."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ..gust_welford_norm.contracts import StandardizedPadFeatures
from ..jumper_pref_prep.contracts import JumperDispatchProfile, LandingPadCandidate
from .contracts import (
    CLASS_LABELS,
    CalibratedPadScore,
    CompiledScoringWeights,
    MatchRankerError,
    RankedMatchBatch,
)


def shifted_logsumexp(logits: Sequence[float]) -> float:
    """Computes log(sum(exp(x))) via max-shift to avoid overflow on extreme logits."""
    if not logits:
        raise MatchRankerError("Cannot compute LogSumExp on empty logit vector")
    vals = [float(v) for v in logits]
    for v in vals:
        if not math.isfinite(v):
            raise MatchRankerError(f"Non-finite logit encountered: {v!r}")
    max_logit = max(vals)
    sum_exp = sum(math.exp(v - max_logit) for v in vals)
    return max_logit + math.log(sum_exp)


def shifted_softmax(logits: Sequence[float], *, temperature: float = 1.0) -> tuple[float, ...]:
    """Computes temperature-calibrated softmax probabilities via shifted LogSumExp."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise MatchRankerError(f"Temperature must be positive finite, got {temperature}")
    scaled = [float(v) / temperature for v in logits]
    lse = shifted_logsumexp(scaled)
    probs = tuple(math.exp(v - lse) for v in scaled)
    return probs


def free_energy_score(logits: Sequence[float], *, temperature: float = 1.0) -> float:
    """Computes Helmholtz free energy E(x) = -T * logsumexp(logits / T)."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise MatchRankerError(f"Temperature must be positive finite, got {temperature}")
    scaled = [float(v) / temperature for v in logits]
    return -temperature * shifted_logsumexp(scaled)


_SHARED_COMPILED_CACHE: dict[str, CompiledScoringWeights] = {}
_INVALIDATION_LOG: list[dict[str, str]] = []


def invalidate_cache(new_config_hash: str, reason: str = "policy_updated") -> int:
    """Clears compiled scoring weights across cached policies on config_hash broadcast."""
    cleared = len(_SHARED_COMPILED_CACHE)
    _SHARED_COMPILED_CACHE.clear()
    _INVALIDATION_LOG.append({"new_config_hash": str(new_config_hash), "reason": str(reason)})
    return cleared


class LandingMatchRankerService:
    """Batch-invariant landing pad match scorer with compiled policy cache."""

    def __init__(self, *, cache_store: dict[str, CompiledScoringWeights] | None = None) -> None:
        self._cache = _SHARED_COMPILED_CACHE if cache_store is None else cache_store
        self.invalidation_events: list[dict[str, str]] = _INVALIDATION_LOG if cache_store is None else []

    def invalidate_cache(self, new_config_hash: str, reason: str = "policy_updated") -> int:
        cleared = len(self._cache)
        self._cache.clear()
        self.invalidation_events.append({"new_config_hash": str(new_config_hash), "reason": str(reason)})
        return cleared

    def compile_policy(self, policy_payload: Mapping[str, Any], config_hash: str) -> tuple[CompiledScoringWeights, bool]:
        if config_hash in self._cache:
            return self._cache[config_hash], True
        weights = policy_payload.get("logit_weights") or {}
        temperature = float(policy_payload.get("temperature", 1.25))
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise MatchRankerError(f"Invalid policy temperature: {temperature}")
        compiled = CompiledScoringWeights(
            config_hash=config_hash,
            temperature=temperature,
            energy_ood_threshold=float(policy_payload.get("energy_ood_threshold", 2.40)),
            max_feature_radius=float(policy_payload.get("max_feature_radius", 4.20)),
            min_calibrated_confidence=float(policy_payload.get("min_calibrated_confidence", 0.22)),
            w_shear_z=float(weights.get("shear_z", -0.85)),
            w_turbulence_z=float(weights.get("turbulence_z", -0.95)),
            w_clearance_z=float(weights.get("clearance_z", 0.75)),
            w_wing_loading_margin=float(weights.get("wing_loading_margin", 0.90)),
            w_base_suitability=float(weights.get("base_suitability", 2.10)),
        )
        self._cache[config_hash] = compiled
        return compiled, False

    def build_candidate_logits(
        self,
        candidate: LandingPadCandidate,
        std_features: StandardizedPadFeatures,
        profile: JumperDispatchProfile,
        weights: CompiledScoringWeights,
    ) -> tuple[float, ...]:
        """Constructs deterministic 4-class match logits solely from per-candidate features."""
        clearance_margin = (candidate.obstacle_clearance_m - profile.min_clearance_m) / 100.0
        crosswind_ratio = candidate.instant_crosswind_kt / max(profile.crosswind_limit_kt, 1e-6)
        primary_logit = (
            weights.w_base_suitability * candidate.base_suitability
            + weights.w_shear_z * std_features.shear_z
            + weights.w_turbulence_z * std_features.turbulence_z
            + weights.w_clearance_z * std_features.clearance_z
            + weights.w_wing_loading_margin * profile.wing_loading_margin
            + 0.45 * clearance_margin
            - 0.80 * crosswind_ratio
        )
        secondary_logit = (
            0.55 * primary_logit
            + 0.35 * (1.0 - abs(crosswind_ratio - 0.65))
            - 0.20 * abs(std_features.shear_z)
        )
        hold_logit = (
            -0.30 * primary_logit
            + 0.65 * max(0.0, std_features.shear_z)
            + 0.55 * max(0.0, std_features.turbulence_z)
            + 0.40 * max(0.0, crosswind_ratio - 0.75)
        )
        waveoff_logit = (
            -0.95 * primary_logit
            + 0.90 * max(0.0, -clearance_margin)
            + 1.15 * max(0.0, crosswind_ratio - 1.0)
            + 0.70 * max(0.0, -profile.wing_loading_margin)
        )
        return (primary_logit, secondary_logit, hold_logit, waveoff_logit)

    def evaluate_logits_ood(
        self,
        raw_logits: Sequence[float],
        feature_radius: float,
        weights: CompiledScoringWeights,
    ) -> tuple[tuple[float, ...], float, bool, str | None]:
        probs = shifted_softmax(raw_logits, temperature=weights.temperature)
        energy = free_energy_score(raw_logits, temperature=weights.temperature)
        max_prob = max(probs)
        reasons: list[str] = []
        if energy > weights.energy_ood_threshold:
            reasons.append(f"free_energy({energy:.4f}>{weights.energy_ood_threshold:.4f})")
        if feature_radius > weights.max_feature_radius:
            reasons.append(f"feature_radius({feature_radius:.4f}>{weights.max_feature_radius:.4f})")
        if max_prob < weights.min_calibrated_confidence:
            reasons.append(f"low_confidence({max_prob:.4f}<{weights.min_calibrated_confidence:.4f})")
        return probs, energy, bool(reasons), ";".join(reasons) if reasons else None

    def score_single(
        self,
        candidate: LandingPadCandidate,
        std_features: StandardizedPadFeatures,
        profile: JumperDispatchProfile,
        policy_payload: Mapping[str, Any],
        config_hash: str,
    ) -> CalibratedPadScore:
        """Scores one candidate in isolation with zero cross-candidate batch coupling."""
        weights, _ = self.compile_policy(policy_payload, config_hash)
        raw_logits = self.build_candidate_logits(candidate, std_features, profile, weights)
        feature_radius = math.sqrt(
            std_features.shear_z * std_features.shear_z
            + std_features.turbulence_z * std_features.turbulence_z
            + std_features.clearance_z * std_features.clearance_z
        )
        probs, energy, is_ood, ood_reason = self.evaluate_logits_ood(raw_logits, feature_radius, weights)
        primary_idx = CLASS_LABELS.index("primary_cleared")
        secondary_idx = CLASS_LABELS.index("secondary_caution")
        waveoff_idx = CLASS_LABELS.index("waveoff_divert")
        affinity = probs[primary_idx] + 0.35 * probs[secondary_idx] - 0.75 * probs[waveoff_idx]
        return CalibratedPadScore(
            pad_id=candidate.pad_id,
            surface_type=candidate.surface_type,
            raw_logits=raw_logits,
            calibrated_probs=probs,
            primary_prob=probs[primary_idx],
            affinity_score=affinity,
            free_energy=energy,
            feature_radius=feature_radius,
            is_ood=is_ood,
            ood_reason=ood_reason,
            config_hash=config_hash,
        )

    def score_batch(
        self,
        candidates: Sequence[LandingPadCandidate],
        std_features_by_pad: Mapping[str, StandardizedPadFeatures],
        profile: JumperDispatchProfile,
        policy_payload: Mapping[str, Any],
        config_hash: str,
    ) -> RankedMatchBatch:
        """Scores a batch by applying identical per-candidate arithmetic as score_single."""
        _, cache_hit = self.compile_policy(policy_payload, config_hash)
        eligible: list[CalibratedPadScore] = []
        ood_rejected: list[CalibratedPadScore] = []
        for cand in candidates:
            if cand.pad_id not in std_features_by_pad:
                raise MatchRankerError(f"Missing standardized features for pad '{cand.pad_id}'")
            scored = self.score_single(
                cand,
                std_features_by_pad[cand.pad_id],
                profile,
                policy_payload,
                config_hash,
            )
            if scored.is_ood:
                ood_rejected.append(scored)
            else:
                eligible.append(scored)
        eligible.sort(key=lambda item: (-item.affinity_score, item.pad_id))
        return RankedMatchBatch(
            config_hash=config_hash,
            cache_hit=cache_hit,
            eligible_scores=tuple(eligible),
            ood_rejected=tuple(ood_rejected),
        )
