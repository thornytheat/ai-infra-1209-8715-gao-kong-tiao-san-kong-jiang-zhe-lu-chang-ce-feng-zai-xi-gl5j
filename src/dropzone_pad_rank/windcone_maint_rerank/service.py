"""Half-open [start_utc, end_utc) windcone/crosswind gate and freshness decay reranker."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ..jumper_pref_prep.contracts import JumperDispatchProfile, LandingPadCandidate
from ..turf_div_mix.contracts import ScatteredPadSlot
from .contracts import (
    CompiledDecayPolicy,
    ExcludedPadRecord,
    RerankedPadEntry,
    RerankOutcome,
    WindconeRerankError,
)


def is_in_half_open_window(target_utc: int, start_utc: int, end_utc: int) -> bool:
    """Returns True iff target_utc falls inside the half-open interval [start_utc, end_utc)."""
    if end_utc < start_utc:
        raise WindconeRerankError(f"Invalid interval [{start_utc}, {end_utc}): end < start")
    return start_utc <= target_utc < end_utc


_SHARED_DECAY_CACHE: dict[str, CompiledDecayPolicy] = {}
_DECAY_INVALIDATION_LOG: list[dict[str, str]] = []


def invalidate_cache(new_config_hash: str, reason: str = "policy_updated") -> int:
    """Clears cached freshness-decay policy parameters on config_hash invalidation."""
    cleared = len(_SHARED_DECAY_CACHE)
    _SHARED_DECAY_CACHE.clear()
    _DECAY_INVALIDATION_LOG.append({"new_config_hash": str(new_config_hash), "reason": str(reason)})
    return cleared


class WindconeMaintRerankService:
    """Filters half-open maintenance/crosswind windows and applies freshness decay."""

    def __init__(self, *, cache_store: dict[str, CompiledDecayPolicy] | None = None) -> None:
        self._cache = _SHARED_DECAY_CACHE if cache_store is None else cache_store
        self.invalidation_events: list[dict[str, str]] = (
            _DECAY_INVALIDATION_LOG if cache_store is None else []
        )

    def invalidate_cache(self, new_config_hash: str, reason: str = "policy_updated") -> int:
        cleared = len(self._cache)
        self._cache.clear()
        self.invalidation_events.append({"new_config_hash": str(new_config_hash), "reason": str(reason)})
        return cleared

    def compile_policy(
        self, policy_payload: Mapping[str, Any], config_hash: str
    ) -> tuple[CompiledDecayPolicy, bool]:
        if config_hash in self._cache:
            return self._cache[config_hash], True
        half_life = float(policy_payload.get("freshness_half_life_sec", 300.0))
        if half_life <= 0.0 or not math.isfinite(half_life):
            raise WindconeRerankError(f"freshness_half_life_sec must be positive finite, got {half_life}")
        freshness_weight = float(policy_payload.get("freshness_weight", 0.35))
        if not math.isfinite(freshness_weight) or freshness_weight < 0.0:
            raise WindconeRerankError(f"freshness_weight must be >= 0 finite, got {freshness_weight}")
        top_k = int(policy_payload.get("top_k", 6))
        if top_k < 1:
            raise WindconeRerankError(f"top_k must be >= 1, got {top_k}")
        compiled = CompiledDecayPolicy(
            config_hash=config_hash,
            half_life_sec=half_life,
            freshness_weight=freshness_weight,
            top_k=top_k,
        )
        self._cache[config_hash] = compiled
        return compiled, False

    def check_pad_clearance(
        self,
        candidate: LandingPadCandidate,
        profile: JumperDispatchProfile,
    ) -> ExcludedPadRecord | None:
        """Checks half-open maintenance/crosswind windows and static clearance limits."""
        target_utc = profile.target_landing_utc
        for m_win in candidate.maintenance_windows:
            if is_in_half_open_window(target_utc, m_win.start_utc, m_win.end_utc):
                return ExcludedPadRecord(
                    pad_id=candidate.pad_id,
                    surface_type=candidate.surface_type,
                    reason=f"windcone_maintenance:{m_win.reason}",
                    window_start_utc=m_win.start_utc,
                    window_end_utc=m_win.end_utc,
                )
        for cw_win in candidate.crosswind_windows:
            if (
                is_in_half_open_window(target_utc, cw_win.start_utc, cw_win.end_utc)
                and cw_win.peak_crosswind_kt > profile.crosswind_limit_kt
            ):
                return ExcludedPadRecord(
                    pad_id=candidate.pad_id,
                    surface_type=candidate.surface_type,
                    reason="crosswind_shear_window_exceeded",
                    window_start_utc=cw_win.start_utc,
                    window_end_utc=cw_win.end_utc,
                    observed_crosswind_kt=cw_win.peak_crosswind_kt,
                )
        if candidate.instant_crosswind_kt > profile.crosswind_limit_kt:
            return ExcludedPadRecord(
                pad_id=candidate.pad_id,
                surface_type=candidate.surface_type,
                reason="instant_crosswind_exceeded",
                observed_crosswind_kt=candidate.instant_crosswind_kt,
            )
        if candidate.obstacle_clearance_m < profile.min_clearance_m:
            return ExcludedPadRecord(
                pad_id=candidate.pad_id,
                surface_type=candidate.surface_type,
                reason="obstacle_clearance_below_license_min",
            )
        return None

    def compute_freshness_decay(
        self,
        *,
        target_landing_utc: int,
        telemetry_utc: int,
        half_life_sec: float,
    ) -> tuple[float, int]:
        if half_life_sec <= 0.0 or not math.isfinite(half_life_sec):
            raise WindconeRerankError(f"Invalid half_life_sec: {half_life_sec}")
        age_sec = max(0, int(target_landing_utc) - int(telemetry_utc))
        decay = math.exp(-math.log(2.0) * (age_sec / half_life_sec))
        return decay, age_sec

    def rerank_slots(
        self,
        slots: Sequence[ScatteredPadSlot],
        candidates_by_id: Mapping[str, LandingPadCandidate],
        profile: JumperDispatchProfile,
        policy_payload: Mapping[str, Any],
        config_hash: str,
        *,
        top_k_override: int | None = None,
    ) -> RerankOutcome:
        """Excludes violating pads and reranks survivors with telemetry freshness decay."""
        compiled, cache_hit = self.compile_policy(policy_payload, config_hash)
        top_k = compiled.top_k if top_k_override is None else int(top_k_override)
        if top_k < 1:
            raise WindconeRerankError(f"top_k_override must be >= 1, got {top_k}")

        survivors: list[tuple[float, int, RerankedPadEntry]] = []
        excluded: list[ExcludedPadRecord] = []

        for slot in slots:
            cand = candidates_by_id.get(slot.pad_id)
            if cand is None:
                raise WindconeRerankError(f"Missing LandingPadCandidate for slot pad_id='{slot.pad_id}'")
            violation = self.check_pad_clearance(cand, profile)
            if violation is not None:
                excluded.append(violation)
                continue
            decay, age_sec = self.compute_freshness_decay(
                target_landing_utc=profile.target_landing_utc,
                telemetry_utc=cand.telemetry_utc,
                half_life_sec=compiled.half_life_sec,
            )
            # Blend affinity, freshness decay, and gentle diversity-slot preservation bias
            diversity_bias = 0.03 * max(0, len(slots) - slot.slot_index) / max(1, len(slots))
            final_score = slot.affinity_score + compiled.freshness_weight * decay + diversity_bias
            entry = RerankedPadEntry(
                rank=0,
                pad_id=slot.pad_id,
                surface_type=slot.surface_type,
                final_score=round(final_score, 8),
                affinity_score=round(slot.affinity_score, 8),
                freshness_decay=round(decay, 8),
                age_sec=age_sec,
                diversity_relaxed=slot.diversity_relaxed,
                config_hash=config_hash,
            )
            survivors.append((final_score, slot.slot_index, entry))

        survivors.sort(key=lambda item: (-item[0], item[1], item[2].pad_id))
        ranked: list[RerankedPadEntry] = []
        for idx, (_, _, item) in enumerate(survivors[:top_k], start=1):
            ranked.append(
                RerankedPadEntry(
                    rank=idx,
                    pad_id=item.pad_id,
                    surface_type=item.surface_type,
                    final_score=item.final_score,
                    affinity_score=item.affinity_score,
                    freshness_decay=item.freshness_decay,
                    age_sec=item.age_sec,
                    diversity_relaxed=item.diversity_relaxed,
                    config_hash=item.config_hash,
                )
            )

        return RerankOutcome(
            config_hash=config_hash,
            target_landing_utc=profile.target_landing_utc,
            cache_hit=cache_hit,
            ranked_pads=tuple(ranked),
            excluded_pads=tuple(excluded),
        )
