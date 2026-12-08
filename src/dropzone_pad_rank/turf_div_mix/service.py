"""Hamilton largest-remainder slot conservation and sliding-window surface scattering."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal, ROUND_DOWN
import math
from typing import Mapping, Sequence

from ..landing_match_ranker.contracts import CalibratedPadScore
from .contracts import (
    DEFAULT_SURFACE_WEIGHTS,
    DiverseMixResult,
    ScatteredPadSlot,
    SurfaceQuotaPlan,
    TurfDivMixError,
)


class TurfDivMixService:
    """Balances landing surface representation using Hamilton quotas and sliding windows."""

    def allocate_surface_quotas(
        self,
        total_slots: int,
        surface_weights: Mapping[str, float] | None = None,
    ) -> SurfaceQuotaPlan:
        """Allocates integer slots across surface types via Decimal largest-remainder conservation."""
        if isinstance(total_slots, bool) or total_slots < 0:
            raise TurfDivMixError(f"total_slots must be a non-negative integer, got {total_slots!r}")
        raw_weights = dict(surface_weights or DEFAULT_SURFACE_WEIGHTS)
        if not raw_weights:
            raise TurfDivMixError("surface_weights cannot be empty")

        dec_weights: dict[str, Decimal] = {}
        for surface, raw_w in raw_weights.items():
            w_float = float(raw_w)
            if not math.isfinite(w_float) or w_float < 0.0:
                raise TurfDivMixError(f"Invalid weight for surface '{surface}': {raw_w!r}")
            dec_weights[str(surface)] = Decimal(str(raw_w))

        weight_sum = sum(dec_weights.values(), Decimal("0"))
        if weight_sum <= Decimal("0"):
            raise TurfDivMixError("Sum of surface_weights must be positive")

        if total_slots == 0:
            return SurfaceQuotaPlan(
                total_slots=0,
                quotas={s: 0 for s in dec_weights},
                remainders={s: "0" for s in dec_weights},
            )

        quotas: dict[str, int] = {}
        remainders: dict[str, Decimal] = {}
        slots_dec = Decimal(total_slots)

        for surface, dec_w in dec_weights.items():
            exact = (slots_dec * dec_w) / weight_sum
            floored = int(exact.to_integral_value(rounding=ROUND_DOWN))
            quotas[surface] = floored
            remainders[surface] = exact - Decimal(floored)

        remaining = total_slots - sum(quotas.values())
        if remaining > 0:
            ranked_surfaces = sorted(
                dec_weights.keys(),
                key=lambda s: (-remainders[s], -dec_weights[s], s),
            )
            for idx in range(remaining):
                chosen = ranked_surfaces[idx % len(ranked_surfaces)]
                quotas[chosen] += 1

        return SurfaceQuotaPlan(
            total_slots=total_slots,
            quotas=quotas,
            remainders={s: format(r, "f") for s, r in remainders.items()},
        )

    def reconcile_quotas_with_supply(
        self,
        quota_plan: SurfaceQuotaPlan,
        supply_counts: Mapping[str, int],
        surface_weights: Mapping[str, float] | None = None,
    ) -> dict[str, int]:
        """Redistributes excess quota from supply-starved surfaces while conserving total target slots."""
        target_total = min(quota_plan.total_slots, sum(max(0, int(c)) for c in supply_counts.values()))
        weights = dict(surface_weights or DEFAULT_SURFACE_WEIGHTS)
        effective: dict[str, int] = {}
        for surface, q in quota_plan.quotas.items():
            effective[surface] = min(q, max(0, int(supply_counts.get(surface, 0))))
        for surface, cnt in supply_counts.items():
            effective.setdefault(surface, 0)

        deficit = target_total - sum(effective.values())
        while deficit > 0:
            headroom_surfaces = [
                s for s in effective
                if effective[s] < int(supply_counts.get(s, 0))
            ]
            if not headroom_surfaces:
                break
            headroom_surfaces.sort(
                key=lambda s: (-float(weights.get(s, 0.0)), effective[s], s)
            )
            for s in headroom_surfaces:
                if deficit <= 0:
                    break
                if effective[s] < int(supply_counts.get(s, 0)):
                    effective[s] += 1
                    deficit -= 1
        return effective

    def scatter_with_sliding_window(
        self,
        scored_candidates: Sequence[CalibratedPadScore],
        *,
        total_slots: int,
        surface_weights: Mapping[str, float] | None = None,
        window_size: int = 3,
        max_per_surface_in_window: int = 1,
    ) -> DiverseMixResult:
        """Reranks candidates to honor surface quotas and sliding-window surface diversity."""
        if window_size < 1:
            raise TurfDivMixError(f"window_size must be >= 1, got {window_size}")
        if max_per_surface_in_window < 1:
            raise TurfDivMixError(
                f"max_per_surface_in_window must be >= 1, got {max_per_surface_in_window}"
            )

        quota_plan = self.allocate_surface_quotas(total_slots, surface_weights=surface_weights)
        if not scored_candidates or total_slots == 0:
            return DiverseMixResult(
                quota_plan=quota_plan,
                effective_quotas={s: 0 for s in quota_plan.quotas},
                slots=(),
                relaxed_positions=(),
                window_size=window_size,
                max_per_surface_in_window=max_per_surface_in_window,
            )

        ordered_pool = sorted(
            scored_candidates,
            key=lambda item: (-item.affinity_score, item.pad_id),
        )
        supply_counts = Counter(item.surface_type for item in ordered_pool)
        effective_quotas = self.reconcile_quotas_with_supply(
            quota_plan, supply_counts, surface_weights=surface_weights
        )
        remaining_quota = dict(effective_quotas)
        available = list(ordered_pool)
        chosen: list[ScatteredPadSlot] = []
        relaxed_positions: list[int] = []

        target_len = min(total_slots, len(ordered_pool))
        trailing_span = max(0, window_size - 1)

        for pos in range(target_len):
            recent_surfaces = [slot.surface_type for slot in chosen[-trailing_span:]] if trailing_span > 0 else []
            recent_counts = Counter(recent_surfaces)

            # Tier 1: fits sliding-window cap AND remaining surface quota
            pick_idx = self._find_first_matching(
                available,
                lambda cand: (
                    remaining_quota.get(cand.surface_type, 0) > 0
                    and recent_counts[cand.surface_type] < max_per_surface_in_window
                ),
            )
            relaxed = False

            # Tier 2: fits sliding-window cap even if quota exhausted
            if pick_idx is None:
                pick_idx = self._find_first_matching(
                    available,
                    lambda cand: recent_counts[cand.surface_type] < max_per_surface_in_window,
                )

            # Tier 3: relax window constraint, prefer surface with lowest recent count and remaining quota
            if pick_idx is None:
                relaxed = True
                relaxed_positions.append(pos)
                pick_idx = min(
                    range(len(available)),
                    key=lambda idx: (
                        recent_counts[available[idx].surface_type],
                        0 if remaining_quota.get(available[idx].surface_type, 0) > 0 else 1,
                        -available[idx].affinity_score,
                        available[idx].pad_id,
                    ),
                )

            picked = available.pop(pick_idx)
            if remaining_quota.get(picked.surface_type, 0) > 0:
                remaining_quota[picked.surface_type] -= 1
            chosen.append(
                ScatteredPadSlot(
                    slot_index=pos,
                    pad_id=picked.pad_id,
                    surface_type=picked.surface_type,
                    affinity_score=picked.affinity_score,
                    primary_prob=picked.primary_prob,
                    free_energy=picked.free_energy,
                    config_hash=picked.config_hash,
                    diversity_relaxed=relaxed,
                )
            )

        return DiverseMixResult(
            quota_plan=quota_plan,
            effective_quotas=effective_quotas,
            slots=tuple(chosen),
            relaxed_positions=tuple(relaxed_positions),
            window_size=window_size,
            max_per_surface_in_window=max_per_surface_in_window,
        )

    def _find_first_matching(self, items: Sequence[CalibratedPadScore], predicate) -> int | None:
        for idx, item in enumerate(items):
            if predicate(item):
                return idx
        return None
