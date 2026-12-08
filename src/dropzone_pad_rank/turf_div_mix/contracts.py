"""Contracts for Hamilton surface-quota allocation and sliding-window pad scattering."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_SURFACE_WEIGHTS: dict[str, float] = {
    "turf": 0.40,
    "packed_sand": 0.25,
    "gravel_pad": 0.20,
    "pea_gravel": 0.15,
}


class TurfDivMixError(ValueError):
    """Raised when surface weights, slot counts, or window parameters are invalid."""


@dataclass(frozen=True)
class SurfaceQuotaPlan:
    """Exact conserved slot allocation across landing surface types."""

    total_slots: int
    quotas: dict[str, int]
    remainders: dict[str, str]


@dataclass(frozen=True)
class ScatteredPadSlot:
    """Single pad placement after surface diversity scatter."""

    slot_index: int
    pad_id: str
    surface_type: str
    affinity_score: float
    primary_prob: float
    free_energy: float
    config_hash: str
    diversity_relaxed: bool = False


@dataclass(frozen=True)
class DiverseMixResult:
    """Output slate and conservation diagnostics from surface diversity mixing."""

    quota_plan: SurfaceQuotaPlan
    effective_quotas: dict[str, int]
    slots: tuple[ScatteredPadSlot, ...]
    relaxed_positions: tuple[int, ...]
    window_size: int
    max_per_surface_in_window: int
