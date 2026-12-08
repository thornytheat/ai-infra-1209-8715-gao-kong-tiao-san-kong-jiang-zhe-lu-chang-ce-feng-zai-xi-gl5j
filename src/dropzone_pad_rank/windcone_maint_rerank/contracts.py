"""Contracts for half-open crosswind/maintenance filtering and freshness decay reranking."""

from __future__ import annotations

from dataclasses import dataclass


class WindconeRerankError(ValueError):
    """Raised on invalid freshness decay parameters or malformed time windows."""


@dataclass(frozen=True)
class CompiledDecayPolicy:
    """Cached telemetry freshness decay configuration keyed by policy config_hash."""

    config_hash: str
    half_life_sec: float
    freshness_weight: float
    top_k: int


@dataclass(frozen=True)
class ExcludedPadRecord:
    """Audit record for a pad rejected due to maintenance or crosswind constraints."""

    pad_id: str
    surface_type: str
    reason: str
    window_start_utc: int | None = None
    window_end_utc: int | None = None
    observed_crosswind_kt: float | None = None


@dataclass(frozen=True)
class RerankedPadEntry:
    """Final compliant landing pad entry after half-open window filtering and freshness decay."""

    rank: int
    pad_id: str
    surface_type: str
    final_score: float
    affinity_score: float
    freshness_decay: float
    age_sec: int
    diversity_relaxed: bool
    config_hash: str


@dataclass(frozen=True)
class RerankOutcome:
    """Complete output of crosswind/maintenance filtering and freshness reranking."""

    config_hash: str
    target_landing_utc: int
    cache_hit: bool
    ranked_pads: tuple[RerankedPadEntry, ...]
    excluded_pads: tuple[ExcludedPadRecord, ...]
