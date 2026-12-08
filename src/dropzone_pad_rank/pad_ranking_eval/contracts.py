"""Contracts for NDCG@k, surface entropy, quota deviation, and crosswind compliance."""

from __future__ import annotations

from dataclasses import dataclass


class PadEvalError(ValueError):
    """Raised when evaluation inputs or metric thresholds are invalid."""


@dataclass(frozen=True)
class EvalThresholds:
    """Quality and safety acceptance thresholds for a ranked landing pad slate."""

    min_ndcg_at_k: float = 0.70
    min_surface_entropy: float = 1.20
    min_compliance_rate: float = 1.0


@dataclass(frozen=True)
class WindowViolation:
    """Details of a ranked pad violating maintenance or crosswind constraints."""

    pad_id: str
    violation_type: str
    detail: str


@dataclass(frozen=True)
class EvalReport:
    """Comprehensive evaluation report for a ranked dropzone pad list."""

    k: int
    evaluated_count: int
    ndcg_at_k: float
    surface_entropy: float
    surface_evenness: float
    quota_l1_deviation: int
    crosswind_compliance_rate: float
    surface_counts: dict[str, int]
    violations: tuple[WindowViolation, ...]
    passed: bool
