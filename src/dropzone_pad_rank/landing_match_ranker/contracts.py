"""Contracts for calibrated dropzone pad suitability scoring and OOD gating."""

from __future__ import annotations

from dataclasses import dataclass

CLASS_LABELS: tuple[str, ...] = (
    "primary_cleared",
    "secondary_caution",
    "student_hold",
    "waveoff_divert",
)


class MatchRankerError(ValueError):
    """Raised when scoring inputs, logits, or calibration parameters are invalid."""


@dataclass(frozen=True)
class CompiledScoringWeights:
    """Cached scoring weights compiled from an active policy config_hash."""

    config_hash: str
    temperature: float
    energy_ood_threshold: float
    max_feature_radius: float
    min_calibrated_confidence: float
    w_shear_z: float
    w_turbulence_z: float
    w_clearance_z: float
    w_wing_loading_margin: float
    w_base_suitability: float


@dataclass(frozen=True)
class CalibratedPadScore:
    """Batch-invariant per-candidate scoring output with OOD energy diagnostics."""

    pad_id: str
    surface_type: str
    raw_logits: tuple[float, ...]
    calibrated_probs: tuple[float, ...]
    primary_prob: float
    affinity_score: float
    free_energy: float
    feature_radius: float
    is_ood: bool
    ood_reason: str | None
    config_hash: str


@dataclass(frozen=True)
class RankedMatchBatch:
    """Scored candidate list split into in-distribution eligible pads and OOD rejections."""

    config_hash: str
    cache_hit: bool
    eligible_scores: tuple[CalibratedPadScore, ...]
    ood_rejected: tuple[CalibratedPadScore, ...]
