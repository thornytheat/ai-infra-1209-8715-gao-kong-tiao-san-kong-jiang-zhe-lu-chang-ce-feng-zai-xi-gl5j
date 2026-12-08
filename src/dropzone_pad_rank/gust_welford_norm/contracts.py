"""Contracts for Welford online telemetry statistics and standardized pad features."""

from __future__ import annotations

from dataclasses import dataclass


class GustWelfordError(ValueError):
    """Raised on invalid telemetry arrays or non-finite scalar observations."""


@dataclass(frozen=True)
class FeatureDistributionStats:
    """Single-pass Welford summary statistics for one telemetry channel."""

    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std: float
    minimum: float
    maximum: float
    zero_variance: bool


@dataclass(frozen=True)
class StandardizedPadFeatures:
    """Z-score standardized telemetry vector for a single candidate landing pad."""

    pad_id: str
    shear_z: float
    turbulence_z: float
    clearance_z: float
    zero_variance_features: tuple[str, ...] = ()
    raw_shear_kt: float = 0.0
    raw_turbulence_index: float = 0.0
    raw_clearance_m: float = 0.0


@dataclass(frozen=True)
class WelfordTelemetryBatch:
    """Combined distribution statistics and standardized features across all pads."""

    shear_stats: FeatureDistributionStats
    turbulence_stats: FeatureDistributionStats
    clearance_stats: FeatureDistributionStats
    standardized_pads: tuple[StandardizedPadFeatures, ...]
    ddof: int
    epsilon: float
