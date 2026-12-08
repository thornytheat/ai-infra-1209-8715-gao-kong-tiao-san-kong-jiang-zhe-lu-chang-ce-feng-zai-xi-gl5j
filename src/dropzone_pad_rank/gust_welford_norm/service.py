"""Single-pass Welford variance engine immune to large offsets and zero-variance slices."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from .contracts import (
    FeatureDistributionStats,
    GustWelfordError,
    StandardizedPadFeatures,
    WelfordTelemetryBatch,
)

DEFAULT_VARIANCE_EPSILON = 1e-12


class WelfordAccumulator:
    """Online numerically stable mean and M2 variance accumulator."""

    def __init__(self, feature_name: str, *, epsilon: float = DEFAULT_VARIANCE_EPSILON) -> None:
        if epsilon <= 0.0 or not math.isfinite(epsilon):
            raise GustWelfordError(f"epsilon must be positive finite, got {epsilon}")
        self.feature_name = feature_name
        self.epsilon = epsilon
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf

    def update(self, value: float) -> None:
        x = float(value)
        if not math.isfinite(x):
            raise GustWelfordError(f"Non-finite observation for '{self.feature_name}': {value!r}")
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2
        if x < self.minimum:
            self.minimum = x
        if x > self.maximum:
            self.maximum = x

    def update_many(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(val)

    def merge(self, other: WelfordAccumulator) -> WelfordAccumulator:
        """Combines two independent Welford accumulators using Chan's parallel formula."""
        if self.feature_name != other.feature_name:
            raise GustWelfordError(
                f"Cannot merge distinct channels '{self.feature_name}' and '{other.feature_name}'"
            )
        merged = WelfordAccumulator(self.feature_name, epsilon=min(self.epsilon, other.epsilon))
        if self.count == 0 and other.count == 0:
            return merged
        if self.count == 0:
            merged.count = other.count
            merged.mean = other.mean
            merged.m2 = other.m2
            merged.minimum = other.minimum
            merged.maximum = other.maximum
            return merged
        if other.count == 0:
            merged.count = self.count
            merged.mean = self.mean
            merged.m2 = self.m2
            merged.minimum = self.minimum
            merged.maximum = self.maximum
            return merged
        total = self.count + other.count
        delta = other.mean - self.mean
        merged.count = total
        merged.mean = self.mean + delta * (other.count / total)
        merged.m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        merged.minimum = min(self.minimum, other.minimum)
        merged.maximum = max(self.maximum, other.maximum)
        return merged

    def variance(self, *, ddof: int = 0) -> float:
        if ddof < 0:
            raise GustWelfordError(f"ddof must be >= 0, got {ddof}")
        if self.count == 0 or self.count <= ddof:
            return 0.0
        raw_var = self.m2 / (self.count - ddof)
        return 0.0 if raw_var < 0.0 else raw_var

    def std(self, *, ddof: int = 0) -> float:
        return math.sqrt(self.variance(ddof=ddof))

    def snapshot(self, *, ddof: int = 0) -> FeatureDistributionStats:
        var = self.variance(ddof=ddof)
        std_val = math.sqrt(var)
        is_zero = self.count < 2 or std_val <= self.epsilon
        return FeatureDistributionStats(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean if self.count > 0 else 0.0,
            m2=self.m2,
            variance=var,
            std=std_val,
            minimum=self.minimum if self.count > 0 else 0.0,
            maximum=self.maximum if self.count > 0 else 0.0,
            zero_variance=is_zero,
        )

    def standardize_value(self, value: float, *, ddof: int = 0) -> tuple[float, bool]:
        x = float(value)
        if not math.isfinite(x):
            raise GustWelfordError(f"Cannot standardize non-finite value for '{self.feature_name}': {value!r}")
        stats = self.snapshot(ddof=ddof)
        if stats.zero_variance:
            return 0.0, True
        return (x - stats.mean) / stats.std, False


class GustWelfordNormService:
    """Computes Welford standardization across gust shear, turbulence, and clearance channels."""

    def __init__(self, *, ddof: int = 0, epsilon: float = DEFAULT_VARIANCE_EPSILON) -> None:
        if ddof < 0:
            raise GustWelfordError(f"ddof must be non-negative, got {ddof}")
        if epsilon <= 0.0 or not math.isfinite(epsilon):
            raise GustWelfordError(f"epsilon must be finite and positive, got {epsilon}")
        self.ddof = ddof
        self.epsilon = epsilon

    def _extract_value(self, item: object, attr: str) -> float:
        if isinstance(item, Mapping):
            val = item.get(attr)
        else:
            val = getattr(item, attr, None)
        if val is None:
            raise GustWelfordError(f"Candidate missing required telemetry field '{attr}'")
        num = float(val)
        if not math.isfinite(num):
            raise GustWelfordError(f"Non-finite telemetry value for '{attr}': {val!r}")
        return num

    def _extract_pad_id(self, item: object) -> str:
        if isinstance(item, Mapping):
            return str(item.get("pad_id", ""))
        return str(getattr(item, "pad_id", ""))

    def fit_accumulators(
        self, candidates: Sequence[object]
    ) -> tuple[WelfordAccumulator, WelfordAccumulator, WelfordAccumulator]:
        if not candidates:
            raise GustWelfordError("Cannot fit Welford statistics on empty candidate sequence")
        shear_acc = WelfordAccumulator("surface_gust_shear_kt", epsilon=self.epsilon)
        turb_acc = WelfordAccumulator("turbulence_index", epsilon=self.epsilon)
        clear_acc = WelfordAccumulator("obstacle_clearance_m", epsilon=self.epsilon)
        for cand in candidates:
            shear_acc.update(self._extract_value(cand, "surface_gust_shear_kt"))
            turb_acc.update(self._extract_value(cand, "turbulence_index"))
            clear_acc.update(self._extract_value(cand, "obstacle_clearance_m"))
        return shear_acc, turb_acc, clear_acc

    def transform_with_stats(
        self,
        candidate: object,
        shear_stats: FeatureDistributionStats,
        turbulence_stats: FeatureDistributionStats,
        clearance_stats: FeatureDistributionStats,
    ) -> StandardizedPadFeatures:
        pad_id = self._extract_pad_id(candidate)
        raw_shear = self._extract_value(candidate, "surface_gust_shear_kt")
        raw_turb = self._extract_value(candidate, "turbulence_index")
        raw_clear = self._extract_value(candidate, "obstacle_clearance_m")

        zero_flags: list[str] = []
        if shear_stats.zero_variance or shear_stats.std <= self.epsilon:
            shear_z = 0.0
            zero_flags.append("surface_gust_shear_kt")
        else:
            shear_z = (raw_shear - shear_stats.mean) / shear_stats.std

        if turbulence_stats.zero_variance or turbulence_stats.std <= self.epsilon:
            turb_z = 0.0
            zero_flags.append("turbulence_index")
        else:
            turb_z = (raw_turb - turbulence_stats.mean) / turbulence_stats.std

        if clearance_stats.zero_variance or clearance_stats.std <= self.epsilon:
            clear_z = 0.0
            zero_flags.append("obstacle_clearance_m")
        else:
            clear_z = (raw_clear - clearance_stats.mean) / clearance_stats.std

        return StandardizedPadFeatures(
            pad_id=pad_id,
            shear_z=shear_z,
            turbulence_z=turb_z,
            clearance_z=clear_z,
            zero_variance_features=tuple(zero_flags),
            raw_shear_kt=raw_shear,
            raw_turbulence_index=raw_turb,
            raw_clearance_m=raw_clear,
        )

    def fit_and_transform(self, candidates: Sequence[object]) -> WelfordTelemetryBatch:
        shear_acc, turb_acc, clear_acc = self.fit_accumulators(candidates)
        shear_stats = shear_acc.snapshot(ddof=self.ddof)
        turb_stats = turb_acc.snapshot(ddof=self.ddof)
        clear_stats = clear_acc.snapshot(ddof=self.ddof)
        rows = tuple(
            self.transform_with_stats(cand, shear_stats, turb_stats, clear_stats)
            for cand in candidates
        )
        return WelfordTelemetryBatch(
            shear_stats=shear_stats,
            turbulence_stats=turb_stats,
            clearance_stats=clear_stats,
            standardized_pads=rows,
            ddof=self.ddof,
            epsilon=self.epsilon,
        )
