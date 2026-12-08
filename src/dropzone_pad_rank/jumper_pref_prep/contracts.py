"""Contracts and physical canopy envelopes for jumper sortie preparation."""

from __future__ import annotations

from dataclasses import dataclass, field


class JumperPrepError(ValueError):
    """Raised when jumper dispatch parameters or candidate pad telemetry are invalid."""


@dataclass(frozen=True)
class LicenseEnvelope:
    """USPA-aligned canopy wing-loading, crosswind, and obstacle clearance limits."""

    tier: str
    max_crosswind_kt: float
    max_wing_loading_lb_sqft: float
    min_clearance_m: float


CANOPY_LICENSE_ENVELOPES: dict[str, LicenseEnvelope] = {
    "A": LicenseEnvelope(tier="A", max_crosswind_kt=12.0, max_wing_loading_lb_sqft=1.10, min_clearance_m=120.0),
    "B": LicenseEnvelope(tier="B", max_crosswind_kt=15.0, max_wing_loading_lb_sqft=1.30, min_clearance_m=95.0),
    "C": LicenseEnvelope(tier="C", max_crosswind_kt=18.0, max_wing_loading_lb_sqft=1.55, min_clearance_m=75.0),
    "D": LicenseEnvelope(tier="D", max_crosswind_kt=22.0, max_wing_loading_lb_sqft=2.10, min_clearance_m=55.0),
}

VALID_SURFACES: tuple[str, ...] = ("turf", "packed_sand", "gravel_pad", "pea_gravel")


@dataclass(frozen=True)
class MaintenanceWindow:
    """Half-open [start_utc, end_utc) windcone or pad maintenance interval."""

    start_utc: int
    end_utc: int
    reason: str = "windcone_maintenance"


@dataclass(frozen=True)
class CrosswindWindow:
    """Half-open [start_utc, end_utc) elevated crosswind-shear forecast interval."""

    start_utc: int
    end_utc: int
    peak_crosswind_kt: float


@dataclass(frozen=True)
class JumperDispatchProfile:
    """Normalized skydiver canopy dispatch parameters."""

    callsign: str
    license_tier: str
    exit_weight_lb: float
    canopy_area_sqft: float
    wing_loading_lb_sqft: float
    wing_loading_margin: float
    crosswind_limit_kt: float
    max_wing_loading_lb_sqft: float
    min_clearance_m: float
    target_landing_utc: int
    sanitized_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class LandingPadCandidate:
    """Sanitized candidate landing pad with surface telemetry and time windows."""

    pad_id: str
    surface_type: str
    base_suitability: float
    surface_gust_shear_kt: float
    turbulence_index: float
    obstacle_clearance_m: float
    instant_crosswind_kt: float
    telemetry_utc: int
    maintenance_windows: tuple[MaintenanceWindow, ...] = ()
    crosswind_windows: tuple[CrosswindWindow, ...] = ()
    sanitized_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreparedSortieContext:
    """Complete sanitized sortie dispatch context ready for telemetry standardization."""

    sortie_id: str
    jumper: JumperDispatchProfile
    candidates: tuple[LandingPadCandidate, ...]
    dropped_candidates: tuple[dict[str, str], ...] = field(default_factory=tuple)
