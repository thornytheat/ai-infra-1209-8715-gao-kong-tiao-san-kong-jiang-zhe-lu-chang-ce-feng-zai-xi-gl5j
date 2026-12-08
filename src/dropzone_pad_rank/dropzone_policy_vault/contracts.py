"""Contracts and errors for the optimistic-lock dropzone policy vault."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class PolicyVaultError(RuntimeError):
    """Base error for dropzone policy persistence and validation."""


class OptimisticLockConflictError(PolicyVaultError):
    """Raised when policy mutation fails BEGIN IMMEDIATE expected_version check."""


class ReadOnlyVaultError(PolicyVaultError):
    """Raised when policy mutation is attempted while DB is in read-only fallback."""


@dataclass(frozen=True)
class DropzonePolicyRecord:
    """Versioned dispatch policy persisted with deterministic SHA-256 config_hash."""

    policy_id: str
    version: int
    status: str
    config_hash: str
    payload: dict[str, Any]
    updated_utc: int
    author: str
    change_note: str


@dataclass(frozen=True)
class PolicyBroadcastSummary:
    """Record of config_hash cache invalidation propagation across downstream modules."""

    policy_id: str
    version: int
    config_hash: str
    reason: str
    notified_modules: tuple[str, ...]


DEFAULT_SEED_POLICY: dict[str, Any] = {
    "policy_id": "dz-dispatch-default",
    "version": 1,
    "status": "active",
    "author": "dropzone-safety-officer",
    "change_note": "Built-in seed policy",
    "payload": {
        "temperature": 1.25,
        "energy_ood_threshold": 2.40,
        "max_feature_radius": 2.95,
        "min_calibrated_confidence": 0.22,
        "logit_weights": {
            "shear_z": -0.85,
            "turbulence_z": -0.95,
            "clearance_z": 0.75,
            "wing_loading_margin": 0.90,
            "base_suitability": 2.10,
        },
        "surface_weights": {
            "turf": 0.40,
            "packed_sand": 0.25,
            "gravel_pad": 0.20,
            "pea_gravel": 0.15,
        },
        "window_size": 3,
        "max_per_surface_in_window": 1,
        "freshness_half_life_sec": 300.0,
        "freshness_weight": 0.35,
        "top_k": 6,
    },
}
