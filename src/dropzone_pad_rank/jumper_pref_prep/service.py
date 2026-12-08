"""Sortie context sanitization, wing-loading computation, and license envelope checks."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import re
import unicodedata
from typing import Any, Mapping, Sequence

from .contracts import (
    CANOPY_LICENSE_ENVELOPES,
    VALID_SURFACES,
    CrosswindWindow,
    JumperDispatchProfile,
    JumperPrepError,
    LandingPadCandidate,
    MaintenanceWindow,
    PreparedSortieContext,
)

_ZERO_WIDTH_CHARS = ("\ufeff", "\u200b", "\u200c", "\u200d", "\u2060", "\u00ad")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_SURFACE_ALIASES: dict[str, str] = {
    "turf": "turf",
    "grass": "turf",
    "packed_sand": "packed_sand",
    "sand": "packed_sand",
    "gravel_pad": "gravel_pad",
    "gravel": "gravel_pad",
    "pea_gravel": "pea_gravel",
    "peagravel": "pea_gravel",
}


class JumperPrefPrepService:
    """Sanitizes incoming skydiving sortie data and enforces canopy license envelopes."""

    def sanitize_text(self, raw_value: Any, *, field_name: str = "text") -> tuple[str, tuple[str, ...]]:
        if raw_value is None:
            raise JumperPrepError(f"Missing required text field: {field_name}")
        text = str(raw_value)
        flags: list[str] = []
        if "\ufeff" in text:
            flags.append("stripped_bom")
        if any(ch in text for ch in _ZERO_WIDTH_CHARS[1:]):
            flags.append("stripped_zero_width")
        for zw in _ZERO_WIDTH_CHARS:
            text = text.replace(zw, "")
        normalized = unicodedata.normalize("NFKC", text)
        if normalized != text:
            flags.append("nfkc_folded")
        cleaned_chars: list[str] = []
        emoji_removed = False
        for ch in normalized:
            cat = unicodedata.category(ch)
            if cat in ("So", "Cs") or _CONTROL_RE.match(ch):
                emoji_removed = True
                continue
            cleaned_chars.append(ch)
        if emoji_removed:
            flags.append("stripped_symbol_or_control")
        cleaned = re.sub(r"\s+", " ", "".join(cleaned_chars)).strip()
        if not cleaned:
            raise JumperPrepError(f"Field '{field_name}' is empty after sanitization")
        return cleaned, tuple(dict.fromkeys(flags))

    def parse_utc_seconds(self, raw_utc: Any, *, field_name: str = "utc") -> int:
        if isinstance(raw_utc, bool):
            raise JumperPrepError(f"Invalid boolean for {field_name}")
        if isinstance(raw_utc, (int, float)):
            if not math.isfinite(float(raw_utc)):
                raise JumperPrepError(f"Non-finite timestamp for {field_name}")
            ts = int(raw_utc)
            if ts < 0:
                raise JumperPrepError(f"Negative UTC timestamp for {field_name}: {ts}")
            return ts
        if isinstance(raw_utc, str):
            text, _ = self.sanitize_text(raw_utc, field_name=field_name)
            if text.isdigit():
                return int(text)
            iso_text = text[:-1] + "+00:00" if text.endswith("Z") else text
            try:
                dt = datetime.fromisoformat(iso_text)
            except ValueError as exc:
                raise JumperPrepError(f"Invalid UTC timestamp '{raw_utc}' for {field_name}") from exc
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        raise JumperPrepError(f"Unsupported UTC timestamp type for {field_name}: {type(raw_utc).__name__}")

    def _require_finite_float(self, raw_value: Any, field_name: str, *, min_exclusive: float | None = None) -> float:
        if isinstance(raw_value, bool):
            raise JumperPrepError(f"Boolean is not valid for numeric field '{field_name}'")
        try:
            val = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise JumperPrepError(f"Invalid float for '{field_name}': {raw_value!r}") from exc
        if not math.isfinite(val):
            raise JumperPrepError(f"Non-finite value for '{field_name}': {raw_value!r}")
        if min_exclusive is not None and val <= min_exclusive:
            raise JumperPrepError(f"Field '{field_name}' must be > {min_exclusive}, got {val}")
        return val

    def prepare_jumper_profile(self, raw_jumper: Mapping[str, Any]) -> JumperDispatchProfile:
        callsign, cs_flags = self.sanitize_text(raw_jumper.get("callsign", "JUMPER-ANON"), field_name="callsign")
        tier_raw, tier_flags = self.sanitize_text(raw_jumper.get("license_tier", ""), field_name="license_tier")
        tier = tier_raw.upper()
        if tier not in CANOPY_LICENSE_ENVELOPES:
            raise JumperPrepError(f"Unsupported USPA license tier '{tier}'; expected A/B/C/D")
        envelope = CANOPY_LICENSE_ENVELOPES[tier]
        exit_weight_lb = self._require_finite_float(
            raw_jumper.get("exit_weight_lb"), "exit_weight_lb", min_exclusive=0.0
        )
        canopy_area_sqft = self._require_finite_float(
            raw_jumper.get("canopy_area_sqft"), "canopy_area_sqft", min_exclusive=0.0
        )
        wing_loading = exit_weight_lb / canopy_area_sqft
        requested_cw = self._require_finite_float(
            raw_jumper.get("requested_crosswind_limit_kt", envelope.max_crosswind_kt),
            "requested_crosswind_limit_kt",
            min_exclusive=0.0,
        )
        effective_cw = min(requested_cw, envelope.max_crosswind_kt)
        target_utc = self.parse_utc_seconds(raw_jumper.get("target_landing_utc"), field_name="target_landing_utc")
        flags = tuple(dict.fromkeys([*cs_flags, *tier_flags]))
        return JumperDispatchProfile(
            callsign=callsign,
            license_tier=tier,
            exit_weight_lb=round(exit_weight_lb, 4),
            canopy_area_sqft=round(canopy_area_sqft, 4),
            wing_loading_lb_sqft=round(wing_loading, 6),
            wing_loading_margin=round(envelope.max_wing_loading_lb_sqft - wing_loading, 6),
            crosswind_limit_kt=round(effective_cw, 4),
            max_wing_loading_lb_sqft=envelope.max_wing_loading_lb_sqft,
            min_clearance_m=envelope.min_clearance_m,
            target_landing_utc=target_utc,
            sanitized_flags=flags,
        )

    def _parse_surface(self, raw_surface: Any) -> tuple[str, tuple[str, ...]]:
        cleaned, flags = self.sanitize_text(raw_surface, field_name="surface_type")
        key = cleaned.lower().replace(" ", "_").replace("-", "_")
        mapped = _SURFACE_ALIASES.get(key)
        if mapped not in VALID_SURFACES:
            raise JumperPrepError(f"Unsupported landing surface_type '{cleaned}'")
        return mapped, flags

    def prepare_candidate(self, raw_pad: Mapping[str, Any]) -> LandingPadCandidate:
        pad_id, id_flags = self.sanitize_text(raw_pad.get("pad_id"), field_name="pad_id")
        surface_type, surf_flags = self._parse_surface(raw_pad.get("surface_type"))
        base_suitability = self._require_finite_float(raw_pad.get("base_suitability", 0.5), "base_suitability")
        gust_shear = self._require_finite_float(raw_pad.get("surface_gust_shear_kt"), "surface_gust_shear_kt")
        turbulence = self._require_finite_float(raw_pad.get("turbulence_index"), "turbulence_index")
        clearance = self._require_finite_float(raw_pad.get("obstacle_clearance_m"), "obstacle_clearance_m")
        instant_cw = self._require_finite_float(raw_pad.get("instant_crosswind_kt", 0.0), "instant_crosswind_kt")
        telemetry_utc = self.parse_utc_seconds(raw_pad.get("telemetry_utc"), field_name="telemetry_utc")

        maint_windows: list[MaintenanceWindow] = []
        for win in raw_pad.get("maintenance_windows") or ():
            start_utc = self.parse_utc_seconds(win.get("start_utc"), field_name="maintenance_windows.start_utc")
            end_utc = self.parse_utc_seconds(win.get("end_utc"), field_name="maintenance_windows.end_utc")
            if end_utc < start_utc:
                raise JumperPrepError(f"Maintenance window end_utc ({end_utc}) < start_utc ({start_utc})")
            reason_raw = win.get("reason", "windcone_maintenance")
            reason, _ = self.sanitize_text(reason_raw, field_name="maintenance_windows.reason")
            maint_windows.append(MaintenanceWindow(start_utc=start_utc, end_utc=end_utc, reason=reason))

        cw_windows: list[CrosswindWindow] = []
        for win in raw_pad.get("crosswind_windows") or ():
            start_utc = self.parse_utc_seconds(win.get("start_utc"), field_name="crosswind_windows.start_utc")
            end_utc = self.parse_utc_seconds(win.get("end_utc"), field_name="crosswind_windows.end_utc")
            if end_utc < start_utc:
                raise JumperPrepError(f"Crosswind window end_utc ({end_utc}) < start_utc ({start_utc})")
            peak_kt = self._require_finite_float(win.get("peak_crosswind_kt"), "peak_crosswind_kt")
            cw_windows.append(CrosswindWindow(start_utc=start_utc, end_utc=end_utc, peak_crosswind_kt=peak_kt))

        all_flags = tuple(dict.fromkeys([*id_flags, *surf_flags]))
        return LandingPadCandidate(
            pad_id=pad_id,
            surface_type=surface_type,
            base_suitability=base_suitability,
            surface_gust_shear_kt=gust_shear,
            turbulence_index=turbulence,
            obstacle_clearance_m=clearance,
            instant_crosswind_kt=instant_cw,
            telemetry_utc=telemetry_utc,
            maintenance_windows=tuple(maint_windows),
            crosswind_windows=tuple(cw_windows),
            sanitized_flags=all_flags,
        )

    def prepare_sortie(
        self,
        raw_payload: Mapping[str, Any],
        *,
        strict_candidates: bool = False,
    ) -> PreparedSortieContext:
        sortie_id, _ = self.sanitize_text(raw_payload.get("sortie_id", "SORTIE-DEFAULT"), field_name="sortie_id")
        raw_jumper = raw_payload.get("jumper")
        if not isinstance(raw_jumper, Mapping):
            raise JumperPrepError("Sortie payload missing 'jumper' object")
        jumper = self.prepare_jumper_profile(raw_jumper)
        raw_candidates: Sequence[Any] = raw_payload.get("candidates") or ()
        if not raw_candidates:
            raise JumperPrepError("Sortie payload has no 'candidates'")

        prepared: list[LandingPadCandidate] = []
        dropped: list[dict[str, str]] = []
        for idx, item in enumerate(raw_candidates):
            if not isinstance(item, Mapping):
                if strict_candidates:
                    raise JumperPrepError(f"Candidate at index {idx} is not an object")
                dropped.append({"index": str(idx), "reason": "non_mapping_candidate"})
                continue
            try:
                prepared.append(self.prepare_candidate(item))
            except JumperPrepError as exc:
                if strict_candidates:
                    raise
                dropped.append({"pad_id": str(item.get("pad_id", f"index:{idx}")), "reason": str(exc)})
        if not prepared:
            raise JumperPrepError("All candidate pads failed telemetry preparation")
        return PreparedSortieContext(
            sortie_id=sortie_id,
            jumper=jumper,
            candidates=tuple(prepared),
            dropped_candidates=tuple(dropped),
        )
