"""Computes NDCG@k, Shannon surface entropy, quota L1 deviation, and window compliance."""

from __future__ import annotations

from collections import Counter
import math
from typing import Mapping, Sequence

from ..jumper_pref_prep.contracts import VALID_SURFACES, LandingPadCandidate
from ..windcone_maint_rerank.contracts import RerankedPadEntry
from .contracts import EvalReport, EvalThresholds, PadEvalError, WindowViolation


class PadRankingEvalService:
    """Evaluates ranked skydiving landing pads on relevance, diversity, and window safety."""

    def compute_dcg(self, gains: Sequence[float], k: int) -> float:
        if k < 1:
            raise PadEvalError(f"k must be >= 1, got {k}")
        total = 0.0
        for idx, rel in enumerate(gains[:k], start=1):
            rel_val = float(rel)
            if rel_val < 0.0 or not math.isfinite(rel_val):
                raise PadEvalError(f"Relevance grade must be non-negative finite, got {rel!r}")
            total += (math.pow(2.0, rel_val) - 1.0) / math.log2(idx + 1.0)
        return total

    def ndcg_at_k(
        self,
        ranked_pad_ids: Sequence[str],
        relevance_grades: Mapping[str, float],
        *,
        k: int,
    ) -> float:
        if k < 1:
            raise PadEvalError(f"k must be >= 1, got {k}")
        if not ranked_pad_ids or not relevance_grades:
            return 0.0
        ranked_gains = [float(relevance_grades.get(pad_id, 0.0)) for pad_id in ranked_pad_ids[:k]]
        dcg = self.compute_dcg(ranked_gains, k)
        ideal_gains = sorted((float(v) for v in relevance_grades.values()), reverse=True)
        idcg = self.compute_dcg(ideal_gains, k)
        if idcg <= 0.0:
            return 0.0
        return dcg / idcg

    def surface_entropy(
        self,
        ranked_surfaces: Sequence[str],
        *,
        surface_alphabet: Sequence[str] = VALID_SURFACES,
    ) -> tuple[float, float]:
        """Returns (shannon_entropy_bits, normalized_evenness)."""
        if not ranked_surfaces:
            return 0.0, 0.0
        total = len(ranked_surfaces)
        counts = Counter(ranked_surfaces)
        entropy = 0.0
        for count in counts.values():
            if count > 0:
                prob = count / total
                entropy -= prob * math.log2(prob)
        max_entropy = math.log2(max(2, len(surface_alphabet)))
        evenness = entropy / max_entropy if max_entropy > 0.0 else 0.0
        return entropy, min(1.0, evenness)

    def quota_l1_deviation(
        self,
        ranked_surfaces: Sequence[str],
        target_quotas: Mapping[str, int],
    ) -> int:
        observed = Counter(ranked_surfaces)
        all_keys = set(target_quotas.keys()) | set(observed.keys())
        return sum(abs(int(observed.get(s, 0)) - int(target_quotas.get(s, 0))) for s in all_keys)

    def check_crosswind_compliance(
        self,
        ranked_pad_ids: Sequence[str],
        candidates_by_id: Mapping[str, LandingPadCandidate],
        *,
        target_landing_utc: int,
        crosswind_limit_kt: float,
    ) -> tuple[float, tuple[WindowViolation, ...]]:
        if not ranked_pad_ids:
            return 1.0, ()
        violations: list[WindowViolation] = []
        violating_pads: set[str] = set()
        for pad_id in ranked_pad_ids:
            cand = candidates_by_id.get(pad_id)
            if cand is None:
                violations.append(
                    WindowViolation(pad_id=pad_id, violation_type="missing_candidate", detail="not in catalog")
                )
                violating_pads.add(pad_id)
                continue
            for m_win in cand.maintenance_windows:
                if m_win.start_utc <= target_landing_utc < m_win.end_utc:
                    violations.append(
                        WindowViolation(
                            pad_id=pad_id,
                            violation_type="windcone_maintenance",
                            detail=f"[{m_win.start_utc},{m_win.end_utc}) {m_win.reason}",
                        )
                    )
                    violating_pads.add(pad_id)
            for cw_win in cand.crosswind_windows:
                if (
                    cw_win.start_utc <= target_landing_utc < cw_win.end_utc
                    and cw_win.peak_crosswind_kt > crosswind_limit_kt
                ):
                    violations.append(
                        WindowViolation(
                            pad_id=pad_id,
                            violation_type="crosswind_shear_window",
                            detail=f"[{cw_win.start_utc},{cw_win.end_utc}) peak={cw_win.peak_crosswind_kt}",
                        )
                    )
                    violating_pads.add(pad_id)
            if cand.instant_crosswind_kt > crosswind_limit_kt:
                violations.append(
                    WindowViolation(
                        pad_id=pad_id,
                        violation_type="instant_crosswind_exceeded",
                        detail=f"instant={cand.instant_crosswind_kt} > limit={crosswind_limit_kt}",
                    )
                )
                violating_pads.add(pad_id)

        compliant_count = len(ranked_pad_ids) - len(violating_pads)
        rate = compliant_count / len(ranked_pad_ids)
        return rate, tuple(violations)

    def evaluate_slate(
        self,
        ranked_entries: Sequence[RerankedPadEntry],
        candidates_by_id: Mapping[str, LandingPadCandidate],
        *,
        relevance_grades: Mapping[str, float],
        target_quotas: Mapping[str, int],
        target_landing_utc: int,
        crosswind_limit_kt: float,
        k: int = 6,
        thresholds: EvalThresholds | None = None,
    ) -> EvalReport:
        gates = thresholds or EvalThresholds()
        pad_ids = [entry.pad_id for entry in ranked_entries]
        surfaces = [entry.surface_type for entry in ranked_entries]
        ndcg = self.ndcg_at_k(pad_ids, relevance_grades, k=k)
        entropy, evenness = self.surface_entropy(surfaces)
        l1_dev = self.quota_l1_deviation(surfaces, target_quotas)
        compliance, violations = self.check_crosswind_compliance(
            pad_ids,
            candidates_by_id,
            target_landing_utc=target_landing_utc,
            crosswind_limit_kt=crosswind_limit_kt,
        )
        passed = (
            bool(ranked_entries)
            and ndcg >= gates.min_ndcg_at_k
            and entropy >= gates.min_surface_entropy
            and compliance >= gates.min_compliance_rate
        )
        return EvalReport(
            k=k,
            evaluated_count=len(ranked_entries),
            ndcg_at_k=round(ndcg, 6),
            surface_entropy=round(entropy, 6),
            surface_evenness=round(evenness, 6),
            quota_l1_deviation=l1_dev,
            crosswind_compliance_rate=round(compliance, 6),
            surface_counts=dict(Counter(surfaces)),
            violations=violations,
            passed=passed,
        )
