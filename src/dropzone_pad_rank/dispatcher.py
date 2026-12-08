"""Top-level orchestrator coordinating all eight dropzone ranking subsystems."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any, Mapping

from .chute_rank_journal.service import ChuteRankJournalService
from .dropzone_policy_vault.contracts import DropzonePolicyRecord, PolicyBroadcastSummary
from .dropzone_policy_vault.service import DropzonePolicyVaultService
from .dropzone_wal import DropzoneWalStore
from .gust_welford_norm.service import GustWelfordNormService
from .jumper_pref_prep.service import JumperPrefPrepService
from .landing_match_ranker.service import LandingMatchRankerService, shifted_logsumexp, shifted_softmax
from .pad_ranking_eval.contracts import EvalThresholds
from .pad_ranking_eval.service import PadRankingEvalService
from .turf_div_mix.service import TurfDivMixService
from .windcone_maint_rerank.service import WindconeMaintRerankService


def default_project_paths() -> tuple[Path, Path, Path, Path]:
    """Resolves default DB, config, sample_data, and export paths from environment or repo layout."""
    package_root = Path(__file__).resolve().parents[2]
    db_path = Path(os.environ.get("DROPZONE_DB_PATH", "/tmp/dropzone_pad_rank.sqlite3"))
    config_dir = Path(os.environ.get("DROPZONE_CONFIG_DIR", str(package_root / "configs")))
    sample_dir = Path(os.environ.get("DROPZONE_SAMPLE_DIR", str(package_root / "sample_data")))
    export_dir = Path(os.environ.get("DROPZONE_EXPORT_DIR", "/tmp/dropzone_exports"))
    return db_path, config_dir, sample_dir, export_dir


class DropzoneDispatcher:
    """Coordinates sortie preparation, Welford normalization, calibrated ranking, scatter, and rerank."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        config_dir: str | Path | None = None,
        sample_dir: str | Path | None = None,
        export_dir: str | Path | None = None,
    ) -> None:
        def_db, def_cfg, def_samp, def_exp = default_project_paths()
        self.db_path = Path(db_path) if db_path is not None else def_db
        self.config_dir = Path(config_dir) if config_dir is not None else def_cfg
        self.sample_dir = Path(sample_dir) if sample_dir is not None else def_samp
        self.export_dir = Path(export_dir) if export_dir is not None else def_exp

        self.wal_store = DropzoneWalStore(self.db_path)
        self.prep_service = JumperPrefPrepService()
        self.norm_service = GustWelfordNormService(ddof=0)
        self.ranker_service = LandingMatchRankerService()
        self.div_service = TurfDivMixService()
        self.rerank_service = WindconeMaintRerankService()
        self.journal_service = ChuteRankJournalService(self.wal_store)
        self.policy_vault = DropzonePolicyVaultService(
            self.wal_store,
            seed_config_path=self.config_dir / "dispatch_policies.json",
        )
        self.eval_service = PadRankingEvalService()

        self.policy_vault.register_invalidation_hook(
            "landing_match_ranker", self.ranker_service.invalidate_cache
        )
        self.policy_vault.register_invalidation_hook(
            "windcone_maint_rerank", self.rerank_service.invalidate_cache
        )
        self.policy_vault.register_invalidation_hook(
            "chute_rank_journal", self.journal_service.invalidate_cache
        )

    def health_snapshot(self) -> dict[str, Any]:
        active = self.policy_vault.get_active_policy()
        wal = self.wal_store.status()
        chain = self.journal_service.verify_hash_chain()
        return {
            "status": "degraded_readonly" if wal.read_only_fallback else "ok",
            "wal": asdict(wal),
            "active_policy": {
                "policy_id": active.policy_id,
                "version": active.version,
                "status": active.status,
                "config_hash": active.config_hash,
            },
            "journal_chain": asdict(chain),
        }

    def rerank_sortie(
        self,
        raw_payload: Mapping[str, Any],
        *,
        policy_id: str | None = None,
        record_journal: bool = True,
    ) -> dict[str, Any]:
        policy = self.policy_vault.get_active_policy(policy_id)
        prep = self.prep_service.prepare_sortie(raw_payload)
        welford = self.norm_service.fit_and_transform(prep.candidates)
        std_by_pad = {item.pad_id: item for item in welford.standardized_pads}
        match_batch = self.ranker_service.score_batch(
            prep.candidates,
            std_by_pad,
            prep.jumper,
            policy.payload,
            policy.config_hash,
        )

        surface_weights = policy.payload.get("surface_weights")
        window_size = int(policy.payload.get("window_size", 3))
        max_per_surface = int(policy.payload.get("max_per_surface_in_window", 1))
        top_k = int(policy.payload.get("top_k", 6))

        mix_result = self.div_service.scatter_with_sliding_window(
            match_batch.eligible_scores,
            total_slots=len(match_batch.eligible_scores),
            surface_weights=surface_weights,
            window_size=window_size,
            max_per_surface_in_window=max_per_surface,
        )
        candidates_by_id = {c.pad_id: c for c in prep.candidates}
        rerank_outcome = self.rerank_service.rerank_slots(
            mix_result.slots,
            candidates_by_id,
            prep.jumper,
            policy.payload,
            policy.config_hash,
            top_k_override=top_k,
        )
        target_quota_plan = self.div_service.allocate_surface_quotas(
            min(top_k, len(rerank_outcome.ranked_pads)),
            surface_weights=surface_weights,
        )

        journal_entry_dict: dict[str, Any] | None = None
        if record_journal:
            entry = self.journal_service.append_event(
                event_type="sortie_reranked",
                config_hash=policy.config_hash,
                request_id=prep.sortie_id,
                payload={
                    "ranked_pad_ids": [p.pad_id for p in rerank_outcome.ranked_pads],
                    "excluded_pad_ids": [e.pad_id for e in rerank_outcome.excluded_pads],
                    "ood_rejected_ids": [o.pad_id for o in match_batch.ood_rejected],
                },
            )
            journal_entry_dict = asdict(entry)

        return {
            "sortie_id": prep.sortie_id,
            "policy": {
                "policy_id": policy.policy_id,
                "version": policy.version,
                "status": policy.status,
                "config_hash": policy.config_hash,
            },
            "jumper": asdict(prep.jumper),
            "welford_stats": {
                "shear": asdict(welford.shear_stats),
                "turbulence": asdict(welford.turbulence_stats),
                "clearance": asdict(welford.clearance_stats),
            },
            "ood_rejected": [asdict(o) for o in match_batch.ood_rejected],
            "excluded_windows": [asdict(e) for e in rerank_outcome.excluded_pads],
            "quota_plan": asdict(target_quota_plan),
            "ranked_pads": [asdict(r) for r in rerank_outcome.ranked_pads],
            "journal_entry": journal_entry_dict,
        }

    def publish_policy(
        self,
        *,
        policy_id: str,
        expected_version: int,
        payload: Mapping[str, Any],
        author: str = "ground-control",
        change_note: str = "policy_publish",
        status: str = "active",
    ) -> dict[str, Any]:
        record, broadcast = self.policy_vault.publish_policy(
            policy_id=policy_id,
            expected_version=expected_version,
            payload=payload,
            author=author,
            change_note=change_note,
            status=status,
        )
        entry = self.journal_service.append_event(
            event_type="policy_published",
            config_hash=record.config_hash,
            request_id=f"{record.policy_id}:v{record.version}",
            payload={
                "version": record.version,
                "status": record.status,
                "notified_modules": list(broadcast.notified_modules),
            },
        )
        return {
            "policy": self._policy_to_dict(record),
            "broadcast": asdict(broadcast),
            "journal_entry": asdict(entry),
        }

    def rollback_policy(
        self,
        *,
        policy_id: str,
        target_version: int,
        expected_current_version: int,
        author: str = "ground-control",
        change_note: str | None = None,
    ) -> dict[str, Any]:
        record, broadcast = self.policy_vault.rollback_policy(
            policy_id=policy_id,
            target_version=target_version,
            expected_current_version=expected_current_version,
            author=author,
            change_note=change_note,
        )
        entry = self.journal_service.append_event(
            event_type="policy_rolled_back",
            config_hash=record.config_hash,
            request_id=f"{record.policy_id}:v{record.version}",
            payload={
                "target_version": target_version,
                "new_version": record.version,
                "notified_modules": list(broadcast.notified_modules),
            },
        )
        return {
            "policy": self._policy_to_dict(record),
            "broadcast": asdict(broadcast),
            "journal_entry": asdict(entry),
        }

    def evaluate_sortie(
        self,
        sortie_payload: Mapping[str, Any],
        eval_payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        reranked = self.rerank_sortie(sortie_payload, record_journal=True)
        prep = self.prep_service.prepare_sortie(sortie_payload)
        candidates_by_id = {c.pad_id: c for c in prep.candidates}
        from .windcone_maint_rerank.contracts import RerankedPadEntry

        entries = tuple(RerankedPadEntry(**item) for item in reranked["ranked_pads"])
        k = int(eval_payload.get("k", len(entries) or 1))
        thresholds = EvalThresholds(
            min_ndcg_at_k=float(eval_payload.get("expected_min_ndcg", 0.70)),
            min_surface_entropy=float(eval_payload.get("expected_min_surface_entropy", 1.20)),
            min_compliance_rate=float(eval_payload.get("expected_min_compliance", 1.0)),
        )
        report = self.eval_service.evaluate_slate(
            entries,
            candidates_by_id,
            relevance_grades=eval_payload.get("relevance_grades") or {},
            target_quotas=reranked["quota_plan"]["quotas"],
            target_landing_utc=prep.jumper.target_landing_utc,
            crosswind_limit_kt=prep.jumper.crosswind_limit_kt,
            k=k,
            thresholds=thresholds,
        )
        return {
            "sortie_id": reranked["sortie_id"],
            "eval_report": asdict(report),
            "ranked_pads": reranked["ranked_pads"],
            "excluded_windows": reranked["excluded_windows"],
        }

    def run_demo(self) -> dict[str, Any]:
        sortie_file = self.sample_dir / "dropzone_sortie_batch.json"
        eval_file = self.sample_dir / "eval_ground_truth.json"
        sortie_payload = json.loads(sortie_file.read_text(encoding="utf-8"))
        eval_payload = json.loads(eval_file.read_text(encoding="utf-8"))
        result = self.evaluate_sortie(sortie_payload, eval_payload)
        export_res = self.journal_service.export_journal_atomic(
            self.export_dir / "demo_journal_export.json"
        )
        result["journal_export"] = asdict(export_res)
        return result

    def run_degraded(self) -> dict[str, Any]:
        edge_file = self.sample_dir / "degraded_telemetry_edge.json"
        edge_payload = json.loads(edge_file.read_text(encoding="utf-8"))
        rerank_res = self.rerank_sortie(edge_payload, record_journal=True)
        probe_logits = edge_payload.get("extreme_logit_probe", [500.0, 499.0, -500.0, -498.5])
        lse = shifted_logsumexp(probe_logits)
        probs = shifted_softmax(probe_logits, temperature=1.25)
        chain = self.journal_service.verify_hash_chain()
        return {
            "mode": "degraded_edge_verification",
            "sortie_result": rerank_res,
            "extreme_logit_probe": {
                "logits": probe_logits,
                "shifted_logsumexp": round(lse, 8),
                "calibrated_probs": [round(p, 8) for p in probs],
            },
            "journal_verification": asdict(chain),
            "wal_status": asdict(self.wal_store.status()),
        }

    def _policy_to_dict(self, record: DropzonePolicyRecord) -> dict[str, Any]:
        return asdict(record)
