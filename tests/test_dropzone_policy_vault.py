"""Unit tests for dropzone_policy_vault WAL optimistic locks, fallback, and broadcast."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from dropzone_pad_rank.chute_rank_journal.service import ChuteRankJournalService
from dropzone_pad_rank.dropzone_policy_vault.contracts import (
    DEFAULT_SEED_POLICY,
    OptimisticLockConflictError,
    ReadOnlyVaultError,
)
from dropzone_pad_rank.dropzone_policy_vault.service import (
    DropzonePolicyVaultService,
    compute_config_hash,
)
from dropzone_pad_rank.dropzone_wal import DropzoneWalStore
from dropzone_pad_rank.landing_match_ranker.service import LandingMatchRankerService
from dropzone_pad_rank.windcone_maint_rerank.service import WindconeMaintRerankService


class TestDropzonePolicyVault(unittest.TestCase):
    def test_publish_increments_version_and_records_revision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal = DropzoneWalStore(Path(tmp) / "vault.sqlite3")
            vault = DropzonePolicyVaultService(wal)
            initial = vault.get_active_policy("dz-dispatch-default")
            self.assertEqual(initial.version, 1)

            updated_payload = dict(DEFAULT_SEED_POLICY["payload"])
            updated_payload["temperature"] = 1.65
            rec, summary = vault.publish_policy(
                policy_id="dz-dispatch-default",
                expected_version=1,
                payload=updated_payload,
                author="safety-lead",
                change_note="widen_temperature",
            )
            self.assertEqual(rec.version, 2)
            self.assertEqual(rec.config_hash, compute_config_hash(updated_payload))
            self.assertEqual(len(vault.list_revisions("dz-dispatch-default")), 2)
            self.assertEqual(
                set(summary.notified_modules),
                {"chute_rank_journal", "landing_match_ranker", "windcone_maint_rerank"},
            )

    def test_optimistic_lock_conflict_rejects_stale_expected_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal = DropzoneWalStore(Path(tmp) / "lock.sqlite3")
            vault = DropzonePolicyVaultService(wal)
            payload_v2 = dict(DEFAULT_SEED_POLICY["payload"])
            payload_v2["top_k"] = 5
            vault.publish_policy(
                policy_id="dz-dispatch-default",
                expected_version=1,
                payload=payload_v2,
            )
            with self.assertRaises(OptimisticLockConflictError):
                vault.publish_policy(
                    policy_id="dz-dispatch-default",
                    expected_version=1,
                    payload=payload_v2,
                )

    def test_rollback_restores_target_payload_and_advances_monotonic_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal = DropzoneWalStore(Path(tmp) / "rollback.sqlite3")
            vault = DropzonePolicyVaultService(wal)
            v1 = vault.get_active_policy("dz-dispatch-default")
            modified = dict(v1.payload)
            modified["top_k"] = 3
            v2, _ = vault.publish_policy(
                policy_id="dz-dispatch-default",
                expected_version=1,
                payload=modified,
            )
            self.assertEqual(v2.payload["top_k"], 3)
            v3, _ = vault.rollback_policy(
                policy_id="dz-dispatch-default",
                target_version=1,
                expected_current_version=2,
            )
            self.assertEqual(v3.version, 3)
            self.assertEqual(v3.config_hash, v1.config_hash)
            self.assertEqual(v3.payload["top_k"], v1.payload["top_k"])

    def test_blocker_file_triggers_readonly_fallback_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "blocker"
            blocker.write_text("x", encoding="utf-8")
            wal = DropzoneWalStore(blocker / "nested.sqlite")
            self.assertTrue(wal.read_only_fallback)
            vault = DropzonePolicyVaultService(wal)
            active = vault.get_active_policy()
            self.assertEqual(active.policy_id, "dz-dispatch-default")
            with self.assertRaises(ReadOnlyVaultError):
                vault.publish_policy(
                    policy_id="dz-dispatch-default",
                    expected_version=1,
                    payload=active.payload,
                )

    def test_broadcasts_config_hash_invalidation_to_three_downstream_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal = DropzoneWalStore(Path(tmp) / "broadcast.sqlite3")
            vault = DropzonePolicyVaultService(wal)
            ranker = LandingMatchRankerService(cache_store={})
            reranker = WindconeMaintRerankService(cache_store={})
            journal = ChuteRankJournalService(wal)

            vault.register_invalidation_hook("landing_match_ranker", ranker.invalidate_cache)
            vault.register_invalidation_hook("windcone_maint_rerank", reranker.invalidate_cache)
            vault.register_invalidation_hook("chute_rank_journal", journal.invalidate_cache)

            v1 = vault.get_active_policy("dz-dispatch-default")
            _, hit_r_before = ranker.compile_policy(v1.payload, v1.config_hash)
            _, hit_w_before = reranker.compile_policy(v1.payload, v1.config_hash)
            self.assertFalse(hit_r_before)
            self.assertFalse(hit_w_before)

            new_payload = dict(v1.payload)
            new_payload["freshness_weight"] = 0.55
            rec, summary = vault.publish_policy(
                policy_id="dz-dispatch-default",
                expected_version=1,
                payload=new_payload,
            )
            self.assertGreaterEqual(len(summary.notified_modules), 3)
            self.assertEqual(ranker.invalidation_events[-1]["new_config_hash"], rec.config_hash)
            self.assertEqual(reranker.invalidation_events[-1]["new_config_hash"], rec.config_hash)
            self.assertEqual(journal.active_config_hash, rec.config_hash)
            _, hit_r_after = ranker.compile_policy(v1.payload, v1.config_hash)
            _, hit_w_after = reranker.compile_policy(v1.payload, v1.config_hash)
            self.assertFalse(hit_r_after)
            self.assertFalse(hit_w_after)

    def test_trip_degraded_policy_hardens_thresholds_and_sets_canary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal = DropzoneWalStore(Path(tmp) / "trip.sqlite3")
            vault = DropzonePolicyVaultService(wal)
            rec, summary = vault.trip_degraded_policy(
                policy_id="dz-dispatch-default",
                expected_version=1,
                reason="crosswind_burst",
            )
            self.assertEqual(rec.status, "canary")
            self.assertEqual(rec.version, 2)
            self.assertLessEqual(rec.payload["energy_ood_threshold"], 1.8)
            self.assertIn("landing_match_ranker", summary.notified_modules)
