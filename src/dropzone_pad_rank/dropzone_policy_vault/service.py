"""SQLite WAL BEGIN IMMEDIATE policy vault with read-only fallback and cache broadcast."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping

from ..chute_rank_journal.service import invalidate_cache as invalidate_journal_cache
from ..dropzone_wal import DropzoneWalStore
from ..landing_match_ranker.service import invalidate_cache as invalidate_ranker_cache
from ..windcone_maint_rerank.service import invalidate_cache as invalidate_rerank_cache
from .contracts import (
    DEFAULT_SEED_POLICY,
    DropzonePolicyRecord,
    OptimisticLockConflictError,
    PolicyBroadcastSummary,
    PolicyVaultError,
    ReadOnlyVaultError,
)


def compute_config_hash(payload: Mapping[str, Any]) -> str:
    """Computes canonical SHA-256 config_hash over sorted JSON policy parameters."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


InvalidationHook = Callable[[str, str], int]


class DropzonePolicyVaultService:
    """Manages policy publish/rollback/trip with optimistic locks and invalidation broadcast."""

    def __init__(
        self,
        wal_store: DropzoneWalStore,
        *,
        seed_config_path: str | Path | None = None,
    ) -> None:
        self.wal_store = wal_store
        self.seed_config_path = Path(seed_config_path) if seed_config_path is not None else None
        self._fallback_policies: dict[str, DropzonePolicyRecord] = {}
        self._invalidation_hooks: dict[str, InvalidationHook] = {
            "landing_match_ranker": invalidate_ranker_cache,
            "windcone_maint_rerank": invalidate_rerank_cache,
            "chute_rank_journal": invalidate_journal_cache,
        }
        self.broadcast_history: list[PolicyBroadcastSummary] = []
        self._seed_initial_policies()

    def register_invalidation_hook(self, module_name: str, hook: InvalidationHook) -> None:
        self._invalidation_hooks[module_name] = hook

    def _load_seed_entries(self) -> list[dict[str, Any]]:
        if self.seed_config_path is not None and self.seed_config_path.is_file():
            raw = json.loads(self.seed_config_path.read_text(encoding="utf-8"))
            policies = raw.get("policies")
            if isinstance(policies, list) and policies:
                return policies
        return [copy.deepcopy(DEFAULT_SEED_POLICY)]

    def _seed_initial_policies(self) -> None:
        seeds = self._load_seed_entries()
        now_utc = int(time.time())
        for item in seeds:
            policy_id = str(item["policy_id"])
            payload = dict(item["payload"])
            config_hash = compute_config_hash(payload)
            record = DropzonePolicyRecord(
                policy_id=policy_id,
                version=int(item.get("version", 1)),
                status=str(item.get("status", "active")),
                config_hash=config_hash,
                payload=payload,
                updated_utc=now_utc,
                author=str(item.get("author", "dropzone-seed")),
                change_note=str(item.get("change_note", "Initial seed policy")),
            )
            self._fallback_policies[policy_id] = record

        if self.wal_store.read_only_fallback:
            return

        with self.wal_store.write_transaction() as conn:
            existing = conn.execute("SELECT COUNT(*) AS cnt FROM dropzone_policies").fetchone()
            if existing is not None and int(existing["cnt"]) > 0:
                return
            for record in self._fallback_policies.values():
                payload_json = json.dumps(record.payload, sort_keys=True, separators=(",", ":"))
                conn.execute(
                    """
                    INSERT INTO dropzone_policies
                        (policy_id, version, status, config_hash, payload_json, updated_utc, author, change_note)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.policy_id,
                        record.version,
                        record.status,
                        record.config_hash,
                        payload_json,
                        record.updated_utc,
                        record.author,
                        record.change_note,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO dropzone_policy_revisions
                        (policy_id, version, status, config_hash, payload_json, updated_utc, author, change_note)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.policy_id,
                        record.version,
                        record.status,
                        record.config_hash,
                        payload_json,
                        record.updated_utc,
                        record.author,
                        record.change_note,
                    ),
                )

    def _row_to_record(self, row: Any) -> DropzonePolicyRecord:
        return DropzonePolicyRecord(
            policy_id=str(row["policy_id"]),
            version=int(row["version"]),
            status=str(row["status"]),
            config_hash=str(row["config_hash"]),
            payload=json.loads(str(row["payload_json"])),
            updated_utc=int(row["updated_utc"]),
            author=str(row["author"]),
            change_note=str(row["change_note"]),
        )

    def list_policies(self) -> tuple[DropzonePolicyRecord, ...]:
        if self.wal_store.read_only_fallback:
            return tuple(
                self._fallback_policies[k] for k in sorted(self._fallback_policies.keys())
            )
        with self.wal_store.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT policy_id, version, status, config_hash, payload_json, updated_utc, author, change_note
                FROM dropzone_policies
                ORDER BY policy_id ASC
                """
            ).fetchall()
        return tuple(self._row_to_record(r) for r in rows)

    def get_active_policy(self, policy_id: str | None = None) -> DropzonePolicyRecord:
        policies = self.list_policies()
        if not policies:
            raise PolicyVaultError("No dropzone policies found in vault")
        if policy_id is not None:
            for item in policies:
                if item.policy_id == policy_id:
                    return item
            raise PolicyVaultError(f"Policy '{policy_id}' not found")
        for item in policies:
            if item.status == "active":
                return item
        return policies[0]

    def list_revisions(self, policy_id: str) -> tuple[DropzonePolicyRecord, ...]:
        if self.wal_store.read_only_fallback:
            item = self._fallback_policies.get(policy_id)
            return (item,) if item is not None else ()
        with self.wal_store.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT policy_id, version, status, config_hash, payload_json, updated_utc, author, change_note
                FROM dropzone_policy_revisions
                WHERE policy_id = ?
                ORDER BY version ASC
                """,
                (policy_id,),
            ).fetchall()
        return tuple(self._row_to_record(r) for r in rows)

    def broadcast_invalidation(
        self,
        *,
        policy_id: str,
        version: int,
        config_hash: str,
        reason: str,
    ) -> PolicyBroadcastSummary:
        notified: list[str] = []
        for mod_name, hook in sorted(self._invalidation_hooks.items()):
            hook(config_hash, reason)
            notified.append(mod_name)
        summary = PolicyBroadcastSummary(
            policy_id=policy_id,
            version=version,
            config_hash=config_hash,
            reason=reason,
            notified_modules=tuple(notified),
        )
        self.broadcast_history.append(summary)
        return summary

    def publish_policy(
        self,
        *,
        policy_id: str,
        expected_version: int,
        payload: Mapping[str, Any],
        author: str = "ground-control",
        change_note: str = "policy_publish",
        status: str = "active",
    ) -> tuple[DropzonePolicyRecord, PolicyBroadcastSummary]:
        """Atomically updates or creates a policy under BEGIN IMMEDIATE optimistic locking."""
        if self.wal_store.read_only_fallback:
            raise ReadOnlyVaultError(
                f"Vault is in read-only fallback mode ({self.wal_store.fallback_reason}); publish rejected"
            )
        if not payload:
            raise PolicyVaultError("Policy payload cannot be empty")
        normalized_payload = dict(payload)
        config_hash = compute_config_hash(normalized_payload)
        payload_json = json.dumps(normalized_payload, sort_keys=True, separators=(",", ":"))
        now_utc = int(time.time())

        with self.wal_store.write_transaction() as conn:
            if expected_version == 0:
                existing = conn.execute(
                    "SELECT version FROM dropzone_policies WHERE policy_id = ?", (policy_id,)
                ).fetchone()
                if existing is not None:
                    raise OptimisticLockConflictError(
                        f"Policy '{policy_id}' already exists at version {existing['version']}, expected 0"
                    )
                new_version = 1
                conn.execute(
                    """
                    INSERT INTO dropzone_policies
                        (policy_id, version, status, config_hash, payload_json, updated_utc, author, change_note)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (policy_id, new_version, status, config_hash, payload_json, now_utc, author, change_note),
                )
            else:
                new_version = expected_version + 1
                cur = conn.execute(
                    """
                    UPDATE dropzone_policies
                    SET version = ?, status = ?, config_hash = ?, payload_json = ?,
                        updated_utc = ?, author = ?, change_note = ?
                    WHERE policy_id = ? AND version = ?
                    """,
                    (
                        new_version,
                        status,
                        config_hash,
                        payload_json,
                        now_utc,
                        author,
                        change_note,
                        policy_id,
                        expected_version,
                    ),
                )
                if cur.rowcount != 1:
                    row = conn.execute(
                        "SELECT version FROM dropzone_policies WHERE policy_id = ?", (policy_id,)
                    ).fetchone()
                    actual = int(row["version"]) if row is not None else None
                    raise OptimisticLockConflictError(
                        f"Optimistic lock conflict for '{policy_id}': expected v{expected_version}, actual={actual}"
                    )

            conn.execute(
                """
                INSERT INTO dropzone_policy_revisions
                    (policy_id, version, status, config_hash, payload_json, updated_utc, author, change_note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (policy_id, new_version, status, config_hash, payload_json, now_utc, author, change_note),
            )

        record = DropzonePolicyRecord(
            policy_id=policy_id,
            version=new_version,
            status=status,
            config_hash=config_hash,
            payload=normalized_payload,
            updated_utc=now_utc,
            author=author,
            change_note=change_note,
        )
        broadcast = self.broadcast_invalidation(
            policy_id=policy_id,
            version=new_version,
            config_hash=config_hash,
            reason=f"publish:{status}:v{new_version}",
        )
        return record, broadcast

    def rollback_policy(
        self,
        *,
        policy_id: str,
        target_version: int,
        expected_current_version: int,
        author: str = "ground-control",
        change_note: str | None = None,
    ) -> tuple[DropzonePolicyRecord, PolicyBroadcastSummary]:
        """Rolls back a policy to target_version using BEGIN IMMEDIATE optimistic lock."""
        if self.wal_store.read_only_fallback:
            raise ReadOnlyVaultError(
                f"Vault is in read-only fallback mode ({self.wal_store.fallback_reason}); rollback rejected"
            )
        with self.wal_store.read_connection() as conn:
            rev = conn.execute(
                """
                SELECT payload_json FROM dropzone_policy_revisions
                WHERE policy_id = ? AND version = ?
                """,
                (policy_id, target_version),
            ).fetchone()
        if rev is None:
            raise PolicyVaultError(f"Revision v{target_version} not found for policy '{policy_id}'")
        restored_payload = json.loads(str(rev["payload_json"]))
        note = change_note or f"rollback_to_v{target_version}"
        record, broadcast = self.publish_policy(
            policy_id=policy_id,
            expected_version=expected_current_version,
            payload=restored_payload,
            author=author,
            change_note=note,
            status="active",
        )
        return record, broadcast

    def trip_degraded_policy(
        self,
        *,
        policy_id: str,
        expected_version: int,
        reason: str = "telemetry_anomaly_trip",
        author: str = "safety-circuit",
    ) -> tuple[DropzonePolicyRecord, PolicyBroadcastSummary]:
        """Hardens policy thresholds under degraded telemetry and invalidates downstream caches."""
        current = self.get_active_policy(policy_id)
        hardened = copy.deepcopy(current.payload)
        hardened["temperature"] = max(1.5, float(hardened.get("temperature", 1.25)))
        hardened["energy_ood_threshold"] = min(1.8, float(hardened.get("energy_ood_threshold", 2.40)))
        hardened["max_per_surface_in_window"] = 1
        return self.publish_policy(
            policy_id=policy_id,
            expected_version=expected_version,
            payload=hardened,
            author=author,
            change_note=f"degraded_trip:{reason}",
            status="canary",
        )
