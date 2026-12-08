"""SHA-256 hash-chain audit journal backed by SQLite WAL with atomic file export."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping

from ..dropzone_wal import DropzoneWalStore
from .contracts import (
    GENESIS_HASH,
    ChainVerificationResult,
    ChuteJournalError,
    JournalEntry,
    JournalExportResult,
)


def compute_entry_hash(
    *,
    seq: int,
    prev_hash: str,
    event_type: str,
    config_hash: str,
    request_id: str,
    created_utc: int,
    payload_json: str,
) -> str:
    """Computes deterministic SHA-256 link digest for a journal entry."""
    canonical = f"{seq}|{prev_hash}|{event_type}|{config_hash}|{request_id}|{created_utc}|{payload_json}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_JOURNAL_CACHE_STATE: dict[str, Any] = {
    "head_hash": None,
    "active_config_hash": "",
    "invalidations": [],
}


def invalidate_cache(new_config_hash: str, reason: str = "policy_updated") -> int:
    """Resets cached journal head digest and records the new active config_hash."""
    cleared = 1 if _JOURNAL_CACHE_STATE["head_hash"] is not None else 0
    _JOURNAL_CACHE_STATE["head_hash"] = None
    _JOURNAL_CACHE_STATE["active_config_hash"] = str(new_config_hash)
    _JOURNAL_CACHE_STATE["invalidations"].append(
        {"new_config_hash": str(new_config_hash), "reason": str(reason)}
    )
    return cleared


class ChuteRankJournalService:
    """Persists ranking audit trails in a SHA-256 hash chain with atomic export."""

    def __init__(self, wal_store: DropzoneWalStore) -> None:
        self.wal_store = wal_store
        self._memory_entries: list[JournalEntry] = []
        self._cached_head_hash: str | None = None
        self.active_config_hash: str = ""
        self.invalidation_events: list[dict[str, str]] = []

    def invalidate_cache(self, new_config_hash: str, reason: str = "policy_updated") -> int:
        cleared = 1 if self._cached_head_hash is not None else 0
        self._cached_head_hash = None
        self.active_config_hash = str(new_config_hash)
        self.invalidation_events.append(
            {"new_config_hash": str(new_config_hash), "reason": str(reason)}
        )
        invalidate_cache(new_config_hash, reason=reason)
        return cleared

    def _current_head(self) -> tuple[int, str]:
        if self.wal_store.read_only_fallback:
            if not self._memory_entries:
                return 0, GENESIS_HASH
            last = self._memory_entries[-1]
            return last.seq, last.entry_hash
        with self.wal_store.read_connection() as conn:
            row = conn.execute(
                "SELECT seq, entry_hash FROM chute_rank_journal ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return 0, GENESIS_HASH
            return int(row["seq"]), str(row["entry_hash"])

    def append_event(
        self,
        *,
        event_type: str,
        config_hash: str,
        request_id: str,
        payload: Mapping[str, Any],
        created_utc: int | None = None,
    ) -> JournalEntry:
        ts = int(time.time()) if created_utc is None else int(created_utc)
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

        if self.wal_store.read_only_fallback:
            last_seq, prev_hash = self._current_head()
            seq = last_seq + 1
            entry_hash = compute_entry_hash(
                seq=seq,
                prev_hash=prev_hash,
                event_type=event_type,
                config_hash=config_hash,
                request_id=request_id,
                created_utc=ts,
                payload_json=payload_json,
            )
            entry = JournalEntry(
                seq=seq,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
                event_type=event_type,
                config_hash=config_hash,
                request_id=request_id,
                payload_json=payload_json,
                created_utc=ts,
            )
            self._memory_entries.append(entry)
            self._cached_head_hash = entry_hash
            _JOURNAL_CACHE_STATE["head_hash"] = entry_hash
            return entry

        with self.wal_store.write_transaction() as conn:
            last_row = conn.execute(
                "SELECT seq, entry_hash FROM chute_rank_journal ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            seq_row = conn.execute(
                "SELECT seq FROM sqlite_sequence WHERE name = 'chute_rank_journal'"
            ).fetchone()
            last_seq = int(last_row["seq"]) if last_row is not None else 0
            seq_counter = int(seq_row["seq"]) if seq_row is not None else 0
            next_seq = max(last_seq, seq_counter) + 1
            prev_hash = str(last_row["entry_hash"]) if last_row is not None else GENESIS_HASH
            entry_hash = compute_entry_hash(
                seq=next_seq,
                prev_hash=prev_hash,
                event_type=event_type,
                config_hash=config_hash,
                request_id=request_id,
                created_utc=ts,
                payload_json=payload_json,
            )
            conn.execute(
                """
                INSERT INTO chute_rank_journal
                    (seq, prev_hash, entry_hash, event_type, config_hash, request_id, payload_json, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (next_seq, prev_hash, entry_hash, event_type, config_hash, request_id, payload_json, ts),
            )
            self._cached_head_hash = entry_hash
            _JOURNAL_CACHE_STATE["head_hash"] = entry_hash
            return JournalEntry(
                seq=next_seq,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
                event_type=event_type,
                config_hash=config_hash,
                request_id=request_id,
                payload_json=payload_json,
                created_utc=ts,
            )

    def list_entries(self, *, limit: int = 100) -> tuple[JournalEntry, ...]:
        if self.wal_store.read_only_fallback:
            return tuple(self._memory_entries[-max(1, limit) :])
        with self.wal_store.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT seq, prev_hash, entry_hash, event_type, config_hash, request_id, payload_json, created_utc
                FROM chute_rank_journal
                ORDER BY seq ASC
                """
            ).fetchall()
        entries = [
            JournalEntry(
                seq=int(r["seq"]),
                prev_hash=str(r["prev_hash"]),
                entry_hash=str(r["entry_hash"]),
                event_type=str(r["event_type"]),
                config_hash=str(r["config_hash"]),
                request_id=str(r["request_id"]),
                payload_json=str(r["payload_json"]),
                created_utc=int(r["created_utc"]),
            )
            for r in rows
        ]
        return tuple(entries[-max(1, limit) :]) if limit > 0 else tuple(entries)

    def verify_hash_chain(self) -> ChainVerificationResult:
        entries = self.list_entries(limit=0)
        if not entries:
            return ChainVerificationResult(valid=True, entry_count=0, head_hash=GENESIS_HASH)
        expected_prev = GENESIS_HASH
        for entry in entries:
            if entry.prev_hash != expected_prev:
                return ChainVerificationResult(
                    valid=False,
                    entry_count=len(entries),
                    head_hash=entries[-1].entry_hash,
                    broken_seq=entry.seq,
                    failure_reason=f"prev_hash mismatch at seq {entry.seq}",
                )
            recomputed = compute_entry_hash(
                seq=entry.seq,
                prev_hash=entry.prev_hash,
                event_type=entry.event_type,
                config_hash=entry.config_hash,
                request_id=entry.request_id,
                created_utc=entry.created_utc,
                payload_json=entry.payload_json,
            )
            if entry.entry_hash != recomputed:
                return ChainVerificationResult(
                    valid=False,
                    entry_count=len(entries),
                    head_hash=entries[-1].entry_hash,
                    broken_seq=entry.seq,
                    failure_reason=f"entry_hash tamper detected at seq {entry.seq}",
                )
            expected_prev = entry.entry_hash
        return ChainVerificationResult(
            valid=True,
            entry_count=len(entries),
            head_hash=entries[-1].entry_hash,
        )

    def export_journal_atomic(self, destination: str | Path) -> JournalExportResult:
        """Exports the verified journal via temp file + flush + os.fsync + os.replace."""
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        entries = self.list_entries(limit=0)
        verification = self.verify_hash_chain()
        export_doc = {
            "exported_utc": int(time.time()),
            "active_config_hash": self.active_config_hash,
            "verification": {
                "valid": verification.valid,
                "entry_count": verification.entry_count,
                "head_hash": verification.head_hash,
                "broken_seq": verification.broken_seq,
                "failure_reason": verification.failure_reason,
            },
            "entries": [
                {
                    "seq": e.seq,
                    "prev_hash": e.prev_hash,
                    "entry_hash": e.entry_hash,
                    "event_type": e.event_type,
                    "config_hash": e.config_hash,
                    "request_id": e.request_id,
                    "payload": json.loads(e.payload_json),
                    "created_utc": e.created_utc,
                }
                for e in entries
            ],
        }
        encoded = (json.dumps(export_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                tmp_file.write(encoded)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        except OSError as exc:
            raise ChuteJournalError(f"Atomic journal export failed for '{target}': {exc}") from exc
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        return JournalExportResult(
            export_path=str(target),
            entry_count=len(entries),
            head_hash=verification.head_hash,
            chain_valid=verification.valid,
            bytes_written=len(encoded),
        )
