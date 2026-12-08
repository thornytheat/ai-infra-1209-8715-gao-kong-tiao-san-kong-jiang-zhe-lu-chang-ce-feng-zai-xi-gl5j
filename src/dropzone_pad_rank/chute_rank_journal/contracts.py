"""Contracts for SHA-256 hash-chained ranking journal and atomic export."""

from __future__ import annotations

from dataclasses import dataclass

GENESIS_HASH = "0" * 64


class ChuteJournalError(RuntimeError):
    """Raised when hash-chain verification or atomic journal export fails."""


@dataclass(frozen=True)
class JournalEntry:
    """Immutable SHA-256 hash-linked audit record for a sortie ranking or policy event."""

    seq: int
    prev_hash: str
    entry_hash: str
    event_type: str
    config_hash: str
    request_id: str
    payload_json: str
    created_utc: int


@dataclass(frozen=True)
class ChainVerificationResult:
    """Result of full SHA-256 hash-chain continuity audit."""

    valid: bool
    entry_count: int
    head_hash: str
    broken_seq: int | None = None
    failure_reason: str | None = None


@dataclass(frozen=True)
class JournalExportResult:
    """Metadata produced after an atomic temp + fsync + os.replace journal export."""

    export_path: str
    entry_count: int
    head_hash: str
    chain_valid: bool
    bytes_written: int
