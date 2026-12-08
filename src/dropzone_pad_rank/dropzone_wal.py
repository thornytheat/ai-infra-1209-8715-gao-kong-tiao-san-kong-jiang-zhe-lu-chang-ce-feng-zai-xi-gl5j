"""SQLite WAL persistence engine with BEGIN IMMEDIATE transactions and read-only fallback."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Iterator


class WalStorageError(RuntimeError):
    """Base error for dropzone WAL persistence operations."""


class WalReadOnlyError(WalStorageError):
    """Raised when a write operation is attempted while storage is in read-only fallback."""


@dataclass(frozen=True)
class WalRuntimeStatus:
    """Snapshot of the active SQLite WAL storage state."""

    db_path: str
    read_only_fallback: bool
    journal_mode: str
    fallback_reason: str | None = None


SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS dropzone_policies (
        policy_id TEXT PRIMARY KEY,
        version INTEGER NOT NULL,
        status TEXT NOT NULL,
        config_hash TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        updated_utc INTEGER NOT NULL,
        author TEXT NOT NULL,
        change_note TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS dropzone_policy_revisions (
        policy_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        status TEXT NOT NULL,
        config_hash TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        updated_utc INTEGER NOT NULL,
        author TEXT NOT NULL,
        change_note TEXT NOT NULL,
        PRIMARY KEY (policy_id, version)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chute_rank_journal (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        prev_hash TEXT NOT NULL,
        entry_hash TEXT NOT NULL UNIQUE,
        event_type TEXT NOT NULL,
        config_hash TEXT NOT NULL,
        request_id TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_utc INTEGER NOT NULL
    )
    """,
)


class DropzoneWalStore:
    """Manages SQLite WAL connections, schema bootstrap, and non-writable fallback."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.read_only_fallback = False
        self.fallback_reason: str | None = None
        self.journal_mode = "memory"
        self._bootstrap()

    def _bootstrap(self) -> None:
        try:
            parent = self.db_path.parent
            if parent.exists() and not parent.is_dir():
                raise NotADirectoryError(f"Parent path is a regular file: {parent}")
            parent.mkdir(parents=True, exist_ok=True)
            if self.db_path.exists() and self.db_path.is_dir():
                raise IsADirectoryError(f"DB target is a directory: {self.db_path}")
            conn = self._open_raw_connection()
            try:
                mode_row = conn.execute("PRAGMA journal_mode=WAL").fetchone()
                self.journal_mode = str(mode_row[0]).lower() if mode_row else "wal"
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA busy_timeout=5000")
                conn.execute("BEGIN IMMEDIATE")
                for stmt in SCHEMA_STATEMENTS:
                    conn.execute(stmt)
                conn.commit()
            finally:
                conn.close()
        except (OSError, sqlite3.Error) as exc:
            self.read_only_fallback = True
            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            self.journal_mode = "read_only_fallback"

    def _open_raw_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def status(self) -> WalRuntimeStatus:
        return WalRuntimeStatus(
            db_path=str(self.db_path),
            read_only_fallback=self.read_only_fallback,
            journal_mode=self.journal_mode,
            fallback_reason=self.fallback_reason,
        )

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Opens a read-only or standard WAL connection; raises WalReadOnlyError if DB file unavailable."""
        if self.read_only_fallback:
            raise WalReadOnlyError(self.fallback_reason or "Storage is in read-only fallback mode")
        conn = self._open_raw_connection()
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            yield conn
        finally:
            conn.close()

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Executes an explicit BEGIN IMMEDIATE transaction with automatic commit/rollback."""
        if self.read_only_fallback:
            raise WalReadOnlyError(self.fallback_reason or "Cannot write in read-only fallback mode")
        conn = self._open_raw_connection()
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
