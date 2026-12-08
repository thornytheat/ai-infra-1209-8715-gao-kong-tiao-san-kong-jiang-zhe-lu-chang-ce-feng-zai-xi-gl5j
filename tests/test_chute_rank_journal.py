"""Unit tests for chute_rank_journal SHA-256 hash chain and atomic JSON export."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from dropzone_pad_rank.chute_rank_journal.contracts import GENESIS_HASH, ChuteJournalError
from dropzone_pad_rank.chute_rank_journal.service import ChuteRankJournalService
from dropzone_pad_rank.dropzone_wal import DropzoneWalStore


class TestChuteRankJournal(unittest.TestCase):
    def test_append_builds_valid_sha256_hash_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal = DropzoneWalStore(Path(tmp) / "journal.sqlite3")
            svc = ChuteRankJournalService(wal)
            e1 = svc.append_event(
                event_type="sortie_reranked",
                config_hash="cfg-1",
                request_id="REQ-1",
                payload={"ranked": ["PAD-A"]},
                created_utc=1733580001,
            )
            e2 = svc.append_event(
                event_type="sortie_reranked",
                config_hash="cfg-1",
                request_id="REQ-2",
                payload={"ranked": ["PAD-B"]},
                created_utc=1733580002,
            )
            self.assertEqual(e1.prev_hash, GENESIS_HASH)
            self.assertEqual(e2.prev_hash, e1.entry_hash)
            check = svc.verify_hash_chain()
            self.assertTrue(check.valid)
            self.assertEqual(check.entry_count, 2)
            self.assertEqual(check.head_hash, e2.entry_hash)

    def test_tamper_detection_catches_modified_payload_in_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal = DropzoneWalStore(Path(tmp) / "tamper.sqlite3")
            svc = ChuteRankJournalService(wal)
            svc.append_event(
                event_type="sortie_reranked",
                config_hash="cfg-1",
                request_id="REQ-1",
                payload={"ranked": ["PAD-A"]},
                created_utc=1733580010,
            )
            with wal.write_transaction() as conn:
                conn.execute(
                    "UPDATE chute_rank_journal SET payload_json = ? WHERE seq = 1",
                    ('{"ranked":["TAMPERED"]}',),
                )
            check = svc.verify_hash_chain()
            self.assertFalse(check.valid)
            self.assertEqual(check.broken_seq, 1)

    def test_atomic_export_writes_valid_json_without_leftover_temps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wal = DropzoneWalStore(tmp_dir / "export.sqlite3")
            svc = ChuteRankJournalService(wal)
            svc.append_event(
                event_type="policy_published",
                config_hash="cfg-9",
                request_id="dz:v2",
                payload={"version": 2},
                created_utc=1733580020,
            )
            dest = tmp_dir / "exports" / "audit.json"
            res = svc.export_journal_atomic(dest)
            self.assertTrue(dest.is_file())
            self.assertTrue(res.chain_valid)
            self.assertEqual(res.entry_count, 1)
            loaded = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["entries"]), 1)
            leftovers = [p for p in dest.parent.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_readonly_fallback_maintains_in_memory_hash_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "blocker"
            blocker.write_text("x", encoding="utf-8")
            wal = DropzoneWalStore(blocker / "journal.sqlite3")
            svc = ChuteRankJournalService(wal)
            e1 = svc.append_event(
                event_type="sortie_reranked",
                config_hash="cfg-ro",
                request_id="REQ-RO",
                payload={"ok": True},
                created_utc=1733580030,
            )
            check = svc.verify_hash_chain()
            self.assertTrue(check.valid)
            self.assertEqual(check.head_hash, e1.entry_hash)

    def test_invalidate_cache_resets_head_and_tracks_config_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal = DropzoneWalStore(Path(tmp) / "inv.sqlite3")
            svc = ChuteRankJournalService(wal)
            svc.append_event(
                event_type="sortie_reranked",
                config_hash="cfg-old",
                request_id="REQ-1",
                payload={"ok": True},
            )
            cleared = svc.invalidate_cache("cfg-new", reason="publish:v2")
            self.assertEqual(cleared, 1)
            self.assertEqual(svc.active_config_hash, "cfg-new")
            self.assertEqual(svc.invalidation_events[-1]["reason"], "publish:v2")

    def test_atomic_export_raises_journal_error_on_blocked_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wal = DropzoneWalStore(tmp_dir / "err.sqlite3")
            svc = ChuteRankJournalService(wal)
            blocker_dir = tmp_dir / "dir_as_file"
            blocker_dir.mkdir()
            with self.assertRaises(ChuteJournalError):
                svc.export_journal_atomic(blocker_dir)
