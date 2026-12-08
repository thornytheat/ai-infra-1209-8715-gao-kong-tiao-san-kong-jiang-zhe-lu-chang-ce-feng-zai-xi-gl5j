"""End-to-end tests covering CLI, ThreadingHTTPServer, dirty telemetry, and cache propagation."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from dropzone_pad_rank import cli
from dropzone_pad_rank.dispatcher import DropzoneDispatcher
from dropzone_pad_rank.server import create_server


class TestEndToEndDropzonePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.project_root = Path(__file__).resolve().parents[1]
        self.config_dir = self.project_root / "configs"
        self.sample_dir = self.project_root / "sample_data"

    def _http_json(self, url: str, *, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_cli_demo_exits_zero_and_passes_eval_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(
                    [
                        "--db-path",
                        str(Path(tmp) / "cli_demo.sqlite3"),
                        "--config-dir",
                        str(self.config_dir),
                        "--sample-dir",
                        str(self.sample_dir),
                        "demo",
                    ]
                )
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["eval_report"]["passed"])
            self.assertEqual(out["eval_report"]["crosswind_compliance_rate"], 1.0)
            excluded_ids = {item["pad_id"] for item in out["excluded_windows"]}
            self.assertIn("PAD-GRAVEL-GOLF", excluded_ids)
            self.assertIn("PAD-PEA-HOTEL", excluded_ids)
            self.assertTrue(out["journal_export"]["chain_valid"])

    def test_cli_degraded_handles_dirty_text_offsets_and_ood(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(
                    [
                        "--db-path",
                        str(Path(tmp) / "cli_deg.sqlite3"),
                        "--config-dir",
                        str(self.config_dir),
                        "--sample-dir",
                        str(self.sample_dir),
                        "degraded",
                    ]
                )
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            sortie = out["sortie_result"]
            self.assertEqual(sortie["jumper"]["callsign"], "SKY-09")
            self.assertEqual(sortie["jumper"]["license_tier"], "C" if False else "B")
            ood_ids = {item["pad_id"] for item in sortie["ood_rejected"]}
            self.assertIn("PAD-OOD-MICROBURST", ood_ids)
            excl_ids = {item["pad_id"] for item in sortie["excluded_windows"]}
            self.assertIn("PAD-EXCLUDED-START", excl_ids)
            self.assertNotIn("PAD-OFFSET-SAND", excl_ids)
            self.assertTrue(out["journal_verification"]["valid"])

    def test_http_server_health_routes_rerank_and_eval_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dispatcher = DropzoneDispatcher(
                db_path=Path(tmp) / "http.sqlite3",
                config_dir=self.config_dir,
                sample_dir=self.sample_dir,
                export_dir=Path(tmp) / "exports",
            )
            server = create_server("127.0.0.1", 0, dispatcher=dispatcher)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                st_h, health = self._http_json(f"{base}/healthz")
                self.assertEqual(st_h, 200)
                self.assertEqual(health["status"], "ok")

                st_r, routes = self._http_json(f"{base}/routes")
                self.assertEqual(st_r, 200)
                self.assertGreaterEqual(len(routes["routes"]), 8)

                sortie = json.loads((self.sample_dir / "dropzone_sortie_batch.json").read_text(encoding="utf-8"))
                truth = json.loads((self.sample_dir / "eval_ground_truth.json").read_text(encoding="utf-8"))
                st_rr, reranked = self._http_json(f"{base}/api/dropzone/rerank", method="POST", body=sortie)
                self.assertEqual(st_rr, 200)
                self.assertGreaterEqual(len(reranked["ranked_pads"]), 5)

                st_ev, evaluated = self._http_json(
                    f"{base}/api/dropzone/eval",
                    method="POST",
                    body={"sortie": sortie, "truth": truth},
                )
                self.assertEqual(st_ev, 200)
                self.assertTrue(evaluated["eval_report"]["passed"])

                st_j, journal = self._http_json(f"{base}/api/dropzone/journal")
                self.assertEqual(st_j, 200)
                self.assertTrue(journal["verification"]["valid"])
                self.assertEqual(journal["verification"]["entry_count"], 2)
            finally:
                server.shutdown()
                server.server_close()

    def test_http_policy_publish_conflict_rollback_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dispatcher = DropzoneDispatcher(
                db_path=Path(tmp) / "policy_http.sqlite3",
                config_dir=self.config_dir,
                sample_dir=self.sample_dir,
                export_dir=Path(tmp) / "exports",
            )
            server = create_server("127.0.0.1", 0, dispatcher=dispatcher)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                st_p, pol_res = self._http_json(f"{base}/api/dropzone/policies")
                self.assertEqual(st_p, 200)
                active = pol_res["policies"][0]
                v1_hash = active["config_hash"]

                new_payload = dict(active["payload"])
                new_payload["top_k"] = 4
                st_pub, pub_res = self._http_json(
                    f"{base}/api/dropzone/policies/publish",
                    method="POST",
                    body={
                        "policy_id": active["policy_id"],
                        "expected_version": 1,
                        "payload": new_payload,
                        "author": "e2e-tester",
                    },
                )
                self.assertEqual(st_pub, 200)
                self.assertEqual(pub_res["policy"]["version"], 2)
                self.assertEqual(len(pub_res["broadcast"]["notified_modules"]), 3)
                self.assertEqual(
                    dispatcher.journal_service.active_config_hash,
                    pub_res["policy"]["config_hash"],
                )

                # Stale version conflict returns 409 Conflict
                st_conflict, _ = self._http_json(
                    f"{base}/api/dropzone/policies/publish",
                    method="POST",
                    body={
                        "policy_id": active["policy_id"],
                        "expected_version": 1,
                        "payload": new_payload,
                    },
                )
                self.assertEqual(st_conflict, 409)

                # Rollback back to version 1
                st_rb, rb_res = self._http_json(
                    f"{base}/api/dropzone/policies/rollback",
                    method="POST",
                    body={
                        "policy_id": active["policy_id"],
                        "target_version": 1,
                        "expected_current_version": 2,
                    },
                )
                self.assertEqual(st_rb, 200)
                self.assertEqual(rb_res["policy"]["version"], 3)
                self.assertEqual(rb_res["policy"]["config_hash"], v1_hash)
            finally:
                server.shutdown()
                server.server_close()

    def test_http_readonly_blocker_fallback_serves_rerank_and_returns_503_on_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "blocker"
            blocker.write_text("x", encoding="utf-8")
            dispatcher = DropzoneDispatcher(
                db_path=blocker / "nested.sqlite",
                config_dir=self.config_dir,
                sample_dir=self.sample_dir,
                export_dir=Path(tmp) / "exports",
            )
            server = create_server("127.0.0.1", 0, dispatcher=dispatcher)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                st_h, health = self._http_json(f"{base}/healthz")
                self.assertEqual(st_h, 200)
                self.assertEqual(health["status"], "degraded_readonly")
                self.assertTrue(health["wal"]["read_only_fallback"])

                sortie = json.loads((self.sample_dir / "dropzone_sortie_batch.json").read_text(encoding="utf-8"))
                st_rr, reranked = self._http_json(f"{base}/api/dropzone/rerank", method="POST", body=sortie)
                self.assertEqual(st_rr, 200)
                self.assertGreaterEqual(len(reranked["ranked_pads"]), 5)

                st_pub, _ = self._http_json(
                    f"{base}/api/dropzone/policies/publish",
                    method="POST",
                    body={
                        "policy_id": "dz-dispatch-default",
                        "expected_version": 1,
                        "payload": {"top_k": 5},
                    },
                )
                self.assertEqual(st_pub, 503)
            finally:
                server.shutdown()
                server.server_close()

    def test_cli_rerank_and_policy_list_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cli_ops.sqlite3"
            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                rc1 = cli.main(
                    [
                        "--db-path",
                        str(db),
                        "--config-dir",
                        str(self.config_dir),
                        "--sample-dir",
                        str(self.sample_dir),
                        "rerank",
                        "--input",
                        str(self.sample_dir / "dropzone_sortie_batch.json"),
                    ]
                )
            self.assertEqual(rc1, 0)
            rerank_out = json.loads(buf1.getvalue())
            self.assertEqual(rerank_out["sortie_id"], "SORTIE-20261207-A1")

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = cli.main(
                    [
                        "--db-path",
                        str(db),
                        "--config-dir",
                        str(self.config_dir),
                        "--sample-dir",
                        str(self.sample_dir),
                        "policy",
                        "list",
                    ]
                )
            self.assertEqual(rc2, 0)
            pol_out = json.loads(buf2.getvalue())
            self.assertEqual(pol_out["policies"][0]["policy_id"], "dz-dispatch-default")
