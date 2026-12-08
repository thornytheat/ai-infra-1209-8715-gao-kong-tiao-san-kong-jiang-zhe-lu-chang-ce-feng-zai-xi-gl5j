"""Standard-library ThreadingHTTPServer API for dropzone pad ranking and policies."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from typing import Any
from urllib.parse import urlparse

from .dispatcher import DropzoneDispatcher
from .dropzone_policy_vault.contracts import (
    OptimisticLockConflictError,
    PolicyVaultError,
    ReadOnlyVaultError,
)
from .jumper_pref_prep.contracts import JumperPrepError

ROUTE_INVENTORY: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness, WAL mode, active policy hash"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/dropzone/policies", "summary": "List dropzone policies"},
    {"method": "POST", "path": "/api/dropzone/policies/publish", "summary": "Publish policy with optimistic lock"},
    {"method": "POST", "path": "/api/dropzone/policies/rollback", "summary": "Rollback policy to revision"},
    {"method": "POST", "path": "/api/dropzone/rerank", "summary": "Rank, scatter, and crosswind-rerank pads"},
    {"method": "GET", "path": "/api/dropzone/journal", "summary": "Inspect hash-chained audit journal"},
    {"method": "POST", "path": "/api/dropzone/eval", "summary": "Evaluate sortie ranking quality & safety"},
)


class DropzoneHttpHandler(BaseHTTPRequestHandler):
    """HTTP request handler dispatching JSON APIs to DropzoneDispatcher."""

    dispatcher: DropzoneDispatcher

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length", "0")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length header: {length_header}") from exc
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/healthz":
                self._send_json(HTTPStatus.OK, self.dispatcher.health_snapshot())
            elif path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_INVENTORY)})
            elif path == "/api/dropzone/policies":
                policies = [asdict(p) for p in self.dispatcher.policy_vault.list_policies()]
                self._send_json(HTTPStatus.OK, {"policies": policies})
            elif path == "/api/dropzone/journal":
                entries = [asdict(e) for e in self.dispatcher.journal_service.list_entries(limit=100)]
                verification = asdict(self.dispatcher.journal_service.verify_hash_chain())
                self._send_json(
                    HTTPStatus.OK,
                    {"verification": verification, "entries": entries},
                )
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET path: {path}"})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
            if path == "/api/dropzone/rerank":
                policy_id = body.get("policy_id")
                result = self.dispatcher.rerank_sortie(body, policy_id=policy_id)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/dropzone/policies/publish":
                result = self.dispatcher.publish_policy(
                    policy_id=str(body["policy_id"]),
                    expected_version=int(body["expected_version"]),
                    payload=body["payload"],
                    author=str(body.get("author", "http-operator")),
                    change_note=str(body.get("change_note", "http_publish")),
                    status=str(body.get("status", "active")),
                )
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/dropzone/policies/rollback":
                result = self.dispatcher.rollback_policy(
                    policy_id=str(body["policy_id"]),
                    target_version=int(body["target_version"]),
                    expected_current_version=int(body["expected_current_version"]),
                    author=str(body.get("author", "http-operator")),
                    change_note=body.get("change_note"),
                )
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/dropzone/eval":
                sortie_payload = body.get("sortie")
                eval_payload = body.get("truth") or body.get("eval")
                if not isinstance(sortie_payload, dict) or not isinstance(eval_payload, dict):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "POST /api/dropzone/eval requires 'sortie' and 'truth' objects"},
                    )
                    return
                result = self.dispatcher.evaluate_sortie(sortie_payload, eval_payload)
                self._send_json(HTTPStatus.OK, result)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST path: {path}"})
        except OptimisticLockConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except ReadOnlyVaultError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        except (KeyError, ValueError, JumperPrepError, PolicyVaultError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    dispatcher: DropzoneDispatcher | None = None,
) -> ThreadingHTTPServer:
    active_dispatcher = dispatcher or DropzoneDispatcher()

    class BoundDropzoneHandler(DropzoneHttpHandler):
        pass

    BoundDropzoneHandler.dispatcher = active_dispatcher
    return ThreadingHTTPServer((host, port), BoundDropzoneHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dropzone pad rank ThreadingHTTPServer")
    parser.add_argument("--host", default=os.environ.get("DROPZONE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DROPZONE_PORT", "8000")))
    parser.add_argument("--db-path", default=None)
    args = parser.parse_args()

    dispatcher = DropzoneDispatcher(db_path=args.db_path)
    httpd = create_server(args.host, args.port, dispatcher=dispatcher)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
