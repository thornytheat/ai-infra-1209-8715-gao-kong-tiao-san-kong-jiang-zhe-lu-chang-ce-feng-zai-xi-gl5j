"""Command-line interface for dropzone landing pad ranking and policy management."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence

from .dispatcher import DropzoneDispatcher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dropzone-pad-rank",
        description="Skydiving dropzone landing-pad diversity & crosswind rerank CLI",
    )
    parser.add_argument("--db-path", default=None, help="Override SQLite WAL database path")
    parser.add_argument("--config-dir", default=None, help="Override config directory")
    parser.add_argument("--sample-dir", default=None, help="Override sample_data directory")

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("demo", help="Run standard dropzone sortie ranking and evaluation demo")
    subparsers.add_parser("degraded", help="Run dirty telemetry, extreme logit, and boundary checks")

    rerank_cmd = subparsers.add_parser("rerank", help="Rerank a sortie JSON payload file")
    rerank_cmd.add_argument("--input", required=True, help="Path to sortie JSON payload")
    rerank_cmd.add_argument("--policy-id", default=None, help="Optional policy_id override")

    eval_cmd = subparsers.add_parser("eval", help="Evaluate sortie ranking against ground truth JSON")
    eval_cmd.add_argument("--sortie", required=True, help="Path to sortie JSON payload")
    eval_cmd.add_argument("--truth", required=True, help="Path to ground-truth JSON payload")

    policy_cmd = subparsers.add_parser("policy", help="Inspect, publish, or roll back policies")
    policy_sub = policy_cmd.add_subparsers(dest="policy_action", required=True)
    policy_sub.add_parser("list", help="List policies stored in the vault")

    pub_cmd = policy_sub.add_parser("publish", help="Publish an updated policy JSON payload")
    pub_cmd.add_argument("--policy-id", required=True)
    pub_cmd.add_argument("--expected-version", type=int, required=True)
    pub_cmd.add_argument("--payload-file", required=True)
    pub_cmd.add_argument("--author", default="cli-operator")
    pub_cmd.add_argument("--note", default="cli_publish")

    rb_cmd = policy_sub.add_parser("rollback", help="Roll back a policy to a target version")
    rb_cmd.add_argument("--policy-id", required=True)
    rb_cmd.add_argument("--target-version", type=int, required=True)
    rb_cmd.add_argument("--expected-version", type=int, required=True)
    rb_cmd.add_argument("--author", default="cli-operator")
    rb_cmd.add_argument("--note", default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatcher = DropzoneDispatcher(
        db_path=args.db_path,
        config_dir=args.config_dir,
        sample_dir=args.sample_dir,
    )

    if args.command == "demo":
        output = dispatcher.run_demo()
    elif args.command == "degraded":
        output = dispatcher.run_degraded()
    elif args.command == "rerank":
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        output = dispatcher.rerank_sortie(payload, policy_id=args.policy_id)
    elif args.command == "eval":
        sortie = json.loads(Path(args.sortie).read_text(encoding="utf-8"))
        truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
        output = dispatcher.evaluate_sortie(sortie, truth)
    elif args.command == "policy":
        if args.policy_action == "list":
            output = {
                "policies": [asdict(p) for p in dispatcher.policy_vault.list_policies()]
            }
        elif args.policy_action == "publish":
            payload = json.loads(Path(args.payload_file).read_text(encoding="utf-8"))
            output = dispatcher.publish_policy(
                policy_id=args.policy_id,
                expected_version=args.expected_version,
                payload=payload,
                author=args.author,
                change_note=args.note,
            )
        elif args.policy_action == "rollback":
            output = dispatcher.rollback_policy(
                policy_id=args.policy_id,
                target_version=args.target_version,
                expected_current_version=args.expected_version,
                author=args.author,
                change_note=args.note,
            )
        else:
            parser.error(f"Unknown policy action: {args.policy_action}")
            return 2
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
