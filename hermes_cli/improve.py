"""CLI for verifier-backed improvement audits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent.improvement_packs import ImprovementPackError, run_evaluation_audit


def _cmd_audit(args: argparse.Namespace) -> int:
    """Run an evaluator and emit the canonical improvement audit."""

    try:
        audit = run_evaluation_audit(
            args.task_pack,
            args.gen_dir,
            timeout_seconds=args.timeout,
            trusted_task_pack=args.trusted_task_pack,
        )
    except (ImprovementPackError, OSError, TimeoutError) as exc:
        payload = {
            "accepted": False,
            "blocked_reasons": [str(exc)],
            "warnings": [],
            "metrics": {},
        }
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print("Improvement audit: BLOCKED")
            print(f"- {exc}")
        return 1

    if args.json:
        print(json.dumps(audit.to_dict(), indent=2, sort_keys=True))
    else:
        status = "ACCEPTED" if audit.accepted else "BLOCKED"
        print(f"Improvement audit: {status}")
        if audit.primary_metric:
            print(
                f"Primary metric: {audit.primary_metric}={audit.primary_value} "
                f"direction={audit.direction} target={audit.target}"
            )
        if audit.metrics:
            rendered_metrics = ", ".join(f"{k}={v:g}" for k, v in sorted(audit.metrics.items()))
            print(f"Metrics: {rendered_metrics}")
        if audit.blocked_reasons:
            print("Blocked reasons:")
            for reason in audit.blocked_reasons:
                print(f"- {reason}")
        if audit.warnings:
            print("Warnings:")
            for warning in audit.warnings:
                print(f"- {warning}")
        audit_path = audit.artifacts.get("audit")
        if audit_path:
            print(f"Audit artifact: {audit_path}")
    return 0 if audit.accepted else 1


def _exit_with_audit_code(args: argparse.Namespace) -> None:
    sys.exit(_cmd_audit(args))


def register_improve_parser(
    subparsers: argparse._SubParsersAction,
    *,
    exit_on_completion: bool = False,
) -> argparse.ArgumentParser:
    """Register the top-level ``hermes improve`` command."""

    parser = subparsers.add_parser(
        "improve",
        help="Verifier-backed improvement task-pack utilities",
        description=(
            "Run deterministic evaluator audits for trusted local SIA-style improvement task packs. "
            "The audit writes results.json/improvement_audit.json/improvement.md artifacts "
            "and fails closed when metrics are missing, targets miss, or private answer keys leak."
        ),
    )
    parser.set_defaults(func=lambda args: (parser.print_help(), 0)[1])
    improve_subparsers = parser.add_subparsers(dest="improve_command")

    audit = improve_subparsers.add_parser(
        "audit",
        help="Run a task-pack evaluator and write audit artifacts",
        description=(
            "Execute data/public/evaluate.py for a task pack against a generation directory, "
            "then write canonical audit artifacts under that generation directory."
        ),
    )
    audit.add_argument(
        "--task-pack",
        required=True,
        type=Path,
        help="Path to a task pack containing data/public/task.md and data/public/evaluate.py",
    )
    audit.add_argument(
        "--gen-dir",
        required=True,
        type=Path,
        help="Generation directory where the evaluator writes results.json",
    )
    audit.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Evaluator timeout in seconds (default: 120)",
    )
    audit.add_argument(
        "--trusted-task-pack",
        action="store_true",
        help=(
            "Acknowledge that data/public/evaluate.py is trusted local code. "
            "Without this flag the audit refuses to execute the evaluator."
        ),
    )
    audit.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON",
    )
    audit.set_defaults(func=_exit_with_audit_code if exit_on_completion else _cmd_audit)
    return parser


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hermes improve")
    subparsers = parser.add_subparsers(dest="command")
    register_improve_parser(subparsers)
    args = parser.parse_args(["improve", *(argv or [])])
    fn = getattr(args, "func", None)
    if fn is None:
        parser.print_help()
        return 0
    return int(fn(args) or 0)
