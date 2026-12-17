#!/usr/bin/env python3
"""STC-T059-GAIN Runner CLI (Design & Readiness v1 — Fail-Closed Locked Until Bounded Release)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_stage_a_t059_gain_core_v1 import (  # noqa: E402
    atomic_write_json,
    build_t059_gain_plan_spec,
    verify_t059_gain_manifest,
)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="STC-T059-GAIN Runner (alpha=2 vs alpha=1, Frozen Arm A N30)")
    sub = ap.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check-config")
    p_chk.add_argument("--execution-manifest", required=True)
    p_chk.add_argument("--phase", choices=("cpu", "visual"), default="cpu")
    p_chk.add_argument("--out", default=None)

    p_plan = sub.add_parser("describe-plan")
    p_plan.add_argument("--out", default=None)

    p_cpu = sub.add_parser("run-cpu")
    p_cpu.add_argument("--execution-manifest", required=True)

    p_vis = sub.add_parser("run-visual")
    p_vis.add_argument("--execution-manifest", required=True)

    args = ap.parse_args(argv)
    if args.command == "describe-plan":
        spec = build_t059_gain_plan_spec()
        if args.out:
            atomic_write_json(Path(args.out), spec)
        print(json.dumps(spec, indent=2, sort_keys=True))
        return 0

    if args.command == "check-config":
        rec = verify_t059_gain_manifest(manifest_path=Path(args.execution_manifest), require_phase=args.phase)
        if args.out:
            atomic_write_json(Path(args.out), rec)
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["authorized"] else 3

    if args.command in ("run-cpu", "run-visual"):
        phase = "cpu" if args.command == "run-cpu" else "visual"
        rec = verify_t059_gain_manifest(manifest_path=Path(args.execution_manifest), require_phase=phase)
        if not rec["authorized"]:
            print(json.dumps(rec, indent=2, sort_keys=True))
            return 3
        print(json.dumps({"authorized": False, "error": "DESIGN_ONLY_LIVE_EXECUTION_PENDING_BOUNDED_RELEASE"}, indent=2))
        return 3

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
