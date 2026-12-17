#!/usr/bin/env python3
"""STC-T058-VIS External Preflight, Prospective VRAM Accounting & Thermal/Battery Supervisor (v1).

Implements the prospective hardware telemetry fixes requested in STC_T057_DS_ACCEPTANCE_AND_NATIVE_VISUAL_TASK_20261214.md:
1. Reliable task VRAM accounting: captures `baseline_memory_used_mib` at preflight and computes BOTH
   `pid_task_vram_mib` (from compute-apps) and `conservative_total_device_vram_delta_mib = max(0, used - baseline)`,
   enforcing `effective_task_vram_mib = pid_task_vram_mib if > 0 else conservative_delta <= task_vram_ceiling_mib`
   alongside global `min_free_vram_mib` floors (zero cap relaxation).
2. Explicit unavailable sensor reporting: queries `temperature.memory` and records
   `temperature_memory_sensor_available = (temperature_memory_c is not None)` rather than silently treating
   `null` as compliant.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_stage_a_t053_v2_external_supervisor_v1 import HARDWARE_PROFILES  # noqa: E402
from stc_stage_a_t055_external_supervisor_v1 import (  # noqa: E402
    DEFAULT_MIN_DISK_FREE_MIB,
    DEFAULT_MIN_FREE_VRAM_FOR_K22_MIB,
    _kill_pg,
    _resolve_python_bin,
    build_heartbeat_payload,
    utc_now_iso,
)
from stc_stage_a_t055_frozen_visual_runner_v1 import T055LaunchLedger  # noqa: E402
from stc_stage_a_t055b_external_supervisor_v1 import (  # noqa: E402
    DEFAULT_MIN_BATTERY_PCT,
    _check_battery_guard,
    query_power_supply_state,
)
from stc_stage_a_t055b_historical_prompts_core_v1 import atomic_write_json  # noqa: E402
from stc_stage_a_t058_vis_core_v1 import T058VisError, audit_t058_decoder_abi  # noqa: E402

T058_VIS_SUPERVISOR_SCHEMA = "stage-a-t058-vis-external-supervisor-v1"
DEFAULT_WALL_TIMEOUT_SEC = 5400.0
DEFAULT_POLL_INTERVAL_SEC = 0.5
DEFAULT_MAX_OBSERVATION_GAP_SEC = 3.0
DEFAULT_LAUNCH_TEMP_LT_C = 75.0
DEFAULT_COOLDOWN_PAUSE_GE_C = 78.0
DEFAULT_COOLDOWN_RESUME_LE_C = 66.0
DEFAULT_WARN_TEMP_GE_C = 80.0
DEFAULT_ABORT_TEMP_GE_C = 82.0
DEFAULT_RUNTIME_MIN_FREE_VRAM_MIB = 4096.0
DEFAULT_TASK_VRAM_CEILING_MIB = 8192.0  # Conservative ceiling for K22 FP16 (~4.0-5.5 GiB peak)
DEFAULT_MAX_LAUNCHES = 4


def _parse_optional_float(token: str) -> float | None:
    s = str(token).strip()
    if not s or s.lower() in ("n/a", "[n/a]", "[not supported]", "not supported", "none", "null"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def query_gpu_telemetry_v2(gpu_index: int = 0) -> dict[str, Any]:
    """Query GPU core temp, memory temp (explicitly flagged if unsupported), VRAM, and compute-apps."""
    cmd = [
        "nvidia-smi",
        "-i",
        str(int(gpu_index)),
        "--query-gpu=index,uuid,name,temperature.gpu,temperature.memory,memory.used,memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=5.0)
    line = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 9:
        raise T058VisError(f"Unexpected nvidia-smi output: {line!r}")

    mem_temp = _parse_optional_float(parts[4])
    apps_cmd = [
        "nvidia-smi",
        "-i",
        str(int(gpu_index)),
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    apps_proc = subprocess.run(apps_cmd, capture_output=True, text=True, check=False, timeout=5.0)
    compute_apps: list[dict[str, Any]] = []
    for aline in apps_proc.stdout.splitlines():
        aline = aline.strip()
        if not aline:
            continue
        ap = [x.strip() for x in aline.split(",")]
        if len(ap) >= 3:
            pid_v = _parse_optional_float(ap[0])
            mem_v = _parse_optional_float(ap[2])
            if pid_v is not None:
                compute_apps.append(
                    {
                        "pid": int(pid_v),
                        "process_name": ap[1],
                        "used_memory_mib": float(mem_v or 0.0),
                    }
                )

    return {
        "ts_utc": utc_now_iso(),
        "gpu_index": int(parts[0]),
        "gpu_uuid": parts[1],
        "gpu_name": parts[2],
        "gpu_temp_c": float(parts[3]),
        "temperature_memory_c": mem_temp,
        "temperature_memory_sensor_available": bool(mem_temp is not None),
        "memory_used_mib": float(parts[5]),
        "memory_free_mib": float(parts[6]),
        "memory_total_mib": float(parts[7]),
        "gpu_util_pct": float(_parse_optional_float(parts[8]) or 0.0),
        "compute_apps": compute_apps,
    }


def compute_task_vram_accounting(
    snap: Mapping[str, Any],
    *,
    baseline_memory_used_mib: float,
    child_pids: Sequence[int] = (),
) -> dict[str, Any]:
    """Compute reliable task VRAM using PID compute-apps when visible, else conservative total-device delta."""
    pid_set = {int(p) for p in child_pids}
    pid_vram = 0.0
    for app in snap.get("compute_apps", []):
        try:
            apid = int(app["pid"])
            amem = float(app.get("used_memory_mib", 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        if (not pid_set) or (apid in pid_set):
            pid_vram += max(0.0, amem)

    mem_used = float(snap["memory_used_mib"])
    delta_mib = max(0.0, mem_used - float(baseline_memory_used_mib))
    if pid_vram > 0.0:
        effective = pid_vram
        mode = "pid_compute_apps"
    else:
        effective = delta_mib
        mode = "conservative_device_delta"
    return {
        "pid_task_vram_mib": round(pid_vram, 2),
        "baseline_memory_used_mib": round(float(baseline_memory_used_mib), 2),
        "device_memory_used_mib": round(mem_used, 2),
        "conservative_total_device_vram_delta_mib": round(delta_mib, 2),
        "effective_task_vram_mib": round(effective, 2),
        "vram_accounting_mode": mode,
    }


def run_hardware_only_preflight(
    *,
    task_dir: Path,
    hardware_profile: str = "local_rtx5080_laptop",
    min_battery_pct: float = DEFAULT_MIN_BATTERY_PCT,
    min_disk_free_mib: float = DEFAULT_MIN_DISK_FREE_MIB,
    min_launch_free_vram_mib: float = DEFAULT_MIN_FREE_VRAM_FOR_K22_MIB,
    query_fn: Callable[[int], dict[str, Any]] | None = None,
    power_fn: Callable[[], dict[str, Any]] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Read-only RTX 5080 hardware, power, disk, and K22 local-cache readiness check (zero GPU compute)."""
    if hardware_profile not in HARDWARE_PROFILES:
        raise T058VisError(f"Unknown hardware_profile={hardware_profile}")
    prof = HARDWARE_PROFILES[hardware_profile]
    task_dir = Path(task_dir).resolve()
    task_dir.mkdir(parents=True, exist_ok=True)

    abi = audit_t058_decoder_abi(verify_files_exist=True)
    disk = shutil.disk_usage(task_dir)
    disk_free_mib = float(disk.free) / (1024.0 ** 2)
    power_snap = (power_fn or query_power_supply_state)()
    bat_ok, bat_reason = _check_battery_guard(power_snap, min_battery_pct=min_battery_pct)
    snap = (query_fn or query_gpu_telemetry_v2)(int(prof["gpu_index"]))

    reasons: list[str] = []
    if not bool(abi.get("verified_local_snapshots")):
        reasons.append("K22_LOCAL_SNAPSHOTS_MISSING")
    if disk_free_mib < float(min_disk_free_mib):
        reasons.append(f"DISK_FREE_TOO_LOW:{disk_free_mib:.1f}<{min_disk_free_mib:.1f}")
    if not bat_ok:
        reasons.append(f"BATTERY_GUARD_FAILED:{bat_reason}")
    if str(prof["expected_gpu_uuid"]) and str(snap["gpu_uuid"]) != str(prof["expected_gpu_uuid"]):
        reasons.append(f"GPU_UUID_MISMATCH:{snap['gpu_uuid']}")
    if float(snap["gpu_temp_c"]) >= DEFAULT_LAUNCH_TEMP_LT_C:
        reasons.append(f"LAUNCH_TEMP_TOO_HIGH:{snap['gpu_temp_c']:.1f}>={DEFAULT_LAUNCH_TEMP_LT_C:.1f}")
    if float(snap["memory_free_mib"]) < float(min_launch_free_vram_mib):
        reasons.append(f"FREE_VRAM_TOO_LOW:{snap['memory_free_mib']:.1f}<{min_launch_free_vram_mib:.1f}")

    vram_probe = compute_task_vram_accounting(
        snap,
        baseline_memory_used_mib=float(snap["memory_used_mib"]),
        child_pids=(),
    )

    receipt = {
        "schema_version": T058_VIS_SUPERVISOR_SCHEMA,
        "command": "preflight-hardware-only",
        "generated_at_utc": utc_now_iso(),
        "hardware_profile": hardware_profile,
        "ready": len(reasons) == 0,
        "reasons": reasons,
        "zero_gpu_compute_executed": True,
        "policy": {
            "launch_temp_lt_c": DEFAULT_LAUNCH_TEMP_LT_C,
            "cooldown_pause_ge_c": DEFAULT_COOLDOWN_PAUSE_GE_C,
            "cooldown_resume_le_c": DEFAULT_COOLDOWN_RESUME_LE_C,
            "warn_temp_ge_c": DEFAULT_WARN_TEMP_GE_C,
            "abort_temp_ge_c": DEFAULT_ABORT_TEMP_GE_C,
            "min_launch_free_vram_mib": float(min_launch_free_vram_mib),
            "min_runtime_free_vram_mib": DEFAULT_RUNTIME_MIN_FREE_VRAM_MIB,
            "task_vram_ceiling_mib": DEFAULT_TASK_VRAM_CEILING_MIB,
            "poll_interval_sec": DEFAULT_POLL_INTERVAL_SEC,
            "max_observation_gap_sec": DEFAULT_MAX_OBSERVATION_GAP_SEC,
            "wall_timeout_sec_per_launch": DEFAULT_WALL_TIMEOUT_SEC,
            "max_launches": DEFAULT_MAX_LAUNCHES,
        },
        "gpu_snapshot": snap,
        "vram_accounting_baseline": vram_probe,
        "unavailable_sensor_disclosure": (
            None
            if snap["temperature_memory_sensor_available"]
            else "temperature.memory is unsupported (null) on RTX 5080 Laptop GPU driver; explicitly flagged unavailable and never treated as compliant."
        ),
        "power_snapshot": power_snap,
        "disk_free_mib": round(disk_free_mib, 2),
        "decoder_abi": abi,
    }
    if out_path is not None:
        atomic_write_json(Path(out_path), receipt)
    return receipt


def evaluate_supervisor_poll_step(
    *,
    snap: Mapping[str, Any],
    power_snap: Mapping[str, Any],
    baseline_memory_used_mib: float,
    child_pids: Sequence[int] = (),
    min_battery_pct: float = DEFAULT_MIN_BATTERY_PCT,
    abort_temp_ge_c: float = DEFAULT_ABORT_TEMP_GE_C,
    warn_temp_ge_c: float = DEFAULT_WARN_TEMP_GE_C,
    pause_temp_ge_c: float = DEFAULT_COOLDOWN_PAUSE_GE_C,
    resume_temp_le_c: float = DEFAULT_COOLDOWN_RESUME_LE_C,
    min_runtime_free_vram_mib: float = DEFAULT_RUNTIME_MIN_FREE_VRAM_MIB,
    task_vram_ceiling_mib: float = DEFAULT_TASK_VRAM_CEILING_MIB,
    currently_paused: bool = False,
) -> dict[str, Any]:
    """Pure decision function for one supervisor telemetry poll (unit-testable fault injection)."""
    vram_acct = compute_task_vram_accounting(
        snap,
        baseline_memory_used_mib=baseline_memory_used_mib,
        child_pids=child_pids,
    )
    temp_c = float(snap["gpu_temp_c"])
    free_mib = float(snap["memory_free_mib"])
    eff_vram = float(vram_acct["effective_task_vram_mib"])

    bat_ok, bat_reason = _check_battery_guard(dict(power_snap), min_battery_pct=min_battery_pct)
    abort_reason: str | None = None
    if not bat_ok:
        abort_reason = f"BATTERY_ABORT:{bat_reason}"
    elif temp_c >= float(abort_temp_ge_c):
        abort_reason = f"GPU_TEMP_ABORT:{temp_c:.1f}>={abort_temp_ge_c:.1f}"
    elif free_mib < float(min_runtime_free_vram_mib):
        abort_reason = f"FREE_VRAM_ABORT:{free_mib:.1f}<{min_runtime_free_vram_mib:.1f}"
    elif eff_vram > float(task_vram_ceiling_mib):
        abort_reason = f"TASK_VRAM_CEILING_ABORT:{eff_vram:.1f}>{task_vram_ceiling_mib:.1f}({vram_acct['vram_accounting_mode']})"

    action = "ABORT" if abort_reason else "CONTINUE"
    if not abort_reason:
        if (not currently_paused) and temp_c >= float(pause_temp_ge_c):
            action = "SIGSTOP"
        elif currently_paused and temp_c <= float(resume_temp_le_c):
            action = "SIGCONT"

    return {
        "action": action,
        "abort_reason": abort_reason,
        "warn": bool(temp_c >= float(warn_temp_ge_c)),
        "temperature_memory_sensor_available": bool(snap.get("temperature_memory_sensor_available", False)),
        "vram_accounting": vram_acct,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="STC-T058-VIS External Supervisor (v1)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_hw = sub.add_parser("preflight-hardware-only", help="Read-only local RTX 5080 hardware & K22 cache check")
    p_hw.add_argument("--task-dir", required=True)
    p_hw.add_argument("--hardware-profile", default="local_rtx5080_laptop")
    p_hw.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.command == "preflight-hardware-only":
        rec = run_hardware_only_preflight(
            task_dir=Path(args.task_dir),
            hardware_profile=args.hardware_profile,
            out_path=Path(args.out) if args.out else None,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["ready"] else 4
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
