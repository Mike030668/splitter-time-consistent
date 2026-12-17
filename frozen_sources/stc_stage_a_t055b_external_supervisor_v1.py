#!/usr/bin/env python3
"""STC-T055-B External Preflight, Thermal/Battery/VRAM Watchdog & Fail-Closed Supervisor (v1)."""

from __future__ import annotations

import argparse
import json
import os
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
    DEFAULT_POLL_INTERVAL_SEC,
    DEFAULT_WALL_TIMEOUT_SEC,
    _kill_pg,
    _resolve_python_bin,
    build_heartbeat_payload,
    query_gpu_telemetry,
    utc_now_iso,
)
from stc_stage_a_t055_frozen_visual_runner_v1 import T055LaunchLedger  # noqa: E402
from stc_stage_a_t055b_historical_prompts_core_v1 import (  # noqa: E402
    T055BError,
    atomic_write_json,
    sha256_file,
)
from stc_stage_a_t055b_historical_prompts_runner_v1 import (  # noqa: E402
    MAX_ACTUAL_GPU_LAUNCHES_T055B,
    run_t055b_check_config,
)
import stc_track_b_t051_core_v1 as t051_core  # noqa: E402

T055B_SUPERVISOR_SCHEMA = "stage-a-t055b-external-supervisor-v1"
DEFAULT_MIN_BATTERY_PCT = 25.0


def query_power_supply_state() -> dict[str, Any]:
    """Read Linux `/sys/class/power_supply` AC & battery telemetry."""
    ps_root = Path("/sys/class/power_supply")
    ac_online: int | None = None
    bat_pct: float | None = None
    bat_status: str | None = None

    if ps_root.is_dir():
        for d in sorted(ps_root.iterdir()):
            t_file = d / "type"
            if not t_file.is_file():
                continue
            ptype = t_file.read_text(encoding="utf-8", errors="ignore").strip()
            if ptype == "Mains" and (d / "online").is_file():
                try:
                    val = int((d / "online").read_text(encoding="utf-8").strip())
                    ac_online = val if ac_online is None else max(ac_online, val)
                except ValueError:
                    pass
            elif ptype == "Battery" and (d / "capacity").is_file():
                try:
                    bat_pct = float((d / "capacity").read_text(encoding="utf-8").strip())
                except ValueError:
                    pass
                if (d / "status").is_file():
                    bat_status = (d / "status").read_text(encoding="utf-8").strip()

    discharging = (ac_online == 0) and (bat_status == "Discharging")
    return {
        "ac_online": ac_online,
        "battery_pct": bat_pct,
        "battery_status": bat_status,
        "discharging": bool(discharging),
    }


def _check_battery_guard(power_snap: Mapping[str, Any], *, min_battery_pct: float) -> tuple[bool, str | None]:
    if power_snap.get("discharging") and power_snap.get("battery_pct") is not None:
        pct = float(power_snap["battery_pct"])
        if pct < float(min_battery_pct):
            return False, f"BATTERY_BELOW_MIN:{pct:.1f}%<{min_battery_pct:.1f}%"
    return True, None


def run_preflight(
    *,
    task_dir: Path,
    owner_signed_manifest_path: Path,
    hardware_profile: str = "local_rtx5080_laptop",
    min_battery_pct: float = DEFAULT_MIN_BATTERY_PCT,
    query_fn: Callable[[int], dict[str, Any]] | None = None,
    power_fn: Callable[[], dict[str, Any]] | None = None,
    min_disk_free_mib: float = DEFAULT_MIN_DISK_FREE_MIB,
    min_free_vram_mib: float = DEFAULT_MIN_FREE_VRAM_FOR_K22_MIB,
) -> dict[str, Any]:
    if hardware_profile not in HARDWARE_PROFILES:
        raise T055BError(f"Unknown hardware_profile={hardware_profile}")
    prof = HARDWARE_PROFILES[hardware_profile]
    task_dir = Path(task_dir).resolve()

    chk = run_t055b_check_config(
        task_dir=task_dir,
        owner_signed_manifest_path=owner_signed_manifest_path,
    )
    abi = t051_core.audit_decoder_abi(verify_files_exist=True)
    disk = shutil.disk_usage(task_dir)
    disk_free_mib = float(disk.free) / (1024.0 ** 2)
    if disk_free_mib < float(min_disk_free_mib):
        raise T055BError(f"Insufficient disk space: {disk_free_mib:.1f} MiB < {min_disk_free_mib:.1f} MiB")

    power_snap = (power_fn or query_power_supply_state)()
    bat_ok, bat_reason = _check_battery_guard(power_snap, min_battery_pct=min_battery_pct)
    if not bat_ok:
        raise T055BError(f"Battery safety gate failed: {bat_reason}")

    snap = (query_fn or query_gpu_telemetry)(int(prof["gpu_index"]))
    if str(prof["expected_gpu_uuid"]) and str(snap["gpu_uuid"]) != str(prof["expected_gpu_uuid"]):
        raise T055BError(f"GPU UUID mismatch: {snap['gpu_uuid']} != {prof['expected_gpu_uuid']}")
    if float(snap["gpu_temp_c"]) >= float(prof["launch_temp_lt_c"]):
        raise T055BError(f"GPU temperature {snap['gpu_temp_c']} C >= launch limit {prof['launch_temp_lt_c']} C")
    if float(snap["memory_free_mib"]) < float(min_free_vram_mib):
        raise T055BError(f"Free VRAM {snap['memory_free_mib']} MiB < {min_free_vram_mib} MiB")

    ledger = T055LaunchLedger(
        task_dir / "receipts" / "t055b_launch_ledger_v1.json",
        max_launches=MAX_ACTUAL_GPU_LAUNCHES_T055B,
    )
    led_raw = ledger._read_raw()
    if led_raw.get("active_launch") is not None:
        raise T055BError(f"Active unfinalized launch in ledger: {led_raw['active_launch']}")
    if int(led_raw.get("launches_used", 0)) >= int(led_raw.get("max_actual_gpu_launches", MAX_ACTUAL_GPU_LAUNCHES_T055B)):
        raise T055BError("T055-B launch cap exhausted")

    receipt = {
        "schema_version": T055B_SUPERVISOR_SCHEMA,
        "generated_at_utc": utc_now_iso(),
        "preflight_ok": True,
        "hardware_profile": hardware_profile,
        "thermal_limits": {
            "launch_temp_lt_c": float(prof["launch_temp_lt_c"]),
            "warn_temp_ge_c": float(prof["warn_temp_ge_c"]),
            "abort_temp_ge_c": float(prof["abort_temp_ge_c"]),
            "cooldown_pause_temp_ge_c": prof.get("cooldown_pause_temp_ge_c"),
            "cooldown_resume_temp_le_c": prof.get("cooldown_resume_temp_le_c"),
        },
        "power_snapshot": power_snap,
        "min_battery_pct": float(min_battery_pct),
        "gpu_snapshot": snap,
        "disk_free_mib": round(disk_free_mib, 2),
        "check_config": chk,
        "decoder_abi_verified": bool(abi.get("verified_local_snapshots")),
    }
    sup_dir = task_dir / "receipts" / "supervisor"
    sup_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(sup_dir / "t055b_preflight_receipt.json", receipt)
    return receipt


def supervise_run(
    *,
    task_dir: Path,
    owner_signed_manifest_path: Path,
    nonce: str,
    hardware_profile: str = "local_rtx5080_laptop",
    device: str = "cuda:0",
    prompt_filter: Sequence[str] | None = None,
    resume_existing: bool = True,
    min_battery_pct: float = DEFAULT_MIN_BATTERY_PCT,
    python_bin: str | None = None,
    wall_timeout_sec: float = DEFAULT_WALL_TIMEOUT_SEC,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
) -> dict[str, Any]:
    task_dir = Path(task_dir).resolve()
    receipts_dir = task_dir / "receipts"
    sup_dir = receipts_dir / "supervisor"
    sup_dir.mkdir(parents=True, exist_ok=True)
    heartbeat_path = sup_dir / "t055b_thermal_heartbeat.json"
    stdout_log = sup_dir / f"runner_{nonce}.stdout.log"
    stderr_log = sup_dir / f"runner_{nonce}.stderr.log"

    preflight = run_preflight(
        task_dir=task_dir,
        owner_signed_manifest_path=owner_signed_manifest_path,
        hardware_profile=hardware_profile,
        min_battery_pct=min_battery_pct,
    )
    prof = HARDWARE_PROFILES[hardware_profile]
    gpu_idx = int(prof["gpu_index"])
    pause_temp = prof.get("cooldown_pause_temp_ge_c")
    resume_temp = prof.get("cooldown_resume_temp_le_c")
    warn_temp = float(prof["warn_temp_ge_c"])
    abort_temp = float(prof["abort_temp_ge_c"])

    init_snap = query_gpu_telemetry(gpu_idx)
    sample_seq = 0
    atomic_write_json(
        heartbeat_path,
        build_heartbeat_payload(init_snap, hardware_profile=hardware_profile, sample_seq=sample_seq),
    )

    py = _resolve_python_bin(python_bin)
    runner_script = SCRIPT_DIR / "stc_stage_a_t055b_historical_prompts_runner_v1.py"
    cmd = [
        py,
        str(runner_script),
        "run-visual",
        "--task-dir",
        str(task_dir),
        "--owner-signed-manifest",
        str(Path(owner_signed_manifest_path).resolve()),
        "--nonce",
        str(nonce),
        "--owner-decoder-authorized",
        "--hardware-profile",
        str(hardware_profile),
        "--device",
        str(device),
        "--heartbeat-path",
        str(heartbeat_path),
    ]
    if not resume_existing:
        cmd.append("--no-resume-existing")
    if prompt_filter:
        for pf in prompt_filter:
            cmd.extend(["--prompt-filter", str(pf)])

    t0 = time.monotonic()
    max_temp_c = float(init_snap["gpu_temp_c"])
    min_free_mib = float(init_snap["memory_free_mib"])
    warn_events = 0
    cooldown_pauses = 0
    cooldown_sec = 0.0
    paused = False
    pause_started_t: float | None = None
    abort_reason: str | None = None
    last_power = preflight["power_snapshot"]

    with stdout_log.open("w", encoding="utf-8") as fout, stderr_log.open("w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(
            cmd,
            stdout=fout,
            stderr=ferr,
            start_new_session=True,
            cwd=str(CONTROL_ROOT.parent),
        )
        try:
            while True:
                rc = proc.poll()
                snap = query_gpu_telemetry(gpu_idx)
                last_power = query_power_supply_state()
                temp_c = float(snap["gpu_temp_c"])
                free_mib = float(snap["memory_free_mib"])
                max_temp_c = max(max_temp_c, temp_c)
                min_free_mib = min(min_free_mib, free_mib)

                bat_ok, bat_reason = _check_battery_guard(last_power, min_battery_pct=min_battery_pct)
                if not bat_ok:
                    abort_reason = bat_reason
                    if paused:
                        _kill_pg(proc.pid, signal.SIGCONT)
                        paused = False
                    _kill_pg(proc.pid, signal.SIGTERM)
                    break

                if temp_c >= abort_temp:
                    abort_reason = f"GPU_TEMP_ABORT:{temp_c}C>={abort_temp}C"
                    if paused:
                        _kill_pg(proc.pid, signal.SIGCONT)
                        paused = False
                    _kill_pg(proc.pid, signal.SIGTERM)
                    break

                if temp_c >= warn_temp:
                    warn_events += 1

                if pause_temp is not None and resume_temp is not None and rc is None:
                    if (not paused) and temp_c >= float(pause_temp):
                        _kill_pg(proc.pid, signal.SIGSTOP)
                        paused = True
                        cooldown_pauses += 1
                        pause_started_t = time.monotonic()
                    elif paused and temp_c <= float(resume_temp):
                        _kill_pg(proc.pid, signal.SIGCONT)
                        paused = False
                        if pause_started_t is not None:
                            cooldown_sec += max(0.0, time.monotonic() - pause_started_t)
                            pause_started_t = None

                sample_seq += 1
                atomic_write_json(
                    heartbeat_path,
                    build_heartbeat_payload(snap, hardware_profile=hardware_profile, sample_seq=sample_seq),
                )

                if rc is not None:
                    break
                if (time.monotonic() - t0) >= float(wall_timeout_sec):
                    abort_reason = f"WALL_TIMEOUT:{wall_timeout_sec}s"
                    if paused:
                        _kill_pg(proc.pid, signal.SIGCONT)
                        paused = False
                    _kill_pg(proc.pid, signal.SIGTERM)
                    break
                time.sleep(float(poll_interval_sec))

            if paused:
                _kill_pg(proc.pid, signal.SIGCONT)
                paused = False
            try:
                proc_rc = proc.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                _kill_pg(proc.pid, signal.SIGKILL)
                proc_rc = proc.wait(timeout=5.0)
        except Exception as exc:
            _kill_pg(proc.pid, signal.SIGKILL)
            abort_reason = f"SUPERVISOR_EXC:{exc}"
            proc_rc = -1

    ledger = T055LaunchLedger(
        receipts_dir / "t055b_launch_ledger_v1.json",
        max_launches=MAX_ACTUAL_GPU_LAUNCHES_T055B,
    )
    led_raw = ledger._read_raw()
    summary_path = receipts_dir / "t055b_execution_summary.json"
    summary_sha = sha256_file(summary_path) if summary_path.is_file() else None
    if led_raw.get("active_launch") is not None and str(led_raw["active_launch"].get("nonce")) == str(nonce):
        ledger.finalize_aborted(
            nonce,
            status=f"ABORTED_SUPERVISOR_{abort_reason or 'CHILD_EXIT'}",
            summary_sha256=summary_sha,
        )

    final_status = "COMPLETED" if (abort_reason is None and proc_rc == 0) else f"FAILED:{abort_reason or proc_rc}"
    sup_summary = {
        "schema_version": T055B_SUPERVISOR_SCHEMA,
        "generated_at_utc": utc_now_iso(),
        "nonce": str(nonce),
        "hardware_profile": hardware_profile,
        "prompt_filter": list(prompt_filter) if prompt_filter else "ALL",
        "resume_existing": bool(resume_existing),
        "status": final_status,
        "child_returncode": int(proc_rc),
        "abort_reason": abort_reason,
        "wall_sec": round(time.monotonic() - t0, 2),
        "max_temp_c": round(max_temp_c, 2),
        "min_free_mib": round(min_free_mib, 2),
        "final_power_snapshot": last_power,
        "warn_events": int(warn_events),
        "cooldown_pauses": int(cooldown_pauses),
        "cooldown_sec": round(cooldown_sec, 2),
        "preflight_ok": bool(preflight.get("preflight_ok")),
    }
    atomic_write_json(sup_dir / f"t055b_supervisor_summary_{nonce}.json", sup_summary)
    if abort_reason is not None or proc_rc != 0:
        raise T055BError(f"T055-B supervised run failed: {sup_summary}")
    return sup_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="STC-T055-B External Supervisor (v1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for cname in ("preflight", "launch"):
        p = sub.add_parser(cname)
        p.add_argument("--task-dir", required=True)
        p.add_argument("--owner-signed-manifest", required=True)
        p.add_argument("--hardware-profile", default="local_rtx5080_laptop")
        p.add_argument("--min-battery-pct", type=float, default=DEFAULT_MIN_BATTERY_PCT)
        if cname == "launch":
            p.add_argument("--nonce", required=True)
            p.add_argument("--device", default="cuda:0")
            p.add_argument("--prompt-filter", action="append", default=None)
            p.add_argument("--no-resume-existing", action="store_true")
            p.add_argument("--python-bin", default=None)
            p.add_argument("--wall-timeout-sec", type=float, default=DEFAULT_WALL_TIMEOUT_SEC)

    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        out = run_preflight(
            task_dir=Path(args.task_dir),
            owner_signed_manifest_path=Path(args.owner_signed_manifest),
            hardware_profile=str(args.hardware_profile),
            min_battery_pct=float(args.min_battery_pct),
        )
    else:
        out = supervise_run(
            task_dir=Path(args.task_dir),
            owner_signed_manifest_path=Path(args.owner_signed_manifest),
            nonce=str(args.nonce),
            hardware_profile=str(args.hardware_profile),
            device=str(args.device),
            prompt_filter=args.prompt_filter,
            resume_existing=not bool(args.no_resume_existing),
            min_battery_pct=float(args.min_battery_pct),
            python_bin=args.python_bin,
            wall_timeout_sec=float(args.wall_timeout_sec),
        )
    print(json.dumps(out, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
