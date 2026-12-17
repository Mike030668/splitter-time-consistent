#!/usr/bin/env python3
"""STC-T055 External Preflight, Thermal/VRAM/Wall Watchdog & Fail-Closed Supervisor (v1).

Enforces:
- Hardware profile gating (`local_rtx5080_laptop` explicit Owner fallback: <75C launch, 78C/66C pause/resume,
  79C warn, 81C emergency abort; `server_v100s` default: <80C launch, 82C warn, 83C/85C abort).
- External GPU query without stopping third-party processes.
- Free disk check (>= 8192 MiB), K22 cache presence, check-config parity.
- Independent setsid process-group execution, SIGSTOP/SIGCONT thermal duty-cycle, and fail-closed
  launch-ledger finalization to ABORTED if child terminates abruptly.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_stage_a_t053_v2_external_supervisor_v1 import HARDWARE_PROFILES  # noqa: E402
from stc_stage_a_t055_frozen_visual_core_v1 import (  # noqa: E402
    DEFAULT_TGIF_DIR,
    T055Error,
    atomic_write_json,
    resolve_tgif_tsv_path,
    sha256_file,
)
from stc_stage_a_t055_frozen_visual_runner_v1 import (  # noqa: E402
    T055LaunchLedger,
    run_t055_check_config,
)
import stc_track_b_t051_core_v1 as t051_core  # noqa: E402

T055_SUPERVISOR_SCHEMA = "stage-a-t055-external-supervisor-v1"
DEFAULT_MIN_DISK_FREE_MIB = 8192.0
DEFAULT_POLL_INTERVAL_SEC = 0.75
DEFAULT_WALL_TIMEOUT_SEC = 7200.0
DEFAULT_MIN_FREE_VRAM_FOR_K22_MIB = 6144.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_python_bin(python_bin: str | None = None) -> str:
    if python_bin and str(python_bin).strip():
        return str(python_bin).strip()
    abs_root = Path(os.path.abspath(__file__)).parent.parent.parent
    for cand in (
        Path.cwd() / ".venv" / "bin" / "python",
        abs_root / ".venv" / "bin" / "python",
        CONTROL_ROOT / ".venv" / "bin" / "python",
    ):
        if cand.is_file():
            return str(cand)
    return sys.executable


def query_gpu_telemetry(gpu_index: int = 0) -> dict[str, Any]:
    cmd = [
        "nvidia-smi",
        "-i",
        str(int(gpu_index)),
        "--query-gpu=index,uuid,name,temperature.gpu,memory.used,memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=5.0)
    line = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 8:
        raise T055Error(f"Unexpected nvidia-smi output: {line!r}")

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
        if not aline or "No running processes found" in aline:
            continue
        ap = [x.strip() for x in aline.split(",")]
        if len(ap) >= 3:
            try:
                compute_apps.append({"pid": int(ap[0]), "name": ap[1], "used_mib": float(ap[2])})
            except ValueError:
                continue

    return {
        "ts_utc": utc_now_iso(),
        "gpu_index": int(parts[0]),
        "gpu_uuid": parts[1],
        "gpu_name": parts[2],
        "gpu_temp_c": float(parts[3]),
        "memory_used_mib": float(parts[4]),
        "memory_free_mib": float(parts[5]),
        "memory_total_mib": float(parts[6]),
        "gpu_util_pct": float(parts[7]),
        "compute_apps": compute_apps,
    }


def run_preflight(
    *,
    task_dir: Path,
    owner_signed_manifest_path: Path,
    hardware_profile: str = "local_rtx5080_laptop",
    query_fn: Callable[[int], dict[str, Any]] | None = None,
    min_disk_free_mib: float = DEFAULT_MIN_DISK_FREE_MIB,
    min_free_vram_mib: float = DEFAULT_MIN_FREE_VRAM_FOR_K22_MIB,
) -> dict[str, Any]:
    if hardware_profile not in HARDWARE_PROFILES:
        raise T055Error(f"Unknown hardware_profile={hardware_profile}")
    prof = HARDWARE_PROFILES[hardware_profile]
    task_dir = Path(task_dir).resolve()

    chk = run_t055_check_config(
        task_dir=task_dir,
        owner_signed_manifest_path=owner_signed_manifest_path,
    )
    abi = t051_core.audit_decoder_abi(verify_files_exist=True)
    disk = shutil.disk_usage(task_dir)
    disk_free_mib = float(disk.free) / (1024.0 ** 2)
    if disk_free_mib < float(min_disk_free_mib):
        raise T055Error(f"Insufficient disk space: {disk_free_mib:.1f} MiB < {min_disk_free_mib:.1f} MiB")

    q = query_fn or query_gpu_telemetry
    snap = q(int(prof["gpu_index"]))
    if str(prof["expected_gpu_uuid"]) and str(snap["gpu_uuid"]) != str(prof["expected_gpu_uuid"]):
        raise T055Error(f"GPU UUID mismatch: {snap['gpu_uuid']} != {prof['expected_gpu_uuid']}")
    if float(snap["gpu_temp_c"]) >= float(prof["launch_temp_lt_c"]):
        raise T055Error(
            f"GPU temperature {snap['gpu_temp_c']} C >= launch limit {prof['launch_temp_lt_c']} C"
        )
    if float(snap["memory_free_mib"]) < float(min_free_vram_mib):
        raise T055Error(
            f"Free VRAM {snap['memory_free_mib']} MiB < required {min_free_vram_mib} MiB for K22 768px"
        )

    ledger = T055LaunchLedger(task_dir / "receipts" / "t055_launch_ledger_v1.json")
    led_raw = ledger._read_raw()
    if led_raw.get("active_launch") is not None:
        raise T055Error(f"Active unfinalized launch in ledger: {led_raw['active_launch']}")
    if int(led_raw.get("launches_used", 0)) >= int(led_raw.get("max_actual_gpu_launches", 2)):
        raise T055Error("Launch cap already exhausted")

    tgif_tsv = resolve_tgif_tsv_path(DEFAULT_TGIF_DIR)
    receipt = {
        "schema_version": T055_SUPERVISOR_SCHEMA,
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
        "gpu_snapshot": snap,
        "disk_free_mib": round(disk_free_mib, 2),
        "tgif_tsv_present": tgif_tsv.is_file(),
        "check_config": chk,
        "decoder_abi_verified": bool(abi.get("verified_local_snapshots")),
        "launches_used_before": int(led_raw.get("launches_used", 0)),
        "max_launches": int(led_raw.get("max_actual_gpu_launches", 2)),
    }
    atomic_write_json(task_dir / "receipts" / "t055_preflight_receipt.json", receipt)
    return receipt


def build_heartbeat_payload(
    snap: dict[str, Any],
    *,
    hardware_profile: str,
    sample_seq: int,
    elapsed_sec: float = 0.0,
    paused_for_cooldown: bool = False,
    child_pid: int | None = None,
    child_alive: bool = False,
) -> dict[str, Any]:
    """Build heartbeat payload compatible with ThermalHeartbeatReader and T055 hierarchical monitor."""
    temp_c = float(snap["gpu_temp_c"])
    free_mib = float(snap["memory_free_mib"])
    own_vram = 0
    if child_pid is not None:
        own_vram = int(
            round(
                sum(
                    float(a.get("used_mib", 0.0))
                    for a in snap.get("compute_apps", [])
                    if int(a.get("pid", -1)) == int(child_pid)
                )
            )
        )
    return {
        "schema_version": "stc-thermal-heartbeat-v1",
        "hardware_profile": str(hardware_profile),
        "sample_seq": int(sample_seq),
        "timestamp_ns": int(time.time_ns()),
        "gpu_temp_c": temp_c,
        "hbm_temp_c": temp_c,  # finite fallback for RTX 5080 (no HBM temp sensor)
        "gpu_mem_temp_c": None,
        "free_vram_mib": int(round(free_mib)),
        "own_process_vram_mib": own_vram,
        "memory_free_mib": free_mib,
        "memory_used_mib": float(snap.get("memory_used_mib", 0.0)),
        "gpu_util_pct": float(snap.get("gpu_util_pct", 0.0)),
        "ts_utc": utc_now_iso(),
        "monotonic_sec": time.monotonic(),
        "elapsed_sec": round(float(elapsed_sec), 2),
        "paused_for_cooldown": bool(paused_for_cooldown),
        "child_pid": child_pid,
        "child_alive": bool(child_alive),
    }


def _kill_pg(pid: int, sig: int) -> None:
    try:
        os.killpg(os.getpgid(pid), sig)
    except ProcessLookupError:
        pass


def supervise_run(
    *,
    task_dir: Path,
    owner_signed_manifest_path: Path,
    nonce: str,
    hardware_profile: str = "local_rtx5080_laptop",
    device: str = "cuda:0",
    python_bin: str | None = None,
    wall_timeout_sec: float = DEFAULT_WALL_TIMEOUT_SEC,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
) -> dict[str, Any]:
    task_dir = Path(task_dir).resolve()
    receipts_dir = task_dir / "receipts"
    sup_dir = receipts_dir / "supervisor"
    sup_dir.mkdir(parents=True, exist_ok=True)
    heartbeat_path = sup_dir / "t055_thermal_heartbeat.json"
    stdout_log = sup_dir / f"runner_{nonce}.stdout.log"
    stderr_log = sup_dir / f"runner_{nonce}.stderr.log"

    preflight = run_preflight(
        task_dir=task_dir,
        owner_signed_manifest_path=owner_signed_manifest_path,
        hardware_profile=hardware_profile,
    )
    prof = HARDWARE_PROFILES[hardware_profile]
    gpu_idx = int(prof["gpu_index"])
    pause_temp = prof.get("cooldown_pause_temp_ge_c")
    resume_temp = prof.get("cooldown_resume_temp_le_c")
    warn_temp = float(prof["warn_temp_ge_c"])
    abort_temp = float(prof["abort_temp_ge_c"])

    # Write fresh heartbeat before child starts
    init_snap = query_gpu_telemetry(gpu_idx)
    sample_seq = 0
    atomic_write_json(
        heartbeat_path,
        build_heartbeat_payload(init_snap, hardware_profile=hardware_profile, sample_seq=sample_seq),
    )

    py = _resolve_python_bin(python_bin)
    runner_script = SCRIPT_DIR / "stc_stage_a_t055_frozen_visual_runner_v1.py"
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

    t0 = time.monotonic()
    max_temp_c = float(init_snap["gpu_temp_c"])
    min_free_mib = float(init_snap["memory_free_mib"])
    warn_events = 0
    cooldown_pauses = 0
    cooldown_sec = 0.0
    paused = False
    pause_started_t: float | None = None
    abort_reason: str | None = None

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
                temp_c = float(snap["gpu_temp_c"])
                free_mib = float(snap["memory_free_mib"])
                max_temp_c = max(max_temp_c, temp_c)
                min_free_mib = min(min_free_mib, free_mib)

                if temp_c >= abort_temp:
                    abort_reason = f"GPU_TEMP_ABORT:{temp_c}C>={abort_temp}C"
                    if paused:
                        _kill_pg(proc.pid, signal.SIGCONT)
                        paused = False
                    _kill_pg(proc.pid, signal.SIGTERM)
                    time.sleep(2.0)
                    if proc.poll() is None:
                        _kill_pg(proc.pid, signal.SIGKILL)
                    break

                if (time.monotonic() - t0) >= float(wall_timeout_sec):
                    abort_reason = f"WALL_TIMEOUT_ABORT:{wall_timeout_sec}s"
                    if paused:
                        _kill_pg(proc.pid, signal.SIGCONT)
                        paused = False
                    _kill_pg(proc.pid, signal.SIGTERM)
                    time.sleep(2.0)
                    if proc.poll() is None:
                        _kill_pg(proc.pid, signal.SIGKILL)
                    break

                if temp_c >= warn_temp:
                    warn_events += 1

                if pause_temp is not None and resume_temp is not None and rc is None:
                    if not paused and temp_c >= float(pause_temp):
                        _kill_pg(proc.pid, signal.SIGSTOP)
                        paused = True
                        pause_started_t = time.monotonic()
                        cooldown_pauses += 1
                    elif paused and temp_c <= float(resume_temp):
                        _kill_pg(proc.pid, signal.SIGCONT)
                        paused = False
                        if pause_started_t is not None:
                            cooldown_sec += time.monotonic() - pause_started_t
                            pause_started_t = None

                sample_seq += 1
                atomic_write_json(
                    heartbeat_path,
                    build_heartbeat_payload(
                        snap,
                        hardware_profile=hardware_profile,
                        sample_seq=sample_seq,
                        elapsed_sec=time.monotonic() - t0,
                        paused_for_cooldown=paused,
                        child_pid=proc.pid,
                        child_alive=(rc is None),
                    ),
                )
                if rc is not None:
                    break
                time.sleep(float(poll_interval_sec))
        finally:
            if paused:
                _kill_pg(proc.pid, signal.SIGCONT)
            rc = proc.wait()

    # Fail-closed finalization if child died abruptly with RESERVED ledger entry
    ledger = T055LaunchLedger(receipts_dir / "t055_launch_ledger_v1.json")
    led_raw = ledger._read_raw()
    if led_raw.get("active_launch") and str(led_raw["active_launch"].get("nonce")) == str(nonce):
        prog_lines = 0
        jsonl_p = receipts_dir / "t055_render_progress.jsonl"
        if jsonl_p.is_file():
            prog_lines = sum(1 for _ in jsonl_p.open("r", encoding="utf-8"))
        ledger.finalize_aborted_active(
            nonce,
            status=f"ABORTED:{abort_reason or f'RC_{rc}'}",
            decoded_calls=prog_lines,
        )

    sup_summary = {
        "schema_version": T055_SUPERVISOR_SCHEMA,
        "nonce": str(nonce),
        "hardware_profile": str(hardware_profile),
        "exit_code": int(rc),
        "abort_reason": abort_reason,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "max_gpu_temp_c": max_temp_c,
        "min_free_vram_mib": min_free_mib,
        "warn_events": warn_events,
        "cooldown_pauses": cooldown_pauses,
        "cooldown_sec": round(cooldown_sec, 2),
        "preflight_disk_free_mib": preflight["disk_free_mib"],
    }
    atomic_write_json(sup_dir / f"supervisor_summary_{nonce}.json", sup_summary)
    return sup_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="STC-T055 External Preflight & Thermal Watchdog (v1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--task-dir", required=True)
    p_pre.add_argument("--owner-signed-manifest", required=True)
    p_pre.add_argument("--hardware-profile", default="local_rtx5080_laptop")

    p_run = sub.add_parser("run")
    p_run.add_argument("--task-dir", required=True)
    p_run.add_argument("--owner-signed-manifest", required=True)
    p_run.add_argument("--nonce", required=True)
    p_run.add_argument("--hardware-profile", default="local_rtx5080_laptop")
    p_run.add_argument("--device", default="cuda:0")
    p_run.add_argument("--python-bin", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        res = run_preflight(
            task_dir=Path(args.task_dir),
            owner_signed_manifest_path=Path(args.owner_signed_manifest),
            hardware_profile=args.hardware_profile,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if args.cmd == "run":
        res = supervise_run(
            task_dir=Path(args.task_dir),
            owner_signed_manifest_path=Path(args.owner_signed_manifest),
            nonce=args.nonce,
            hardware_profile=args.hardware_profile,
            device=args.device,
            python_bin=args.python_bin,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if int(res["exit_code"]) == 0 and res["abort_reason"] is None else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
