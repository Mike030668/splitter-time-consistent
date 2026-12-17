#!/usr/bin/env python3
"""Independent Fail-Closed External GPU Thermal, VRAM Admission & PG Supervisor for T048 WP1."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_track_b_s3p_vp1_external_thermal_supervisor_v1 import (  # noqa: E402
    EXIT_OK,
    EXIT_PAUSED_INSUFFICIENT_VRAM,
    EXIT_SUPERVISOR_ERROR,
    EXIT_THERMAL_OR_WALL_ABORT,
    EXIT_THERMAL_START_REJECTED,
    GPU_HBM_TEMP_ABORT_C,
    GPU_TEMP_ABORT_C,
    GPU_TEMP_START_MAX_C,
    GPU_TEMP_WARNING_C,
    GRACE_KILL_SEC,
    QUERY_TIMEOUT_SEC,
    SHARED_GPU_OWNER_HEADROOM_MIB,
    TARGET_GPU_UUID,
    TASK_PEAK_VRAM_CEILING_MIB,
    THERMAL_POLL_INTERVAL_SEC,
    WALL_TIMEOUT_SEC,
    SupervisorFailure,
    _compute_own_process_vram_mib,
    _parse_required_float,
    _parse_required_int,
    _write_heartbeat,
    query_nvidia_smi_snapshot,
    terminate_process_group,
)
from stc_track_b_s3p_vp1_runtime_v1 import atomic_write_json, normalize_gpu_uuid  # noqa: E402

WP1_SUPERVISOR_SCHEMA = "stc-t048-wp1-external-supervisor-v1"
PLANNED_WP1_PEAK_VRAM_MIB = 9216
LOCAL_RTX5080_UUID = "GPU-d8b53edf-4f35-8089-ec39-ef67ee4f3614"

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "server_v100s": {
        "profile_id": "server_v100s",
        "gpu_uuid": TARGET_GPU_UUID,
        "cuda_visible_devices": "1",
        "gpu_temp_start_max_c": GPU_TEMP_START_MAX_C,
        "gpu_temp_warning_c": GPU_TEMP_WARNING_C,
        "gpu_temp_abort_c": GPU_TEMP_ABORT_C,
        "hbm_temp_abort_c": GPU_HBM_TEMP_ABORT_C,
        "owner_headroom_mib": SHARED_GPU_OWNER_HEADROOM_MIB,
        "task_vram_ceiling_mib": TASK_PEAK_VRAM_CEILING_MIB,
        "planned_peak_vram_mib": PLANNED_WP1_PEAK_VRAM_MIB,
        "require_hbm_sensor": True,
    },
    "local_rtx5080_laptop": {
        "profile_id": "local_rtx5080_laptop",
        "gpu_uuid": LOCAL_RTX5080_UUID,
        "cuda_visible_devices": "0",
        "gpu_temp_start_max_c": 75.0,
        "gpu_temp_warning_c": 79.0,
        "gpu_temp_abort_c": 81.0,
        "hbm_temp_abort_c": 85.0,
        "owner_headroom_mib": 2048,
        "task_vram_ceiling_mib": 12288,
        "planned_peak_vram_mib": PLANNED_WP1_PEAK_VRAM_MIB,
        "require_hbm_sensor": False,
    },
}


def query_local_rtx5080_snapshot(gpu_uuid: str = LOCAL_RTX5080_UUID, *, query_timeout_sec: float = QUERY_TIMEOUT_SEC) -> dict[str, Any]:
    """Query nvidia-smi for local consumer RTX 5080 where temperature.memory may report N/A."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=uuid,name,driver_version,temperature.gpu,temperature.memory,memory.total,memory.free,memory.used,utilization.gpu,clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.sw_thermal_slowdown",
        "--format=csv,noheader,nounits",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=query_timeout_sec, check=True)
    target_norm = normalize_gpu_uuid(gpu_uuid)
    matched: list[str] | None = None
    for line in res.stdout.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 11 and normalize_gpu_uuid(parts[0]) == target_norm:
            matched = parts
            break
    if matched is None:
        raise SupervisorFailure(f"Target GPU UUID {gpu_uuid!r} not found in nvidia-smi output")

    gpu_t = _parse_required_float(matched[3], "temperature.gpu")
    raw_hbm = matched[4].strip()
    if raw_hbm in ("N/A", "[N/A]", "", "None", "null"):
        hbm_sensor_avail = False
        hbm_t = gpu_t
    else:
        hbm_sensor_avail = True
        hbm_t = _parse_required_float(raw_hbm, "temperature.memory")

    proc_cmd = [
        "nvidia-smi",
        f"--id={matched[0]}",
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ]
    proc_res = subprocess.run(proc_cmd, capture_output=True, text=True, timeout=query_timeout_sec, check=False)
    pid_vram_mib: dict[int, int] = {}
    for line in proc_res.stdout.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                pid_vram_mib[int(parts[0])] = _parse_required_int(parts[1], "compute_app.used_memory")
            except SupervisorFailure:
                pass

    return {
        "gpu_uuid": matched[0],
        "gpu_name": matched[1],
        "driver_version": matched[2],
        "gpu_temp_c": gpu_t,
        "hbm_temp_c": hbm_t,
        "hbm_temp_sensor_available": hbm_sensor_avail,
        "raw_hbm_temp_text": raw_hbm,
        "total_vram_mib": _parse_required_int(matched[5], "memory.total"),
        "free_vram_mib": _parse_required_int(matched[6], "memory.free"),
        "used_vram_mib": _parse_required_int(matched[7], "memory.used"),
        "utilization_gpu_pct": _parse_required_float(matched[8], "utilization.gpu"),
        "hw_thermal_slowdown": matched[9].strip(),
        "sw_thermal_slowdown": matched[10].strip(),
        "co_tenant_processes": len(pid_vram_mib),
        "pid_vram_mib": pid_vram_mib,
    }


def _check_admission_profile(obs: dict[str, Any], *, profile_cfg: dict[str, Any], planned_peak_vram_mib: int) -> dict[str, Any]:
    task_ceil = int(profile_cfg["task_vram_ceiling_mib"])
    owner_headroom = int(profile_cfg["owner_headroom_mib"])
    if planned_peak_vram_mib <= 0 or planned_peak_vram_mib > task_ceil:
        raise SupervisorFailure(f"planned_peak_vram_mib={planned_peak_vram_mib} outside (0, {task_ceil}]")
    gpu_t = _parse_required_float(obs.get("gpu_temp_c"), "gpu_temp_c")
    hbm_t = _parse_required_float(obs.get("hbm_temp_c"), "hbm_temp_c")
    free_mib = _parse_required_int(obs.get("free_vram_mib"), "free_vram_mib")
    required_free_mib = int(planned_peak_vram_mib) + owner_headroom
    if free_mib < required_free_mib:
        return {
            "admitted": False,
            "exit_code": EXIT_PAUSED_INSUFFICIENT_VRAM,
            "code": "PAUSED_INSUFFICIENT_VRAM",
            "free_vram_mib": free_mib,
            "required_free_mib": required_free_mib,
        }
    if gpu_t >= float(profile_cfg["gpu_temp_start_max_c"]) or (bool(obs.get("hbm_temp_sensor_available", True)) and hbm_t >= float(profile_cfg["hbm_temp_abort_c"])):
        return {
            "admitted": False,
            "exit_code": EXIT_THERMAL_START_REJECTED,
            "code": "THERMAL_START_REJECTED",
            "gpu_temp_c": gpu_t,
            "hbm_temp_c": hbm_t if obs.get("hbm_temp_sensor_available", True) else None,
        }
    return {
        "admitted": True,
        "exit_code": EXIT_OK,
        "code": "ADMITTED",
        "free_vram_mib": free_mib,
        "required_free_mib": required_free_mib,
        "gpu_temp_c": gpu_t,
    }


def _check_loop_limits(snap: dict[str, Any], *, own_vram_mib: int, profile_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    prof = profile_cfg or HARDWARE_PROFILES["server_v100s"]
    gpu_t = float(snap["gpu_temp_c"])
    hbm_t = float(snap["hbm_temp_c"])
    hbm_avail = bool(snap.get("hbm_temp_sensor_available", prof["require_hbm_sensor"]))
    free_mib = int(snap["free_vram_mib"])
    warn_c = float(prof["gpu_temp_warning_c"])
    abort_c = float(prof["gpu_temp_abort_c"])
    hbm_abort_c = float(prof["hbm_temp_abort_c"])
    headroom_mib = int(prof["owner_headroom_mib"])
    ceil_mib = int(prof["task_vram_ceiling_mib"])
    warning = f"GPU_TEMP_WARNING:{gpu_t}C" if gpu_t >= warn_c else None
    if gpu_t >= abort_c:
        return {"ok": False, "reason": f"GPU_TEMP_ABORT:{gpu_t}C>={abort_c}C", "warning": warning}
    if hbm_avail and hbm_t >= hbm_abort_c:
        return {"ok": False, "reason": f"HBM_TEMP_ABORT:{hbm_t}C>={hbm_abort_c}C", "warning": warning}
    if free_mib < headroom_mib:
        return {"ok": False, "reason": f"VRAM_HEADROOM_BREACH:{free_mib}<{headroom_mib}", "warning": warning}
    if own_vram_mib > ceil_mib:
        return {"ok": False, "reason": f"OWN_VRAM_CEILING_BREACH:{own_vram_mib}>{ceil_mib}", "warning": warning}
    return {"ok": True, "reason": "OK", "warning": warning}


def supervise_wp1_chunk_v1(
    *,
    chunk_id: str,
    child_argv: list[str],
    heartbeat_path: Path,
    log_path: Path,
    hardware_profile: str = "server_v100s",
    gpu_uuid: str | None = None,
    cuda_visible_devices: str | None = None,
    planned_peak_vram_mib: int = PLANNED_WP1_PEAK_VRAM_MIB,
    wall_timeout_sec: float = WALL_TIMEOUT_SEC,
    poll_interval_sec: float = THERMAL_POLL_INTERVAL_SEC,
    query_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Supervise one bounded WP1 chunk with live nvidia-smi telemetry and fail-closed PG cleanup."""
    if chunk_id not in ("chunk_01", "chunk_02"):
        raise SupervisorFailure(f"Invalid chunk_id: {chunk_id!r}")
    if hardware_profile not in HARDWARE_PROFILES:
        raise SupervisorFailure(f"Invalid hardware_profile: {hardware_profile!r}")
    prof = HARDWARE_PROFILES[hardware_profile]
    eff_gpu_uuid = gpu_uuid or str(prof["gpu_uuid"])
    eff_cuda_vis = str(prof["cuda_visible_devices"]) if cuda_visible_devices is None else str(cuda_visible_devices)
    if query_fn is None:
        query_fn = query_nvidia_smi_snapshot if hardware_profile == "server_v100s" else query_local_rtx5080_snapshot

    start_snap = query_fn(eff_gpu_uuid)
    adm = _check_admission_profile(start_snap, profile_cfg=prof, planned_peak_vram_mib=planned_peak_vram_mib)
    if not adm["admitted"]:
        return {
            "ok": False,
            "exit_code": int(adm["exit_code"]),
            "chunk_id": chunk_id,
            "hardware_profile": hardware_profile,
            "final_reason": str(adm["code"]),
            "details": adm,
            "aborted": True,
        }

    seq = 0
    _write_heartbeat(heartbeat_path, seq, start_snap, own_process_vram_mib=0, terminal=False)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = eff_cuda_vis

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8")
    proc: subprocess.Popen[str] | None = None
    start_mono = time.monotonic()
    max_gpu_t = float(start_snap["gpu_temp_c"])
    max_hbm_t = float(start_snap["hbm_temp_c"])
    min_free_vram = int(start_snap["free_vram_mib"])
    peak_own_vram = 0
    warnings: list[str] = []
    aborted = False
    final_reason = "UNKNOWN"
    child_rc: int | None = None

    try:
        proc = subprocess.Popen(
            child_argv,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        pgid = os.getpgid(proc.pid)
        while True:
            time.sleep(poll_interval_sec)
            seq += 1
            snap = query_fn(eff_gpu_uuid)
            max_gpu_t = max(max_gpu_t, float(snap["gpu_temp_c"]))
            max_hbm_t = max(max_hbm_t, float(snap["hbm_temp_c"]))
            min_free_vram = min(min_free_vram, int(snap["free_vram_mib"]))
            own_vram = _compute_own_process_vram_mib(snap, pgid)
            peak_own_vram = max(peak_own_vram, own_vram)
            chk = _check_loop_limits(snap, own_vram_mib=own_vram, profile_cfg=prof)
            if chk["warning"] and chk["warning"] not in warnings:
                warnings.append(str(chk["warning"]))

            _write_heartbeat(heartbeat_path, seq, snap, own_process_vram_mib=own_vram, terminal=False)

            rc_poll = proc.poll()
            if rc_poll is not None:
                child_rc = int(rc_poll)
                final_reason = "CHILD_COMPLETED" if child_rc == 0 else f"CHILD_FAILED_RC_{child_rc}"
                break
            if not chk["ok"]:
                aborted = True
                final_reason = str(chk["reason"])
                terminate_process_group(pgid, grace_sec=GRACE_KILL_SEC)
                child_rc = proc.poll()
                break
            if (time.monotonic() - start_mono) > wall_timeout_sec:
                aborted = True
                final_reason = f"WALL_TIMEOUT_EXCEEDED:{wall_timeout_sec}s"
                terminate_process_group(pgid, grace_sec=GRACE_KILL_SEC)
                child_rc = proc.poll()
                break
    except Exception as exc:
        aborted = True
        final_reason = f"SUPERVISOR_EXCEPTION:{exc}"
        if proc is not None and proc.poll() is None:
            try:
                terminate_process_group(os.getpgid(proc.pid), grace_sec=GRACE_KILL_SEC)
            except Exception:
                pass
        return {"ok": False, "exit_code": EXIT_SUPERVISOR_ERROR, "chunk_id": chunk_id, "final_reason": final_reason, "aborted": True}
    finally:
        if not log_fh.closed:
            log_fh.close()

    hbm_sensor_avail = bool(start_snap.get("hbm_temp_sensor_available", prof["require_hbm_sensor"]))
    exit_code = EXIT_OK if (not aborted and child_rc == 0) else (EXIT_THERMAL_OR_WALL_ABORT if aborted else int(child_rc or EXIT_SUPERVISOR_ERROR))
    summary = {
        "ok": exit_code == 0,
        "exit_code": exit_code,
        "schema_version": WP1_SUPERVISOR_SCHEMA,
        "chunk_id": chunk_id,
        "hardware_profile": hardware_profile,
        "gpu_uuid": eff_gpu_uuid,
        "gpu_name": str(start_snap.get("gpu_name", "unknown")),
        "aborted": aborted,
        "child_rc": child_rc,
        "final_reason": final_reason,
        "max_gpu_temp_c": max_gpu_t,
        "hbm_temp_sensor_available": hbm_sensor_avail,
        "max_hbm_temp_c": max_hbm_t if hbm_sensor_avail else None,
        "min_free_vram_mib": min_free_vram,
        "peak_own_process_vram_mib": peak_own_vram,
        "samples": seq + 1,
        "warnings": warnings,
    }
    _write_heartbeat(
        heartbeat_path,
        seq + 1,
        {
            "timestamp_ns": time.time_ns(),
            "gpu_uuid": eff_gpu_uuid,
            "gpu_temp_c": max_gpu_t,
            "hbm_temp_c": max_hbm_t,
            "free_vram_mib": min_free_vram,
            "hw_thermal_slowdown": "Unknown",
            "sw_thermal_slowdown": "Unknown",
            "compute_apps": [],
        },
        own_process_vram_mib=peak_own_vram,
        terminal=True,
        final_summary=summary,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="T048 WP1 External GPU Thermal/VRAM Supervisor")
    parser.add_argument("--chunk-id", choices=("chunk_01", "chunk_02"), required=True)
    parser.add_argument("--python-exe", type=Path, required=True)
    parser.add_argument("--worker-script", type=Path, default=SCRIPT_DIR / "stc_track_b_t048_wp1_vectorize_v1.py")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--allowlist", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--staged-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--heartbeat", type=Path, required=True)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--out-receipt", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--hardware-profile", choices=tuple(HARDWARE_PROFILES.keys()), default="server_v100s")
    parser.add_argument("--cuda-visible-devices", type=str, default=None)
    args = parser.parse_args()

    child_argv = [
        str(args.python_exe),
        "-B",
        str(args.worker_script),
        "run-chunk",
        "--chunk-id", args.chunk_id,
        "--config", str(args.config),
        "--allowlist", str(args.allowlist),
        "--assets-dir", str(args.assets_dir),
        "--staged-root", str(args.staged_root),
        "--cache-root", str(args.cache_root),
        "--heartbeat", str(args.heartbeat),
        "--out-manifest", str(args.out_manifest),
        "--out-receipt", str(args.out_receipt),
        "--device", str(args.device),
        "--hardware-profile", str(args.hardware_profile),
    ]
    res = supervise_wp1_chunk_v1(
        chunk_id=args.chunk_id,
        child_argv=child_argv,
        heartbeat_path=args.heartbeat,
        log_path=args.log_path,
        hardware_profile=args.hardware_profile,
        cuda_visible_devices=args.cuda_visible_devices,
    )
    atomic_write_json(args.summary_out, res)
    print(json.dumps(res, indent=2))
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
