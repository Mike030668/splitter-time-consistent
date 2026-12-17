#!/usr/bin/env python3
"""STC-T061 External Thermal, VRAM-Delta, Storage, Battery & Gap Watchdog Supervisor.

Enforces all local RTX 5080 Laptop safeguards (<75 C launch, 78/66 C SIGSTOP/SIGCONT,
>=80 C warn, >=82 C abort, <=3.0 s gap, battery guard, >=4096 MiB free VRAM, conservative_device_delta
<=8192 MiB, <=512 MiB storage, <=5400 s wall, <=1 Prior launch, <=4 Visual launches each <=31 calls,
fail-closed T055LaunchLedger finalization, and temperature_memory_sensor_available disclosure).
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_stage_a_t055_external_supervisor_v1 import (  # noqa: E402
    _kill_pg,
    _resolve_python_bin,
    build_heartbeat_payload,
    utc_now_iso,
)
from stc_stage_a_t055_frozen_visual_runner_v1 import T055LaunchLedger  # noqa: E402
from stc_stage_a_t055b_external_supervisor_v1 import (  # noqa: E402
    DEFAULT_MIN_BATTERY_PCT,
    query_power_supply_state,
)
from stc_stage_a_t058_vis_external_supervisor_v1 import (  # noqa: E402
    DEFAULT_ABORT_TEMP_GE_C,
    DEFAULT_COOLDOWN_PAUSE_GE_C,
    DEFAULT_COOLDOWN_RESUME_LE_C,
    DEFAULT_MAX_OBSERVATION_GAP_SEC,
    DEFAULT_POLL_INTERVAL_SEC,
    DEFAULT_RUNTIME_MIN_FREE_VRAM_MIB,
    DEFAULT_TASK_VRAM_CEILING_MIB,
    DEFAULT_WALL_TIMEOUT_SEC,
    DEFAULT_WARN_TEMP_GE_C,
    evaluate_supervisor_poll_step,
    query_gpu_telemetry_v2,
    run_hardware_only_preflight,
)
from stc_stage_a_t058_vis_external_supervisor_v2 import _dir_size_bytes  # noqa: E402
from stc_stage_a_t059_gain_core_v1 import atomic_write_json, sha256_file  # noqa: E402
from stc_t061_runner_v1 import (  # noqa: E402
    T061_STORAGE_BUDGET_MIB,
    T061_VISUAL_MAX_CALLS_PER_LAUNCH,
    T061_VISUAL_MAX_LAUNCHES,
    T061Error,
    verify_t061_manifest,
)

T061_SUPERVISOR_SCHEMA = "stc-t061-external-supervisor-v1"
T061_PRIOR_MAX_LAUNCHES = 1
STORAGE_LIMIT_BYTES = int(T061_STORAGE_BUDGET_MIB * 1024 * 1024)


def run_t061_preflight(
    *,
    task_dir: Path,
    manifest_path: Path,
    phase: str = "visual",
    hardware_profile: str = "local_rtx5080_laptop",
    verify_script_hashes: bool = True,
    query_fn: Callable[[int], dict[str, Any]] | None = None,
    power_fn: Callable[[], dict[str, Any]] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    task_dir = Path(task_dir).resolve()
    chk = verify_t061_manifest(
        manifest_path=manifest_path,
        verify_script_hashes=verify_script_hashes,
    )
    if not chk["authorized"]:
        rec = {
            "schema_version": T061_SUPERVISOR_SCHEMA,
            "command": "preflight",
            "phase": phase,
            "ready": False,
            "authorized": False,
            "error": chk["error"],
            "check_config": chk,
        }
        if out_path is not None:
            atomic_write_json(Path(out_path), rec)
        return rec

    hw = run_hardware_only_preflight(
        task_dir=task_dir,
        hardware_profile=hardware_profile,
        query_fn=query_fn,
        power_fn=power_fn,
    )
    if phase == "prior":
        ledger_path = task_dir / "receipts/t061_prior_launch_ledger_v1.json"
        max_launches = T061_PRIOR_MAX_LAUNCHES
    else:
        ledger_path = task_dir / "receipts/t061_visual_launch_ledger_v1.json"
        max_launches = T061_VISUAL_MAX_LAUNCHES

    ledger = T055LaunchLedger(ledger_path, max_launches=max_launches)
    led_raw = ledger._read_raw()
    reasons = list(hw.get("reasons", []))
    if led_raw.get("active_launch") is not None:
        reasons.append(f"ACTIVE_UNFINALIZED_LAUNCH:{led_raw['active_launch']}")
    if int(led_raw.get("launches_used", 0)) >= max_launches:
        reasons.append(f"LAUNCH_CAP_EXHAUSTED:{led_raw.get('launches_used')}/{max_launches}")
    out_bytes = _dir_size_bytes(task_dir)
    if out_bytes > STORAGE_LIMIT_BYTES:
        reasons.append(f"STORAGE_LIMIT_EXCEEDED:{out_bytes}>{STORAGE_LIMIT_BYTES}")

    rec = {
        "schema_version": T061_SUPERVISOR_SCHEMA,
        "command": "preflight",
        "phase": phase,
        "generated_at_utc": utc_now_iso(),
        "ready": len(reasons) == 0,
        "authorized": True,
        "reasons": reasons,
        "hardware_preflight": hw,
        "out_dir_bytes": out_bytes,
        "storage_limit_bytes": STORAGE_LIMIT_BYTES,
        "launches_used": int(led_raw.get("launches_used", 0)),
        "max_launches": max_launches,
    }
    if out_path is not None:
        atomic_write_json(Path(out_path), rec)
    return rec


def _supervise_t061_subprocess(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    phase: str,
    cmd: Sequence[str],
    ledger_path: Path,
    max_launches: int,
    hardware_profile: str = "local_rtx5080_laptop",
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
    max_observation_gap_sec: float = DEFAULT_MAX_OBSERVATION_GAP_SEC,
    wall_timeout_sec: float = DEFAULT_WALL_TIMEOUT_SEC,
    storage_limit_bytes: int = STORAGE_LIMIT_BYTES,
    min_battery_pct: float = DEFAULT_MIN_BATTERY_PCT,
    verify_script_hashes: bool = True,
    query_fn: Callable[[int], dict[str, Any]] | None = None,
    power_fn: Callable[[], dict[str, Any]] | None = None,
    skip_hardware_preflight: bool = False,
    out_path: Path | None = None,
) -> dict[str, Any]:
    task_dir = Path(task_dir).resolve()
    receipts_dir = task_dir / "receipts"
    sup_dir = receipts_dir / "supervisor"
    sup_dir.mkdir(parents=True, exist_ok=True)
    heartbeat_path = sup_dir / f"t061_{phase}_thermal_heartbeat.json"
    telemetry_jsonl = sup_dir / f"t061_{phase}_telemetry_{nonce}.jsonl"
    stdout_log = sup_dir / f"runner_{phase}_{nonce}.stdout.log"
    stderr_log = sup_dir / f"runner_{phase}_{nonce}.stderr.log"

    if not skip_hardware_preflight:
        pre = run_t061_preflight(
            task_dir=task_dir,
            manifest_path=manifest_path,
            phase=phase,
            hardware_profile=hardware_profile,
            verify_script_hashes=verify_script_hashes,
            query_fn=query_fn,
            power_fn=power_fn,
        )
        if not pre["ready"]:
            raise T061Error(f"PREFLIGHT_FAILED:{pre.get('error') or pre.get('reasons')}")

    ledger = T055LaunchLedger(ledger_path, max_launches=max_launches)
    ledger.reserve(
        nonce,
        hardware_profile=hardware_profile,
        manifest_sha256=sha256_file(Path(manifest_path)),
    )

    qfn = query_fn or query_gpu_telemetry_v2
    pfn = power_fn or query_power_supply_state
    init_snap = qfn(0)
    baseline_used_mib = float(init_snap["memory_used_mib"])
    sample_seq = 0
    atomic_write_json(
        heartbeat_path,
        build_heartbeat_payload(init_snap, hardware_profile=hardware_profile, sample_seq=sample_seq),
    )

    t_start = time.monotonic()
    last_obs_t = t_start
    max_gap_sec = 0.0
    peak_gpu_temp = float(init_snap["gpu_temp_c"])
    min_free_vram = float(init_snap["memory_free_mib"])
    peak_eff_vram = 0.0
    peak_out_bytes = _dir_size_bytes(task_dir)
    warn_events = 0
    cooldown_pauses = 0
    cooldown_sec = 0.0
    paused = False
    pause_t0: float | None = None
    abort_reason: str | None = None
    vram_modes_seen: set[str] = set()
    mem_sensor_avail = bool(init_snap.get("temperature_memory_sensor_available", False))

    with stdout_log.open("w", encoding="utf-8") as fout, stderr_log.open("w", encoding="utf-8") as ferr, telemetry_jsonl.open("a", encoding="utf-8") as tfh:
        proc = subprocess.Popen(list(cmd), stdout=fout, stderr=ferr, start_new_session=True)
        try:
            while True:
                rc = proc.poll()
                now_t = time.monotonic()
                gap = now_t - last_obs_t
                max_gap_sec = max(max_gap_sec, gap)
                last_obs_t = now_t

                snap = qfn(0)
                pwr = pfn()
                out_bytes = _dir_size_bytes(task_dir)
                peak_out_bytes = max(peak_out_bytes, out_bytes)
                peak_gpu_temp = max(peak_gpu_temp, float(snap["gpu_temp_c"]))
                min_free_vram = min(min_free_vram, float(snap["memory_free_mib"]))

                step = evaluate_supervisor_poll_step(
                    snap=snap,
                    power_snap=pwr,
                    baseline_memory_used_mib=baseline_used_mib,
                    child_pids=(proc.pid,),
                    min_battery_pct=min_battery_pct,
                    abort_temp_ge_c=DEFAULT_ABORT_TEMP_GE_C,
                    warn_temp_ge_c=DEFAULT_WARN_TEMP_GE_C,
                    pause_temp_ge_c=DEFAULT_COOLDOWN_PAUSE_GE_C,
                    resume_temp_le_c=DEFAULT_COOLDOWN_RESUME_LE_C,
                    min_runtime_free_vram_mib=DEFAULT_RUNTIME_MIN_FREE_VRAM_MIB,
                    task_vram_ceiling_mib=DEFAULT_TASK_VRAM_CEILING_MIB,
                    currently_paused=paused,
                )
                va = step["vram_accounting"]
                peak_eff_vram = max(peak_eff_vram, float(va["effective_task_vram_mib"]))
                vram_modes_seen.add(str(va["vram_accounting_mode"]))
                if step["warn"]:
                    warn_events += 1

                sample_seq += 1
                atomic_write_json(
                    heartbeat_path,
                    build_heartbeat_payload(snap, hardware_profile=hardware_profile, sample_seq=sample_seq),
                )
                tfh.write(
                    json.dumps(
                        {
                            "seq": sample_seq,
                            "ts_utc": utc_now_iso(),
                            "gpu_temp_c": snap["gpu_temp_c"],
                            "memory_free_mib": snap["memory_free_mib"],
                            "effective_task_vram_mib": va["effective_task_vram_mib"],
                            "out_dir_bytes": out_bytes,
                            "action": step["action"],
                            "gap_sec": round(gap, 4),
                        }
                    )
                    + "\n"
                )
                tfh.flush()

                if gap > float(max_observation_gap_sec):
                    abort_reason = f"OBSERVATION_GAP_EXCEEDED:{gap:.3f}>{max_observation_gap_sec:.3f}"
                elif out_bytes > int(storage_limit_bytes):
                    abort_reason = f"STORAGE_LIMIT_ABORT:{out_bytes}>{storage_limit_bytes}"
                elif (now_t - t_start) > float(wall_timeout_sec):
                    abort_reason = f"WALL_TIMEOUT_ABORT:{now_t - t_start:.1f}>{wall_timeout_sec:.1f}"
                elif step["abort_reason"] is not None:
                    abort_reason = str(step["abort_reason"])

                if abort_reason is not None:
                    if paused:
                        _kill_pg(proc.pid, signal.SIGCONT)
                        paused = False
                    _kill_pg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        _kill_pg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=3.0)
                    break

                if rc is not None:
                    break

                if step["action"] == "SIGSTOP" and not paused:
                    _kill_pg(proc.pid, signal.SIGSTOP)
                    paused = True
                    cooldown_pauses += 1
                    pause_t0 = time.monotonic()
                elif step["action"] == "SIGCONT" and paused:
                    _kill_pg(proc.pid, signal.SIGCONT)
                    paused = False
                    if pause_t0 is not None:
                        cooldown_sec += max(0.0, time.monotonic() - pause_t0)
                        pause_t0 = None

                time.sleep(float(poll_interval_sec))
        finally:
            if paused and proc.poll() is None:
                _kill_pg(proc.pid, signal.SIGCONT)
            if pause_t0 is not None:
                cooldown_sec += max(0.0, time.monotonic() - pause_t0)

    child_rc = proc.returncode
    status = "ABORTED" if abort_reason is not None else ("COMPLETED" if child_rc == 0 else f"FAILED_RC_{child_rc}")
    if ledger._read_raw().get("active_launch") is not None:
        ledger.finalize(nonce, status=status if status in ("COMPLETED", "ABORTED") else "ABORTED", decoded_calls=0)

    summary = {
        "schema_version": T061_SUPERVISOR_SCHEMA,
        "phase": phase,
        "generated_at_utc": utc_now_iso(),
        "nonce": nonce,
        "status": status,
        "child_rc": child_rc,
        "abort_reason": abort_reason,
        "samples": sample_seq,
        "wall_sec": round(time.monotonic() - t_start, 3),
        "peak_gpu_temp_c": round(peak_gpu_temp, 2),
        "temperature_memory_sensor_available": mem_sensor_avail,
        "unavailable_sensor_note": None if mem_sensor_avail else "temperature.memory unsupported (null) on RTX 5080 Laptop driver",
        "baseline_memory_used_mib": round(baseline_used_mib, 2),
        "min_free_vram_mib": round(min_free_vram, 2),
        "peak_effective_task_vram_mib": round(peak_eff_vram, 2),
        "vram_accounting_modes_observed": sorted(vram_modes_seen),
        "vram_proxy_disclosure": "conservative_device_delta is a total-device VRAM delta proxy when container PID namespace hides compute-apps; not exact per-task memory.",
        "peak_out_dir_bytes": peak_out_bytes,
        "storage_limit_bytes": int(storage_limit_bytes),
        "max_observed_gap_sec": round(max_gap_sec, 4),
        "warn_events": warn_events,
        "cooldown_pauses": cooldown_pauses,
        "cooldown_sec": round(cooldown_sec, 3),
    }
    atomic_write_json(sup_dir / f"t061_{phase}_supervisor_summary_{nonce}.json", summary)
    if out_path is not None:
        atomic_write_json(Path(out_path), summary)
    return summary


def supervise_t061_prior(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    t055b_prior_npz_path: Path,
    hardware_profile: str = "local_rtx5080_laptop",
    verify_script_hashes: bool = True,
    query_fn: Callable[[int], dict[str, Any]] | None = None,
    power_fn: Callable[[], dict[str, Any]] | None = None,
    child_cmd_override: Sequence[str] | None = None,
    skip_hardware_preflight: bool = False,
    out_path: Path | None = None,
) -> dict[str, Any]:
    task_dir = Path(task_dir).resolve()
    if child_cmd_override is not None:
        cmd = list(child_cmd_override)
    else:
        py = _resolve_python_bin(None)
        cmd = [
            py,
            str(SCRIPT_DIR / "stc_t061_runner_v1.py"),
            "run-prior",
            "--task-dir",
            str(task_dir),
            "--execution-manifest",
            str(Path(manifest_path).resolve()),
            "--nonce",
            str(nonce),
            "--t055b-prior-npz",
            str(Path(t055b_prior_npz_path).resolve()),
        ]
    return _supervise_t061_subprocess(
        task_dir=task_dir,
        manifest_path=manifest_path,
        nonce=nonce,
        phase="prior",
        cmd=cmd,
        ledger_path=task_dir / "receipts/t061_prior_launch_ledger_v1.json",
        max_launches=T061_PRIOR_MAX_LAUNCHES,
        hardware_profile=hardware_profile,
        verify_script_hashes=verify_script_hashes,
        query_fn=query_fn,
        power_fn=power_fn,
        skip_hardware_preflight=skip_hardware_preflight,
        out_path=out_path,
    )


def supervise_t061_visual(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    max_calls_this_launch: int = T061_VISUAL_MAX_CALLS_PER_LAUNCH,
    hardware_profile: str = "local_rtx5080_laptop",
    verify_script_hashes: bool = True,
    query_fn: Callable[[int], dict[str, Any]] | None = None,
    power_fn: Callable[[], dict[str, Any]] | None = None,
    child_cmd_override: Sequence[str] | None = None,
    skip_hardware_preflight: bool = False,
    out_path: Path | None = None,
) -> dict[str, Any]:
    if int(max_calls_this_launch) < 1 or int(max_calls_this_launch) > T061_VISUAL_MAX_CALLS_PER_LAUNCH:
        raise T061Error(f"INVALID_MAX_CALLS_THIS_LAUNCH:{max_calls_this_launch}")
    task_dir = Path(task_dir).resolve()
    if child_cmd_override is not None:
        cmd = list(child_cmd_override)
    else:
        py = _resolve_python_bin(None)
        cmd = [
            py,
            str(SCRIPT_DIR / "stc_t061_runner_v1.py"),
            "run-visual",
            "--task-dir",
            str(task_dir),
            "--execution-manifest",
            str(Path(manifest_path).resolve()),
            "--nonce",
            str(nonce),
            "--max-calls-this-launch",
            str(int(max_calls_this_launch)),
        ]
    return _supervise_t061_subprocess(
        task_dir=task_dir,
        manifest_path=manifest_path,
        nonce=nonce,
        phase="visual",
        cmd=cmd,
        ledger_path=task_dir / "receipts/t061_visual_launch_ledger_v1.json",
        max_launches=T061_VISUAL_MAX_LAUNCHES,
        hardware_profile=hardware_profile,
        verify_script_hashes=verify_script_hashes,
        query_fn=query_fn,
        power_fn=power_fn,
        skip_hardware_preflight=skip_hardware_preflight,
        out_path=out_path,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="STC-T061 External Watchdog Supervisor")
    sub = ap.add_subparsers(dest="command", required=True)

    p_hw = sub.add_parser("preflight-hardware-only")
    p_hw.add_argument("--task-dir", required=True)
    p_hw.add_argument("--hardware-profile", default="local_rtx5080_laptop")
    p_hw.add_argument("--out", default=None)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--task-dir", required=True)
    p_pre.add_argument("--execution-manifest", required=True)
    p_pre.add_argument("--phase", choices=("prior", "visual"), default="visual")
    p_pre.add_argument("--out", default=None)

    p_pr = sub.add_parser("launch-prior")
    p_pr.add_argument("--task-dir", required=True)
    p_pr.add_argument("--execution-manifest", required=True)
    p_pr.add_argument("--nonce", required=True)
    p_pr.add_argument("--t055b-prior-npz", required=True)
    p_pr.add_argument("--out", default=None)

    p_vis = sub.add_parser("launch-visual")
    p_vis.add_argument("--task-dir", required=True)
    p_vis.add_argument("--execution-manifest", required=True)
    p_vis.add_argument("--nonce", required=True)
    p_vis.add_argument("--max-calls-this-launch", type=int, default=T061_VISUAL_MAX_CALLS_PER_LAUNCH)
    p_vis.add_argument("--out", default=None)

    args = ap.parse_args(argv)
    if args.command == "preflight-hardware-only":
        rec = run_hardware_only_preflight(
            task_dir=Path(args.task_dir),
            hardware_profile=args.hardware_profile,
            out_path=Path(args.out) if args.out else None,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["ready"] else 4

    if args.command == "preflight":
        rec = run_t061_preflight(
            task_dir=Path(args.task_dir),
            manifest_path=Path(args.execution_manifest),
            phase=str(args.phase),
            out_path=Path(args.out) if args.out else None,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["ready"] else (3 if not rec.get("authorized") else 4)

    if args.command == "launch-prior":
        rec = supervise_t061_prior(
            task_dir=Path(args.task_dir),
            manifest_path=Path(args.execution_manifest),
            nonce=str(args.nonce),
            t055b_prior_npz_path=Path(args.t055b_prior_npz),
            out_path=Path(args.out) if args.out else None,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["status"] == "COMPLETED" else 1

    if args.command == "launch-visual":
        rec = supervise_t061_visual(
            task_dir=Path(args.task_dir),
            manifest_path=Path(args.execution_manifest),
            nonce=str(args.nonce),
            max_calls_this_launch=int(args.max_calls_this_launch),
            out_path=Path(args.out) if args.out else None,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["status"] == "COMPLETED" else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
