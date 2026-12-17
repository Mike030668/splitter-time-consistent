#!/usr/bin/env python3
"""Independent Fail-Closed External GPU Thermal, VRAM Admission & PG Supervisor v1 for S3P VP1 (T043).

Enforces `SERVER_GPU_THERMAL_PROFILE_V1` (<80C start, >=82C warn, >=83C GPU abort, >=85C HBM abort)
and `SHARED_SERVER_GPU_MLOPS_V1` (headroom 2560 MiB, ceiling 16384 MiB), continuous `<=3.0s`
observation gap bound, PGID cleanup, `RESERVED -> ABORTED` fail-closed finalization, and
explicit subprocess pipe closure.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Mapping

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_track_b_s3p_vp1_runtime_v1 import (  # noqa: E402
    OneShotNonceLedger,
    atomic_write_json,
    normalize_gpu_uuid,
    sha256_file,
    verify_stage_execution_manifest_v1,
)


SUPERVISOR_SCHEMA = "s3p-vp1-external-thermal-supervisor-v1"
SERVER_THERMAL_PROFILE_ID = "SERVER_GPU_THERMAL_PROFILE_V1"
GPU_ADMISSION_PROFILE_ID = "SHARED_SERVER_GPU_MLOPS_V1"

TARGET_GPU_UUID = "GPU-9a1051e8-5733-33f8-064f-31285c06ce5e"
TARGET_GPU_INDEX = 1
GPU_TEMP_START_MAX_C = 80.0
GPU_TEMP_WARNING_C = 82.0
GPU_TEMP_ABORT_C = 83.0
GPU_HBM_TEMP_ABORT_C = 85.0
THERMAL_POLL_INTERVAL_SEC = 0.8
QUERY_TIMEOUT_SEC = 2.0
MAX_OBSERVATION_GAP_SEC = 3.0
WALL_TIMEOUT_SEC = 1800.0
GRACE_KILL_SEC = 3.0

TASK_PEAK_VRAM_CEILING_MIB = 16384
SHARED_GPU_OWNER_HEADROOM_MIB = 2560

EXIT_OK = 0
EXIT_PAUSED_INSUFFICIENT_VRAM = 4
EXIT_THERMAL_START_REJECTED = 5
EXIT_THERMAL_OR_WALL_ABORT = 6
EXIT_SUPERVISOR_ERROR = 7

_SYNTHETIC_TEST_TOKEN = object()


class SupervisorFailure(RuntimeError):
    """Fail-closed supervisor error."""


def _parse_required_float(raw: Any, label: str) -> float:
    text = str(raw).strip()
    if text in ("", "N/A", "[N/A]", "None", "null"):
        raise SupervisorFailure(f"Missing or N/A nvidia-smi telemetry for {label}: {raw!r}")
    try:
        return float(text)
    except ValueError as exc:
        raise SupervisorFailure(f"Non-numeric nvidia-smi telemetry for {label}: {raw!r}") from exc


def _parse_required_int(raw: Any, label: str) -> int:
    val = _parse_required_float(raw, label)
    if not val.is_integer():
        raise SupervisorFailure(f"Expected integer nvidia-smi value for {label}, got {raw!r}")
    return int(val)


def _pgid_pids(pgid: int) -> set[int]:
    pids: set[int] = set()
    proc_root = Path("/proc")
    if proc_root.exists():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                if os.getpgid(pid) == pgid:
                    pids.add(pid)
            except (ProcessLookupError, PermissionError, OSError):
                continue
    return pids


def query_nvidia_smi_snapshot(gpu_uuid: str = TARGET_GPU_UUID, *, query_timeout_sec: float = QUERY_TIMEOUT_SEC) -> dict[str, Any]:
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

    hw_throt = matched[9].strip()
    sw_throt = matched[10].strip()
    if hw_throt in ("N/A", "[N/A]", "") or sw_throt in ("N/A", "[N/A]", ""):
        raise SupervisorFailure(f"Missing thermal throttle indicator: hw={hw_throt!r} sw={sw_throt!r}")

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
        "gpu_temp_c": _parse_required_float(matched[3], "temperature.gpu"),
        "hbm_temp_c": _parse_required_float(matched[4], "temperature.memory"),
        "total_vram_mib": _parse_required_int(matched[5], "memory.total"),
        "free_vram_mib": _parse_required_int(matched[6], "memory.free"),
        "used_vram_mib": _parse_required_int(matched[7], "memory.used"),
        "utilization_gpu_pct": _parse_required_float(matched[8], "utilization.gpu"),
        "hw_thermal_slowdown": hw_throt,
        "sw_thermal_slowdown": sw_throt,
        "co_tenant_processes": len(pid_vram_mib),
        "pid_vram_mib": pid_vram_mib,
    }


def _compute_own_process_vram_mib(obs: Mapping[str, Any], pgid: int | None) -> int:
    if "own_process_vram_mib" in obs and obs["own_process_vram_mib"] is not None:
        return int(obs["own_process_vram_mib"])
    pid_map = obs.get("pid_vram_mib")
    if not isinstance(pid_map, Mapping) or pgid is None:
        return 0
    pg_pids = _pgid_pids(pgid)
    pg_pids.add(pgid)
    return sum(int(mem) for pid, mem in pid_map.items() if int(pid) in pg_pids)


def check_vram_and_thermal_admission(
    obs: Mapping[str, Any],
    *,
    planned_peak_vram_mib: int,
    owner_headroom_mib: int = SHARED_GPU_OWNER_HEADROOM_MIB,
    task_vram_ceiling_mib: int = TASK_PEAK_VRAM_CEILING_MIB,
) -> dict[str, Any]:
    if planned_peak_vram_mib <= 0 or planned_peak_vram_mib > task_vram_ceiling_mib:
        raise SupervisorFailure(f"planned_peak_vram_mib={planned_peak_vram_mib} outside (0, {task_vram_ceiling_mib}]")
    gpu_t = _parse_required_float(obs.get("gpu_temp_c"), "gpu_temp_c")
    hbm_t = _parse_required_float(obs.get("hbm_temp_c"), "hbm_temp_c")
    free_mib = _parse_required_int(obs.get("free_vram_mib"), "free_vram_mib")

    required_free_mib = int(planned_peak_vram_mib) + int(owner_headroom_mib)
    if free_mib < required_free_mib:
        return {
            "admitted": False,
            "exit_code": EXIT_PAUSED_INSUFFICIENT_VRAM,
            "code": "PAUSED_INSUFFICIENT_VRAM",
            "free_vram_mib": free_mib,
            "required_free_mib": required_free_mib,
        }
    if not (gpu_t < GPU_TEMP_START_MAX_C) or gpu_t >= GPU_TEMP_ABORT_C or hbm_t >= GPU_HBM_TEMP_ABORT_C:
        return {
            "admitted": False,
            "exit_code": EXIT_THERMAL_START_REJECTED,
            "code": "THERMAL_START_GATE_REJECTED",
            "gpu_temp_c": gpu_t,
            "hbm_temp_c": hbm_t,
        }
    return {
        "admitted": True,
        "exit_code": EXIT_OK,
        "code": "ADMITTED",
        "free_vram_mib": free_mib,
        "required_free_mib": required_free_mib,
        "gpu_temp_c": gpu_t,
        "hbm_temp_c": hbm_t,
    }


def terminate_process_group(pgid: int, *, grace_sec: float = GRACE_KILL_SEC) -> None:
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_sec
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return


def _write_heartbeat(
    path: Path,
    seq: int,
    obs: Mapping[str, Any],
    *,
    own_process_vram_mib: int,
    terminal: bool = False,
    final_summary: Mapping[str, Any] | None = None,
    now_ns: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": SUPERVISOR_SCHEMA,
        "sample_seq": seq,
        "timestamp_ns": time.time_ns() if now_ns is None else int(now_ns),
        "gpu_uuid": obs.get("gpu_uuid", TARGET_GPU_UUID),
        "gpu_temp_c": float(obs["gpu_temp_c"]),
        "hbm_temp_c": float(obs["hbm_temp_c"]),
        "free_vram_mib": int(obs["free_vram_mib"]),
        "own_process_vram_mib": int(own_process_vram_mib),
        "co_tenant_processes": int(obs.get("co_tenant_processes", 0)),
        "hw_thermal_slowdown": str(obs.get("hw_thermal_slowdown", "Not Active")),
        "sw_thermal_slowdown": str(obs.get("sw_thermal_slowdown", "Not Active")),
        "terminal": bool(terminal),
    }
    if final_summary is not None:
        payload["terminal_summary"] = dict(final_summary)
    atomic_write_json(path, payload)
    return payload


def run_supervised_vp1_command(
    *,
    child_cmd: list[str],
    heartbeat_path: Path,
    ledger_path: Path,
    stage: str,
    nonce: str,
    planned_peak_vram_mib: int,
    task_vram_ceiling_mib: int = TASK_PEAK_VRAM_CEILING_MIB,
    owner_headroom_mib: int = SHARED_GPU_OWNER_HEADROOM_MIB,
    poll_interval_sec: float = THERMAL_POLL_INTERVAL_SEC,
    query_timeout_sec: float = QUERY_TIMEOUT_SEC,
    max_observation_gap_sec: float = MAX_OBSERVATION_GAP_SEC,
    wall_timeout_sec: float = WALL_TIMEOUT_SEC,
    gpu_uuid: str = TARGET_GPU_UUID,
    cuda_visible_devices: str | None = str(TARGET_GPU_INDEX),
    nvidia_smi_probe: Callable[[str], Mapping[str, Any]] | None = None,
    _test_token: object | None = None,
) -> dict[str, Any]:
    if nvidia_smi_probe is not None and _test_token is not _SYNTHETIC_TEST_TOKEN:
        raise SupervisorFailure("custom nvidia_smi_probe permitted only with internal _SYNTHETIC_TEST_TOKEN")

    def _probe(u: str) -> Mapping[str, Any]:
        if nvidia_smi_probe is not None:
            return nvidia_smi_probe(u)
        return query_nvidia_smi_snapshot(u, query_timeout_sec=query_timeout_sec)

    init_obs = _probe(gpu_uuid)
    admission = check_vram_and_thermal_admission(
        init_obs,
        planned_peak_vram_mib=planned_peak_vram_mib,
        owner_headroom_mib=owner_headroom_mib,
        task_vram_ceiling_mib=task_vram_ceiling_mib,
    )
    if not admission["admitted"]:
        return {
            "ok": False,
            "exit_code": admission["exit_code"],
            "reason": admission["code"],
            "admission": admission,
            "child_spawned": False,
            "ledger_touched": False,
        }

    seq = 0
    _write_heartbeat(heartbeat_path, seq, init_obs, own_process_vram_mib=0)
    last_good_obs = dict(init_obs)
    max_gpu_t = float(init_obs["gpu_temp_c"])
    max_hbm_t = float(init_obs["hbm_temp_c"])
    min_free_mib = int(init_obs["free_vram_mib"])
    peak_own_vram_mib = 0

    start_mono = time.monotonic()
    last_good_mono = start_mono
    warnings: list[str] = []

    child_env = dict(os.environ)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    if cuda_visible_devices is not None:
        child_env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)

    proc = subprocess.Popen(child_cmd, start_new_session=True, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pgid = os.getpgid(proc.pid)
    abort_reason: str | None = None
    child_rc: int | None = None

    try:
        while True:
            ret = proc.poll()
            if ret is not None:
                child_rc = int(ret)
                break
            now_mono = time.monotonic()
            if (now_mono - start_mono) > wall_timeout_sec:
                abort_reason = f"WALL_TIMEOUT_EXCEEDED ({now_mono - start_mono:.2f}s > {wall_timeout_sec}s)"
                break
            if (now_mono - last_good_mono) > max_observation_gap_sec:
                abort_reason = f"OBSERVATION_GAP_EXCEEDED ({now_mono - last_good_mono:.2f}s > {max_observation_gap_sec}s)"
                break

            try:
                obs = _probe(gpu_uuid)
                after_mono = time.monotonic()
                if (after_mono - last_good_mono) > max_observation_gap_sec:
                    abort_reason = (
                        f"OBSERVATION_GAP_EXCEEDED_AFTER_QUERY ({after_mono - last_good_mono:.2f}s > {max_observation_gap_sec}s)"
                    )
                    break

                gpu_t = _parse_required_float(obs.get("gpu_temp_c"), "gpu_temp_c")
                hbm_t = _parse_required_float(obs.get("hbm_temp_c"), "hbm_temp_c")
                free_mib = _parse_required_int(obs.get("free_vram_mib"), "free_vram_mib")
                own_mib = _compute_own_process_vram_mib(obs, pgid)

                max_gpu_t = max(max_gpu_t, gpu_t)
                max_hbm_t = max(max_hbm_t, hbm_t)
                min_free_mib = min(min_free_mib, free_mib)
                peak_own_vram_mib = max(peak_own_vram_mib, own_mib)
                last_good_obs = dict(obs)

                seq += 1
                _write_heartbeat(heartbeat_path, seq, obs, own_process_vram_mib=own_mib)
                last_good_mono = after_mono

                if gpu_t >= GPU_TEMP_WARNING_C:
                    warnings.append(f"THERMAL_WARNING seq={seq} gpu={gpu_t}C")
                if gpu_t >= GPU_TEMP_ABORT_C or hbm_t >= GPU_HBM_TEMP_ABORT_C:
                    abort_reason = f"THERMAL_ABORT gpu={gpu_t}C hbm={hbm_t}C"
                    break
                if free_mib < owner_headroom_mib:
                    abort_reason = f"FREE_VRAM_HEADROOM_BREACHED ({free_mib} MiB < {owner_headroom_mib} MiB)"
                    break
                if own_mib > task_vram_ceiling_mib:
                    abort_reason = f"OWN_PROCESS_VRAM_CEILING_EXCEEDED ({own_mib} MiB > {task_vram_ceiling_mib} MiB)"
                    break
            except Exception as exc:
                if (time.monotonic() - last_good_mono) > max_observation_gap_sec:
                    abort_reason = f"OBSERVATION_GAP_EXCEEDED: {exc}"
                    break
            time.sleep(min(poll_interval_sec, 0.2))
    finally:
        if proc.poll() is None:
            terminate_process_group(pgid)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        stdout_txt, stderr_txt = proc.communicate()
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None and not pipe.closed:
                try:
                    pipe.close()
                except Exception:
                    pass

    try:
        end_obs = _probe(gpu_uuid)
        max_gpu_t = max(max_gpu_t, _parse_required_float(end_obs.get("gpu_temp_c"), "gpu_temp_c"))
        max_hbm_t = max(max_hbm_t, _parse_required_float(end_obs.get("hbm_temp_c"), "hbm_temp_c"))
        min_free_mib = min(min_free_mib, _parse_required_int(end_obs.get("free_vram_mib"), "free_vram_mib"))
    except Exception:
        end_obs = last_good_obs

    reason_str = abort_reason or ("CHILD_COMPLETED" if child_rc == 0 else f"CHILD_NONZERO_EXIT_{child_rc}")
    ledger_finalized: dict[str, Any] | None = None
    if abort_reason is not None or (child_rc is not None and child_rc != 0):
        if ledger_path.exists():
            data = json.loads(ledger_path.read_text(encoding="utf-8"))
            entry_key = f"{stage}:{nonce}"
            entry = data.get("entries", {}).get(entry_key)
            if isinstance(entry, Mapping) and entry.get("status") == "RESERVED":
                ledger = OneShotNonceLedger(ledger_path, stage=stage)
                ledger_finalized = ledger.finalize(nonce, status="ABORTED", reason=reason_str)

    seq += 1
    terminal_summary = {
        "stage": stage,
        "nonce": nonce,
        "child_rc": child_rc,
        "final_reason": reason_str,
        "aborted": abort_reason is not None,
        "max_gpu_temp_c": max_gpu_t,
        "max_hbm_temp_c": max_hbm_t,
        "min_free_vram_mib": min_free_mib,
        "peak_own_process_vram_mib": peak_own_vram_mib,
        "samples": seq + 1,
        "warnings": warnings,
    }
    _write_heartbeat(
        heartbeat_path,
        seq,
        end_obs,
        own_process_vram_mib=peak_own_vram_mib,
        terminal=True,
        final_summary=terminal_summary,
    )

    if abort_reason is not None:
        return {
            "ok": False,
            "exit_code": EXIT_THERMAL_OR_WALL_ABORT,
            "reason": abort_reason,
            "child_spawned": True,
            "child_rc": child_rc,
            "terminal_summary": terminal_summary,
            "ledger_finalized": ledger_finalized,
            "child_stdout": stdout_txt,
            "child_stderr": stderr_txt,
        }
    return {
        "ok": child_rc == 0,
        "exit_code": child_rc if child_rc is not None else EXIT_SUPERVISOR_ERROR,
        "reason": reason_str,
        "child_spawned": True,
        "child_rc": child_rc,
        "terminal_summary": terminal_summary,
        "ledger_finalized": ledger_finalized,
        "child_stdout": stdout_txt,
        "child_stderr": stderr_txt,
    }


def build_pinned_runtime_child_cmd(
    *,
    runtime_py: Path,
    config_path: Path,
    manifest_path: Path,
    roster_path: Path,
    allowlist_path: Path,
    assets_dir: Path,
    stage1_receipt: Path,
    stage2_receipt: Path,
    vp0_stage3_receipt: Path,
    staged_dir: Path,
    cache_root: Path,
    heartbeat_path: Path,
    ledger_path: Path,
    receipt_out: Path,
    with_prospective_text: bool = True,
) -> list[str]:
    supervisor_py = Path(__file__).resolve()
    cmd = [
        sys.executable,
        "-B",
        str(runtime_py),
        "run-vp1",
        "--config",
        str(config_path),
        "--manifest",
        str(manifest_path),
        "--supervisor",
        str(supervisor_py),
        "--roster",
        str(roster_path),
        "--allowlist",
        str(allowlist_path),
        "--assets-dir",
        str(assets_dir),
        "--stage1-receipt",
        str(stage1_receipt),
        "--stage2-receipt",
        str(stage2_receipt),
        "--vp0-stage3-receipt",
        str(vp0_stage3_receipt),
        "--staged-dir",
        str(staged_dir),
        "--cache-root",
        str(cache_root),
        "--heartbeat",
        str(heartbeat_path),
        "--ledger",
        str(ledger_path),
        "--receipt-out",
        str(receipt_out),
        "--device",
        "cuda:0",
    ]
    if with_prospective_text:
        cmd.append("--with-prospective-text")
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S3P VP1 External Thermal & VRAM Supervisor v1 (T043)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_check = sub.add_parser("check-policy")
    p_check.add_argument("--runtime", type=Path, default=SCRIPT_DIR / "stc_track_b_s3p_vp1_runtime_v1.py")

    p = sub.add_parser("run-vp1")
    p.add_argument("--config", type=Path, default=SCRIPT_DIR / "s3p_track_b_vp1_runtime_v1.template.json")
    p.add_argument("--runtime", type=Path, default=SCRIPT_DIR / "stc_track_b_s3p_vp1_runtime_v1.py")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--allowlist", type=Path, required=True)
    p.add_argument("--assets-dir", type=Path, required=True)
    p.add_argument("--stage1-receipt", type=Path, required=True)
    p.add_argument("--stage2-receipt", type=Path, required=True)
    p.add_argument("--vp0-stage3-receipt", type=Path, required=True)
    p.add_argument("--staged-dir", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--heartbeat", type=Path, required=True)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--receipt-out", type=Path, required=True)
    p.add_argument("--planned-peak-vram-mib", type=int, default=14336)

    args = parser.parse_args(argv)
    if args.cmd == "check-policy":
        rt_sha, _ = sha256_file(args.runtime, allow_symlink=False)
        print(
            json.dumps(
                {
                    "ok": True,
                    "schema": SUPERVISOR_SCHEMA,
                    "thermal_profile": SERVER_THERMAL_PROFILE_ID,
                    "gpu_admission_profile": GPU_ADMISSION_PROFILE_ID,
                    "start_lt_c": GPU_TEMP_START_MAX_C,
                    "abort_gpu_ge_c": GPU_TEMP_ABORT_C,
                    "abort_hbm_ge_c": GPU_HBM_TEMP_ABORT_C,
                    "query_timeout_sec": QUERY_TIMEOUT_SEC,
                    "max_observation_gap_sec": MAX_OBSERVATION_GAP_SEC,
                    "task_vram_ceiling_mib": TASK_PEAK_VRAM_CEILING_MIB,
                    "shared_gpu_owner_headroom_mib": SHARED_GPU_OWNER_HEADROOM_MIB,
                    "runtime_sha256": rt_sha,
                }
            )
        )
        return 0

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected_pins = {
        "config_json": args.config,
        "runtime_py": args.runtime,
        "supervisor_py": Path(__file__).resolve(),
        "roster_csv": args.roster,
        "allowlist_json": args.allowlist,
    }
    man_ver = verify_stage_execution_manifest_v1(
        man,
        cfg=cfg,
        expected_stage="stage3_vp1",
        expected_file_paths=expected_pins,
        stage1_receipt_path=args.stage1_receipt,
        stage2_receipt_path=args.stage2_receipt,
        vp0_stage3_receipt_path=args.vp0_stage3_receipt,
    )

    child_cmd = build_pinned_runtime_child_cmd(
        runtime_py=args.runtime,
        config_path=args.config,
        manifest_path=args.manifest,
        roster_path=args.roster,
        allowlist_path=args.allowlist,
        assets_dir=args.assets_dir,
        stage1_receipt=args.stage1_receipt,
        stage2_receipt=args.stage2_receipt,
        vp0_stage3_receipt=args.vp0_stage3_receipt,
        staged_dir=args.staged_dir,
        cache_root=args.cache_root,
        heartbeat_path=args.heartbeat,
        ledger_path=args.ledger,
        receipt_out=args.receipt_out,
        with_prospective_text=bool(man_ver["prospective_text_authorized"]),
    )

    tgt = cfg["execution_target"]
    therm = cfg["thermal_and_vram_policy"]
    res = run_supervised_vp1_command(
        child_cmd=child_cmd,
        heartbeat_path=args.heartbeat,
        ledger_path=args.ledger,
        stage="stage3_vp1",
        nonce=man_ver["nonce"],
        planned_peak_vram_mib=int(args.planned_peak_vram_mib),
        task_vram_ceiling_mib=int(therm["task_vram_ceiling_mib"]),
        owner_headroom_mib=int(therm["shared_gpu_owner_headroom_mib"]),
        poll_interval_sec=float(therm["poll_interval_sec"]),
        query_timeout_sec=float(therm["query_timeout_sec"]),
        max_observation_gap_sec=float(therm["max_observation_gap_sec"]),
        gpu_uuid=str(tgt["gpu_uuid"]),
        cuda_visible_devices=str(tgt["gpu_index"]),
    )
    print(json.dumps({k: v for k, v in res.items() if k not in ("child_stdout", "child_stderr")}, indent=2))
    if not res["ok"] and res.get("child_stderr"):
        print(res["child_stderr"][-1000:], file=sys.stderr)
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
