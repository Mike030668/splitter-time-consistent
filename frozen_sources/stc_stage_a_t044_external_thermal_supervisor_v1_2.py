#!/usr/bin/env python3
"""
STC Track A T044 External PG / Thermal / VRAM Supervisor v1.

Enforces EXISTING_SERVER_ZONE_POLICY_V1, SERVER_GPU_THERMAL_PROFILE_V1, and
SHARED_SERVER_GPU_MLOPS_V1 around GPU child processes on the target server GPU 1
(Tesla V100S-PCIE-32GB) without touching immutable T032/T033/T038-T043 code.

Zero top-level torch / numpy / clearml imports.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_unified_trainer_core_v2_2 as core  # noqa: E402


SUPERVISOR_SCHEMA = "stage-a-t044-external-thermal-supervisor-v1_2"
THERMAL_PROFILE_ID = "SERVER_GPU_THERMAL_PROFILE_V1"
MLOPS_PROFILE_ID = "SHARED_SERVER_GPU_MLOPS_V1"

EXPECTED_GPU_INDEX = 1
EXPECTED_GPU_UUID = core.EXPECTED_GPU_UUID
EXPECTED_GPU_NAME_SUBSTR = "Tesla V100S"

LAUNCH_TEMP_LT_C = 80.0
WARN_TEMP_GE_C = 82.0
ABORT_TEMP_GE_C = 83.0
HBM_ABORT_TEMP_GE_C = 85.0
MIN_FREE_VRAM_MIB = 4096.0
TASK_VRAM_CEILING_MIB = 1536.0
OWNER_HEADROOM_MIB = 2560.0

PHASE2_WALL_TIMEOUT_SEC = 14400.0
PHASE0_WALL_TIMEOUT_SEC = 600.0
POLL_INTERVAL_SEC = 0.8
MAX_OBSERVATION_GAP_SEC = 3.0
COOLDOWN_POLL_SEC = 2.0
COOLDOWN_WAIT_SEC = 0.0

_SYNTHETIC_TEST_TOKEN = object()


class T044SupervisorError(RuntimeError):
    """Fail-closed supervisor error."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_supervisor_policy(
    *,
    gpu_index: int = EXPECTED_GPU_INDEX,
    expected_gpu_uuid: str = EXPECTED_GPU_UUID,
    launch_temp_lt_c: float = LAUNCH_TEMP_LT_C,
    warn_temp_ge_c: float = WARN_TEMP_GE_C,
    abort_temp_ge_c: float = ABORT_TEMP_GE_C,
    hbm_abort_temp_ge_c: float = HBM_ABORT_TEMP_GE_C,
    min_free_vram_mib: float = MIN_FREE_VRAM_MIB,
    task_vram_ceiling_mib: float = TASK_VRAM_CEILING_MIB,
    owner_headroom_mib: float = OWNER_HEADROOM_MIB,
    wall_timeout_sec: float = PHASE2_WALL_TIMEOUT_SEC,
    poll_interval_sec: float = POLL_INTERVAL_SEC,
    max_observation_gap_sec: float = MAX_OBSERVATION_GAP_SEC,
    cooldown_wait_sec: float = COOLDOWN_WAIT_SEC,
    cooldown_poll_sec: float = COOLDOWN_POLL_SEC,
) -> dict[str, Any]:
    if not (0.0 < float(poll_interval_sec) <= float(max_observation_gap_sec)):
        raise T044SupervisorError("INVALID_POLL_OR_GAP_WINDOW")
    if not (float(launch_temp_lt_c) <= float(warn_temp_ge_c) < float(abort_temp_ge_c)):
        raise T044SupervisorError("INVALID_THERMAL_LADDER")
    if float(min_free_vram_mib) < float(task_vram_ceiling_mib) + float(owner_headroom_mib):
        raise T044SupervisorError("VRAM_BUDGET_INSUFFICIENT_FOR_CEILING_PLUS_HEADROOM")
    return {
        "schema": SUPERVISOR_SCHEMA,
        "thermal_profile_id": THERMAL_PROFILE_ID,
        "mlops_profile_id": MLOPS_PROFILE_ID,
        "gpu_index": int(gpu_index),
        "expected_gpu_uuid": core.normalize_gpu_uuid(expected_gpu_uuid),
        "expected_gpu_name_substr": EXPECTED_GPU_NAME_SUBSTR,
        "launch_temp_lt_c": float(launch_temp_lt_c),
        "warn_temp_ge_c": float(warn_temp_ge_c),
        "abort_temp_ge_c": float(abort_temp_ge_c),
        "hbm_abort_temp_ge_c": float(hbm_abort_temp_ge_c),
        "min_free_vram_mib": float(min_free_vram_mib),
        "task_vram_ceiling_mib": float(task_vram_ceiling_mib),
        "owner_headroom_mib": float(owner_headroom_mib),
        "wall_timeout_sec": float(wall_timeout_sec),
        "poll_interval_sec": float(poll_interval_sec),
        "max_observation_gap_sec": float(max_observation_gap_sec),
        "cooldown_wait_sec": float(cooldown_wait_sec),
        "cooldown_poll_sec": float(cooldown_poll_sec),
    }


def _parse_optional_float(token: str) -> float | None:
    s = str(token).strip()
    if not s or s.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]", "NOT SUPPORTED", "UNKNOWN"}:
        return None
    val = float(s)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite nvidia-smi numeric field: {s!r}")
    return val


def _parse_required_float(token: str, field_name: str) -> float:
    val = _parse_optional_float(token)
    if val is None:
        raise T044SupervisorError(f"MISSING_NVIDIA_SMI_FIELD:{field_name}")
    return float(val)


def parse_nvidia_smi_csv_line(line: str) -> dict[str, Any]:
    parts = [p.strip() for p in str(line).strip().split(",")]
    if len(parts) == 10:
        idx_s, name_s, uuid_s, t_gpu_s, t_mem_s, mem_used_s, mem_free_s, mem_tot_s, util_s, pwr_s = parts
    elif len(parts) == 9:
        idx_s, name_s, uuid_s, t_gpu_s, mem_used_s, mem_free_s, mem_tot_s, util_s, pwr_s = parts
        t_mem_s = "N/A"
    else:
        raise T044SupervisorError(f"UNEXPECTED_NVIDIA_SMI_COLUMNS:{len(parts)}")
    return {
        "ts_utc": utc_now_iso(),
        "monotonic_sec": float(time.monotonic()),
        "gpu_index": int(float(idx_s)),
        "gpu_name": str(name_s),
        "gpu_uuid": core.normalize_gpu_uuid(uuid_s),
        "temperature_gpu_c": _parse_required_float(t_gpu_s, "temperature.gpu"),
        "temperature_memory_c": _parse_optional_float(t_mem_s),
        "memory_used_mib": _parse_required_float(mem_used_s, "memory.used"),
        "memory_free_mib": _parse_required_float(mem_free_s, "memory.free"),
        "memory_total_mib": _parse_required_float(mem_tot_s, "memory.total"),
        "utilization_gpu_pct": _parse_optional_float(util_s),
        "power_draw_w": _parse_optional_float(pwr_s),
    }


def query_nvidia_smi_snapshot(
    *,
    gpu_index: int = EXPECTED_GPU_INDEX,
    nvidia_smi_probe: Callable[[int, str], dict[str, Any]] | None = None,
    probe_token: Any = None,
    phase: str = "runtime",
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    if nvidia_smi_probe is not None:
        if probe_token is not _SYNTHETIC_TEST_TOKEN:
            raise T044SupervisorError("SYNTHETIC_PROBE_TOKEN_REQUIRED")
        raw = dict(nvidia_smi_probe(int(gpu_index), str(phase)))
        if "gpu_uuid" in raw:
            raw["gpu_uuid"] = core.normalize_gpu_uuid(str(raw["gpu_uuid"]))
        raw.setdefault("ts_utc", utc_now_iso())
        raw.setdefault("monotonic_sec", float(time.monotonic()))
        return raw

    queries = [
        "index,name,uuid,temperature.gpu,temperature.memory,memory.used,memory.free,memory.total,utilization.gpu,power.draw",
        "index,name,uuid,temperature.gpu,memory.used,memory.free,memory.total,utilization.gpu,power.draw",
    ]
    last_err = ""
    for fields in queries:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(int(gpu_index)),
                f"--query-gpu={fields}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=float(timeout_sec),
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
            if len(lines) != 1:
                raise T044SupervisorError(f"UNEXPECTED_NVIDIA_SMI_ROW_COUNT:{len(lines)}")
            return parse_nvidia_smi_csv_line(lines[0])
        last_err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
    raise T044SupervisorError(f"NVIDIA_SMI_QUERY_FAILED:{core.sanitize_host_text_or_obj(last_err)}")


def evaluate_launch_gate(snap: dict[str, Any], policy: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if int(snap.get("gpu_index", -1)) != int(policy["gpu_index"]):
        reasons.append(f"GPU_INDEX_MISMATCH:{snap.get('gpu_index')}!={policy['gpu_index']}")
    snap_uuid = core.normalize_gpu_uuid(str(snap.get("gpu_uuid", "")))
    if snap_uuid != policy["expected_gpu_uuid"]:
        reasons.append(f"GPU_UUID_MISMATCH:{snap_uuid}!={policy['expected_gpu_uuid']}")
    name_sub = str(policy.get("expected_gpu_name_substr", "")).strip()
    if name_sub and name_sub not in str(snap.get("gpu_name", "")):
        reasons.append(f"GPU_NAME_MISMATCH:{snap.get('gpu_name')}")
    t_gpu = float(snap["temperature_gpu_c"])
    if not (t_gpu < float(policy["launch_temp_lt_c"])):
        reasons.append(f"LAUNCH_TEMP_TOO_HIGH:{t_gpu:.2f}>={policy['launch_temp_lt_c']:.2f}")
    t_mem = snap.get("temperature_memory_c")
    if t_mem is not None and float(t_mem) >= float(policy["hbm_abort_temp_ge_c"]):
        reasons.append(f"LAUNCH_HBM_TEMP_TOO_HIGH:{float(t_mem):.2f}>={policy['hbm_abort_temp_ge_c']:.2f}")
    free_mib = float(snap["memory_free_mib"])
    if free_mib < float(policy["min_free_vram_mib"]):
        reasons.append(f"LAUNCH_FREE_VRAM_LOW:{free_mib:.1f}<{policy['min_free_vram_mib']:.1f}")
    return (len(reasons) == 0), reasons


def wait_for_launch_gate(
    policy: dict[str, Any],
    *,
    nvidia_smi_probe: Callable[[int, str], dict[str, Any]] | None = None,
    probe_token: Any = None,
) -> dict[str, Any]:
    cooldown_wait = float(policy.get("cooldown_wait_sec", 0.0))
    poll_sec = float(policy.get("cooldown_poll_sec", 2.0))
    deadline = time.monotonic() + max(0.0, cooldown_wait)
    attempts = 0
    while True:
        attempts += 1
        snap = query_nvidia_smi_snapshot(
            gpu_index=int(policy["gpu_index"]),
            nvidia_smi_probe=nvidia_smi_probe,
            probe_token=probe_token,
            phase="launch_gate",
        )
        ok, reasons = evaluate_launch_gate(snap, policy)
        if ok:
            return {
                "gate_ok": True,
                "attempts": attempts,
                "launch_snapshot": snap,
                "reasons": [],
            }
        # Identity/VRAM/hardware mismatch is never retried as thermal cooldown
        if any(
            r.startswith(("GPU_INDEX_MISMATCH", "GPU_UUID_MISMATCH", "GPU_NAME_MISMATCH"))
            for r in reasons
        ):
            raise T044SupervisorError(";".join(reasons))
        if time.monotonic() >= deadline:
            raise T044SupervisorError(f"LAUNCH_GATE_FAILED:{';'.join(reasons)}")
        time.sleep(min(poll_sec, max(0.05, deadline - time.monotonic())))


def terminate_process_group(
    proc: subprocess.Popen[Any],
    *,
    sigterm_wait_sec: float = 5.0,
    sigkill_wait_sec: float = 3.0,
) -> str:
    """Terminate an entire child session/process group cleanly."""
    if proc.poll() is not None:
        return "ALREADY_EXITED"
    pgid = proc.pid
    signal_sent = "SIGTERM"
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return "ALREADY_EXITED"
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return "ALREADY_EXITED"

    deadline = time.monotonic() + float(sigterm_wait_sec)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return "SIGTERM"
        time.sleep(0.05)

    try:
        os.killpg(pgid, signal.SIGKILL)
        signal_sent = "SIGKILL"
    except ProcessLookupError:
        return "SIGTERM"
    try:
        proc.wait(timeout=float(sigkill_wait_sec))
    except subprocess.TimeoutExpired:
        pass
    return signal_sent


def _safe_close_proc_handles(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(proc, stream_name, None)
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def run_supervised_process(
    cmd: list[str],
    *,
    policy: dict[str, Any],
    work_dir: Path,
    receipt_json_path: Path,
    telemetry_jsonl_path: Path | None = None,
    heartbeat_json_path: Path | None = None,
    child_log_path: Path | None = None,
    extra_env: dict[str, str] | None = None,
    ledger_path: Path | None = None,
    nonce: str | None = None,
    manifest_sha256: str | None = None,
    ledger_stage: str = "phase2_t044",
    attempt_index: int = 1,
    resume_policy: str = "FRESH_ONLY",
    nvidia_smi_probe: Callable[[int, str], dict[str, Any]] | None = None,
    probe_token: Any = None,
) -> dict[str, Any]:
    if not cmd:
        raise T044SupervisorError("EMPTY_COMMAND")
    gate_res = wait_for_launch_gate(
        policy,
        nvidia_smi_probe=nvidia_smi_probe,
        probe_token=probe_token,
    )
    launch_snap = gate_res["launch_snapshot"]

    ledger: core.OneShotNonceLedger | None = None
    ledger_reserved = False
    if ledger_path is not None:
        if not nonce or not manifest_sha256:
            raise T044SupervisorError("LEDGER_BINDING_REQUIRES_NONCE_AND_MANIFEST_SHA256")
        ledger = core.OneShotNonceLedger(ledger_path, stage=str(ledger_stage))
        ledger.reserve(
            str(nonce),
            manifest_sha256=str(manifest_sha256),
            attempt_index=int(attempt_index),
            resume_policy=str(resume_policy),
        )
        ledger_reserved = True

    receipt_json_path = Path(receipt_json_path)
    receipt_json_path.parent.mkdir(parents=True, exist_ok=True)
    if telemetry_jsonl_path is not None:
        telemetry_jsonl_path = Path(telemetry_jsonl_path)
        telemetry_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    if heartbeat_json_path is not None:
        heartbeat_json_path = Path(heartbeat_json_path)
        heartbeat_json_path.parent.mkdir(parents=True, exist_ok=True)
    if child_log_path is None:
        child_log_path = receipt_json_path.with_suffix(".child.log")
    child_log_path = Path(child_log_path)
    child_log_path.parent.mkdir(parents=True, exist_ok=True)

    child_env = dict(os.environ)
    child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    child_env["CUDA_VISIBLE_DEVICES"] = str(int(policy["gpu_index"]))
    child_env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        child_env.update({str(k): str(v) for k, v in extra_env.items()})

    t0 = time.monotonic()
    last_good_obs_mono = t0
    samples = 0
    warn_events: list[dict[str, Any]] = []
    peak_gpu_temp_c = float(launch_snap["temperature_gpu_c"])
    launch_hbm = launch_snap.get("temperature_memory_c")
    peak_hbm_temp_c: float | None = float(launch_hbm) if launch_hbm is not None else None
    min_free_vram_mib = float(launch_snap["memory_free_mib"])
    peak_used_vram_mib = float(launch_snap["memory_used_mib"])
    max_observed_gap_sec = 0.0

    abort_reason: str | None = None
    kill_signal: str | None = None
    child_rc: int | None = None
    proc: subprocess.Popen[Any] | None = None

    def _record_sample(snap: dict[str, Any], event_type: str = "sample") -> None:
        nonlocal peak_gpu_temp_c, peak_hbm_temp_c, min_free_vram_mib, peak_used_vram_mib, samples
        samples += 1
        t_gpu = float(snap["temperature_gpu_c"])
        peak_gpu_temp_c = max(peak_gpu_temp_c, t_gpu)
        t_mem = snap.get("temperature_memory_c")
        if t_mem is not None:
            t_mem_f = float(t_mem)
            peak_hbm_temp_c = t_mem_f if peak_hbm_temp_c is None else max(peak_hbm_temp_c, t_mem_f)
        free_mib = float(snap["memory_free_mib"])
        used_mib = float(snap["memory_used_mib"])
        min_free_vram_mib = min(min_free_vram_mib, free_mib)
        peak_used_vram_mib = max(peak_used_vram_mib, used_mib)
        if telemetry_jsonl_path is not None:
            core.append_jsonl_durable(
                telemetry_jsonl_path,
                {
                    "schema": SUPERVISOR_SCHEMA,
                    "event": event_type,
                    "elapsed_sec": round(float(time.monotonic() - t0), 4),
                    "snapshot": snap,
                },
            )

    _record_sample(launch_snap, event_type="launch_gate")

    try:
        with open(child_log_path, "wb") as log_fh:
            proc = subprocess.Popen(
                cmd,
                cwd=str(work_dir),
                env=child_env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            while True:
                rc = proc.poll()
                now = time.monotonic()
                elapsed = now - t0
                if rc is not None:
                    child_rc = int(rc)
                    break

                if elapsed > float(policy["wall_timeout_sec"]):
                    abort_reason = f"WALL_TIMEOUT_ABORT:{elapsed:.2f}>{policy['wall_timeout_sec']:.2f}"
                    kill_signal = terminate_process_group(proc)
                    child_rc = proc.poll()
                    break

                try:
                    snap = query_nvidia_smi_snapshot(
                        gpu_index=int(policy["gpu_index"]),
                        nvidia_smi_probe=nvidia_smi_probe,
                        probe_token=probe_token,
                        phase="runtime",
                    )
                    gap = max(0.0, time.monotonic() - last_good_obs_mono)
                    max_observed_gap_sec = max(max_observed_gap_sec, gap)
                    last_good_obs_mono = time.monotonic()
                    if core.normalize_gpu_uuid(str(snap.get("gpu_uuid", ""))) != policy["expected_gpu_uuid"]:
                        abort_reason = f"GPU_UUID_DRIFT_ABORT:{snap.get('gpu_uuid')}"
                        kill_signal = terminate_process_group(proc)
                        child_rc = proc.poll()
                        break

                    _record_sample(snap, event_type="runtime")
                    t_gpu = float(snap["temperature_gpu_c"])
                    t_mem = snap.get("temperature_memory_c")
                    free_mib = float(snap["memory_free_mib"])

                    if t_gpu >= float(policy["abort_temp_ge_c"]):
                        abort_reason = f"GPU_THERMAL_ABORT:{t_gpu:.2f}>={policy['abort_temp_ge_c']:.2f}"
                        kill_signal = terminate_process_group(proc)
                        child_rc = proc.poll()
                        break
                    if t_mem is not None and float(t_mem) >= float(policy["hbm_abort_temp_ge_c"]):
                        abort_reason = f"HBM_THERMAL_ABORT:{float(t_mem):.2f}>={policy['hbm_abort_temp_ge_c']:.2f}"
                        kill_signal = terminate_process_group(proc)
                        child_rc = proc.poll()
                        break
                    if free_mib < float(policy["owner_headroom_mib"]):
                        abort_reason = f"VRAM_HEADROOM_ABORT:{free_mib:.1f}<{policy['owner_headroom_mib']:.1f}"
                        kill_signal = terminate_process_group(proc)
                        child_rc = proc.poll()
                        break
                    if t_gpu >= float(policy["warn_temp_ge_c"]):
                        warn_events.append(
                            {
                                "ts_utc": snap["ts_utc"],
                                "elapsed_sec": round(elapsed, 3),
                                "temperature_gpu_c": t_gpu,
                            }
                        )
                    if heartbeat_json_path is not None:
                        core.atomic_write_json(
                            heartbeat_json_path,
                            core.sanitize_host_text_or_obj(
                                {
                                    "schema": SUPERVISOR_SCHEMA,
                                    "ts_utc": utc_now_iso(),
                                    "elapsed_sec": round(elapsed, 3),
                                    "samples": samples,
                                    "latest_gpu_temp_c": t_gpu,
                                    "peak_gpu_temp_c": peak_gpu_temp_c,
                                    "min_free_vram_mib": min_free_vram_mib,
                                    "warn_count": len(warn_events),
                                }
                            ),
                        )
                except Exception as exc:
                    gap = time.monotonic() - last_good_obs_mono
                    max_observed_gap_sec = max(max_observed_gap_sec, gap)
                    if gap > float(policy["max_observation_gap_sec"]):
                        abort_reason = (
                            f"TELEMETRY_BLACKOUT_ABORT:{gap:.2f}>{policy['max_observation_gap_sec']:.2f}:"
                            f"{core.sanitize_host_text_or_obj(str(exc))}"
                        )
                        kill_signal = terminate_process_group(proc)
                        child_rc = proc.poll()
                        break

                time.sleep(float(policy["poll_interval_sec"]))

            if child_rc is None and proc is not None:
                child_rc = proc.wait(timeout=2.0)
    except BaseException as exc:
        if proc is not None and proc.poll() is None:
            kill_signal = terminate_process_group(proc)
        if abort_reason is None:
            abort_reason = f"SUPERVISOR_EXCEPTION:{type(exc).__name__}:{core.sanitize_host_text_or_obj(str(exc))}"
        raise
    finally:
        _safe_close_proc_handles(proc)
        if ledger_reserved and ledger is not None and nonce is not None:
            try:
                snap_ledger = ledger.snapshot()
                active_entry = snap_ledger.get("entries", {}).get(ledger._entry_key(str(nonce)), {})
                if active_entry.get("status") == "RESERVED":
                    if abort_reason is not None:
                        ledger.finalize(
                            str(nonce),
                            status="ABORTED",
                            reason=str(abort_reason),
                            counters={
                                "peak_gpu_temp_c": peak_gpu_temp_c,
                                "min_free_vram_mib": min_free_vram_mib,
                                "samples": samples,
                            },
                        )
                    elif child_rc == 0:
                        ledger.finalize(
                            str(nonce),
                            status="COMPLETED",
                            reason="SUPERVISOR_CHILD_EXIT_0",
                            counters={
                                "peak_gpu_temp_c": peak_gpu_temp_c,
                                "min_free_vram_mib": min_free_vram_mib,
                                "samples": samples,
                            },
                        )
                    else:
                        ledger.finalize(
                            str(nonce),
                            status="ABORTED",
                            reason=f"CHILD_NONZERO_EXIT:{child_rc}",
                            counters={
                                "peak_gpu_temp_c": peak_gpu_temp_c,
                                "min_free_vram_mib": min_free_vram_mib,
                                "samples": samples,
                            },
                        )
            except Exception:
                pass

    elapsed_total = round(float(time.monotonic() - t0), 4)
    if child_log_path.exists():
        log_tail = core.sanitize_host_text_or_obj(
            child_log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        )
    else:
        log_tail = ""

    status = "COMPLETED"
    if abort_reason is not None:
        status = "ABORTED"
    elif child_rc != 0:
        status = "FAILED"

    receipt = {
        "schema": SUPERVISOR_SCHEMA,
        "ts_utc": utc_now_iso(),
        "status": status,
        "child_returncode": child_rc,
        "abort_reason": abort_reason,
        "kill_signal": kill_signal,
        "elapsed_sec": elapsed_total,
        "policy": policy,
        "launch_gate": gate_res,
        "telemetry_summary": {
            "samples": samples,
            "peak_gpu_temp_c": peak_gpu_temp_c,
            "peak_hbm_temp_c": peak_hbm_temp_c,
            "min_free_vram_mib": min_free_vram_mib,
            "peak_used_vram_mib": peak_used_vram_mib,
            "max_observed_gap_sec": round(max_observed_gap_sec, 4),
            "warn_count": len(warn_events),
            "warn_events": warn_events[:20],
        },
        "ledger_bound": bool(ledger_reserved),
        "nonce": nonce,
        "manifest_sha256": manifest_sha256,
        "child_log_tail": log_tail,
    }
    sanitized_receipt = core.sanitize_host_text_or_obj(receipt)
    receipt_sha, _ = core.atomic_write_json(receipt_json_path, sanitized_receipt)
    sanitized_receipt["receipt_sha256"] = receipt_sha
    return sanitized_receipt


def _cmd_check_policy(args: argparse.Namespace) -> int:
    policy = build_supervisor_policy(
        gpu_index=args.gpu_index,
        wall_timeout_sec=args.wall_timeout_sec,
    )
    out: dict[str, Any] = {
        "schema": SUPERVISOR_SCHEMA,
        "command": "check-policy",
        "policy": policy,
        "torch_imported": "torch" in sys.modules,
        "clearml_imported": "clearml" in sys.modules,
    }
    if args.probe_gpu:
        snap = query_nvidia_smi_snapshot(gpu_index=int(policy["gpu_index"]), phase="check_policy")
        ok, reasons = evaluate_launch_gate(snap, policy)
        out["live_snapshot"] = snap
        out["launch_gate_ok"] = ok
        out["launch_gate_reasons"] = reasons
    print(json.dumps(core.sanitize_host_text_or_obj(out), indent=2, sort_keys=True))
    return 0


def _resolve_runner_script(runner_script: str | None) -> Path:
    if runner_script:
        return Path(runner_script).resolve()
    return (SCRIPT_DIR / "stc_stage_a_t044_full_trainer_runner_v2_2.py").resolve()


def _cmd_phase0_cuda_preflight(args: argparse.Namespace) -> int:
    runner_path = _resolve_runner_script(args.runner_script)
    if not runner_path.exists():
        raise T044SupervisorError(f"RUNNER_NOT_FOUND:{runner_path}")
    cfg_path = Path(args.config).resolve()
    raw_cfg = core.strict_json_loads(cfg_path.read_bytes())
    core.validate_t044_config(raw_cfg, script_dir=SCRIPT_DIR, verify_live_script_hashes=True)

    policy = build_supervisor_policy(
        gpu_index=args.gpu_index,
        wall_timeout_sec=float(args.wall_timeout_sec or PHASE0_WALL_TIMEOUT_SEC),
        cooldown_wait_sec=float(args.cooldown_wait_sec),
    )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    runner_out = out_dir / "t044_phase0_cuda_preflight_receipt.json"
    sup_out = out_dir / "t044_phase0_supervisor_receipt.json"
    telemetry_out = out_dir / "t044_phase0_telemetry.jsonl"
    heartbeat_out = out_dir / "t044_phase0_heartbeat.json"
    child_log = out_dir / "t044_phase0_child.log"

    cmd = [
        sys.executable,
        "-B",
        str(runner_path),
        "phase0-cuda-preflight",
        "--config",
        str(cfg_path),
        "--out-json",
        str(runner_out),
    ]
    if args.repo_src:
        cmd.extend(["--repo-src", str(Path(args.repo_src).resolve())])
    receipt = run_supervised_process(
        cmd,
        policy=policy,
        work_dir=SCRIPT_DIR,
        receipt_json_path=sup_out,
        telemetry_jsonl_path=telemetry_out,
        heartbeat_json_path=heartbeat_out,
        child_log_path=child_log,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["status"] == "COMPLETED" else 4


def _cmd_run_phase2(args: argparse.Namespace) -> int:
    if not args.execution_manifest:
        err = {
            "schema": SUPERVISOR_SCHEMA,
            "status": "BLOCKED",
            "reason_code": "PHASE2_RELEASE_MANIFEST_REQUIRED",
            "authorization_policy": core.AUTHORIZATION_POLICY,
        }
        print(json.dumps(err, indent=2, sort_keys=True), file=sys.stderr)
        return 3

    runner_path = _resolve_runner_script(args.runner_script)
    if not runner_path.exists():
        raise T044SupervisorError(f"RUNNER_NOT_FOUND:{runner_path}")

    allow_syn = bool(getattr(args, "allow_synthetic_dim", False))
    skip_live = bool(getattr(args, "skip_live_hash_check", False))
    cfg_path = Path(args.config).resolve()
    cfg_bytes = cfg_path.read_bytes()
    cfg_sha = core.sha256_bytes(cfg_bytes)
    raw_cfg = core.strict_json_loads(cfg_bytes)
    cfg = core.validate_t044_config(
        raw_cfg,
        allow_synthetic_dim=allow_syn,
        script_dir=SCRIPT_DIR,
        verify_live_script_hashes=not skip_live,
    )
    if cfg.execution_mode == "phase2_matched_continuation" and allow_syn:
        raise T044SupervisorError("ALLOW_SYNTHETIC_DIM_FORBIDDEN_FOR_PHASE2")

    manifest_path = Path(args.execution_manifest).resolve()
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = core.sha256_bytes(manifest_bytes)
    manifest_doc = core.strict_json_loads(manifest_bytes)
    core.verify_t044_execution_manifest(
        manifest_doc,
        cfg_raw=raw_cfg,
        config_sha256=cfg_sha,
        script_dir=SCRIPT_DIR,
    )

    out_root = Path(str(raw_cfg["output_root"]))
    sched_shas_for_resume = (
        raw_cfg["expected_phase2_schedule_sha256_by_seed"]
        if cfg.execution_mode == "phase2_matched_continuation"
        else {}
    )
    resume_state = core.load_and_verify_t044_resume_state(
        out_root,
        manifest_doc=manifest_doc,
        cfg=cfg,
        config_sha256=cfg_sha,
        schedule_shas_by_seed=sched_shas_for_resume,
    )

    policy = build_supervisor_policy(
        gpu_index=args.gpu_index,
        wall_timeout_sec=float(args.wall_timeout_sec or PHASE2_WALL_TIMEOUT_SEC),
        cooldown_wait_sec=float(args.cooldown_wait_sec),
    )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sup_out = out_dir / "t044_phase2_supervisor_receipt.json"
    telemetry_out = out_dir / "t044_phase2_telemetry.jsonl"
    heartbeat_out = out_dir / "t044_phase2_heartbeat.json"
    child_log = out_dir / "t044_phase2_child.log"

    ledger_path = Path(str(raw_cfg["nonce_ledger_path"]))
    ledger = core.OneShotNonceLedger(ledger_path, stage="phase2_t044")
    if str(manifest_doc.get("resume_policy")) == "RESUME_LAST_ONLY":
        p_nonce = str(manifest_doc.get("parent_nonce", ""))
        p_entry = ledger.snapshot().get("entries", {}).get(ledger._entry_key(p_nonce))
        if p_entry is None or p_entry.get("status") != "ABORTED":
            raise T044SupervisorError(
                f"RESUME_PARENT_NONCE_NOT_ABORTED:{p_nonce}:{None if p_entry is None else p_entry.get('status')}"
            )

    cmd = [
        sys.executable,
        "-B",
        str(runner_path),
        "run-phase2",
        "--config",
        str(cfg_path),
        "--execution-manifest",
        str(manifest_path),
    ]
    if getattr(args, "repo_src", None):
        cmd.extend(["--repo-src", str(Path(args.repo_src).resolve())])
    if getattr(args, "device", None):
        cmd.extend(["--device", str(args.device)])
    elif cfg.execution_mode == "phase2_matched_continuation":
        cmd.extend(["--device", f"cuda:{int(args.gpu_index)}"])
    if allow_syn:
        cmd.append("--allow-synthetic-dim")
    if skip_live:
        cmd.append("--skip-live-hash-check")

    fake_fn = None
    probe_tok = None
    if bool(getattr(args, "synthetic_gpu_probe_for_test", False)):
        if cfg.execution_mode != "synthetic_unit_test":
            raise T044SupervisorError("SYNTHETIC_GPU_PROBE_FORBIDDEN_IN_PHASE2")
        fake_fn = lambda _idx, _phase="runtime": {
            "gpu_index": int(args.gpu_index),
            "gpu_name": "Tesla V100S-PCIE-32GB",
            "gpu_uuid": policy["expected_gpu_uuid"],
            "temperature_gpu_c": 42.0,
            "temperature_memory_c": 44.0,
            "memory_free_mib": 24000.0,
            "memory_used_mib": 512.0,
            "memory_total_mib": 32768.0,
            "utilization_gpu_pct": 0.0,
        }
        probe_tok = _SYNTHETIC_TEST_TOKEN

    receipt = run_supervised_process(
        cmd,
        policy=policy,
        work_dir=SCRIPT_DIR,
        receipt_json_path=sup_out,
        telemetry_jsonl_path=telemetry_out,
        heartbeat_json_path=heartbeat_out,
        child_log_path=child_log,
        ledger_path=ledger_path,
        nonce=str(manifest_doc["nonce"]),
        manifest_sha256=manifest_sha,
        ledger_stage="phase2_t044",
        attempt_index=int(manifest_doc.get("attempt_index", 1)),
        resume_policy=str(manifest_doc.get("resume_policy", "FRESH_ONLY")),
        nvidia_smi_probe=fake_fn,
        probe_token=probe_tok,
    )
    receipt["resume_preflight"] = {
        "resume_policy": resume_state["resume_policy"],
        "attempt_index": resume_state["attempt_index"],
        "precompleted_arm_seeds": {k: sorted(v.keys()) for k, v in resume_state["precompleted_checkpoints"].items()},
        "resume_target_arm": resume_state["resume_target_arm"],
        "resume_target_seed": resume_state["resume_target_seed"],
        "prior_replay_updates_total": resume_state["prior_replay_updates_total"],
    }
    print(json.dumps(core.sanitize_host_text_or_obj(receipt), indent=2, sort_keys=True))
    return 0 if receipt["status"] == "COMPLETED" else 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="STC T044 External PG / Thermal / VRAM Supervisor v1")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check-policy")
    p_chk.add_argument("--gpu-index", type=int, default=EXPECTED_GPU_INDEX)
    p_chk.add_argument("--wall-timeout-sec", type=float, default=PHASE2_WALL_TIMEOUT_SEC)
    p_chk.add_argument("--probe-gpu", action="store_true")

    p_p0 = sub.add_parser("phase0-cuda-preflight")
    p_p0.add_argument("--config", required=True)
    p_p0.add_argument("--out-dir", required=True)
    p_p0.add_argument("--runner-script", default=None)
    p_p0.add_argument("--repo-src", default=None)
    p_p0.add_argument("--gpu-index", type=int, default=EXPECTED_GPU_INDEX)
    p_p0.add_argument("--wall-timeout-sec", type=float, default=PHASE0_WALL_TIMEOUT_SEC)
    p_p0.add_argument("--cooldown-wait-sec", type=float, default=COOLDOWN_WAIT_SEC)

    p_p2 = sub.add_parser("run-phase2")
    p_p2.add_argument("--config", required=True)
    p_p2.add_argument("--execution-manifest", default=None)
    p_p2.add_argument("--out-dir", required=True)
    p_p2.add_argument("--runner-script", default=None)
    p_p2.add_argument("--repo-src", default=None)
    p_p2.add_argument("--device", default=None)
    p_p2.add_argument("--allow-synthetic-dim", action="store_true")
    p_p2.add_argument("--skip-live-hash-check", action="store_true")
    p_p2.add_argument("--synthetic-gpu-probe-for-test", action="store_true")
    p_p2.add_argument("--gpu-index", type=int, default=EXPECTED_GPU_INDEX)
    p_p2.add_argument("--wall-timeout-sec", type=float, default=PHASE2_WALL_TIMEOUT_SEC)
    p_p2.add_argument("--cooldown-wait-sec", type=float, default=COOLDOWN_WAIT_SEC)

    args = parser.parse_args(argv)
    if args.command == "check-policy":
        return _cmd_check_policy(args)
    if args.command == "phase0-cuda-preflight":
        return _cmd_phase0_cuda_preflight(args)
    if args.command == "run-phase2":
        return _cmd_run_phase2(args)
    raise T044SupervisorError(f"UNKNOWN_COMMAND:{args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
