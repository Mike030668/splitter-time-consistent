#!/usr/bin/env python3
"""STC-T057-SAD External Thermal, VRAM, Storage, and Launch Supervisor (Local RTX 5080 ONLY).

Pure-stdlib (`python3 -S` safe). Wraps live RTX 5080 training invocations in a dedicated
process group, enforcing:
- Target GPU identity (`target_hardware_profile == 'local_rtx5080_laptop'`, expected UUID, 'RTX 5080')
- Launch gate (`temp <= 75C`, `mem_temp < 84C`, `free_vram >= 4096 MiB`, `headroom >= 2560 MiB`)
- Active thermal hysteresis (`SIGSTOP` at `>= 78C`, `SIGCONT` at `<= 66C`) logged via `t044.append_jsonl_durable`
- Fail-closed aborts (`temp >= 82C`, `mem_temp >= 84C`, `free_vram/headroom < 2560 MiB`,
  `task_vram > 1536 MiB`, `observation_gap > 3.0s`, `wall > 7200s`, recursive `out_dir > 512 MiB`)
- Flock-protected `T057GlobalLaunchLedger` (`<= 2` attempts) + `T057CumulativeUpdateLedger` (`<= 10,752`)
- Fail-closed `finalize_t057_nonce_ledger_if_reserved(..., status="ABORTED")` on any abort/crash.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_external_thermal_supervisor_v1_2 as t044_sup  # noqa: E402
import stc_stage_a_t044_unified_trainer_core_v2_2 as t044  # noqa: E402
import stc_stage_a_t057_sad_core_v1 as t057  # noqa: E402

T057_SUPERVISOR_SCHEMA = "stage-a-t057-sad-external-supervisor-v1"
T057_LAUNCH_LEDGER_SCHEMA = "stage-a-t057-sad-global-launch-ledger-v1"


class T057SupervisorError(RuntimeError):
    """Raised when local RTX 5080 preflight, custody, storage, or thermal bounds fail."""


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def compute_dir_bytes_recursive(root: Path) -> int:
    """Measure recursive byte total across all files under `root` (fail-safe on transient unlink)."""
    p_root = Path(root)
    if not p_root.exists():
        return 0
    total = 0
    for item in p_root.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += int(item.stat().st_size)
        except FileNotFoundError:
            continue
    return total


def build_t057_supervisor_policy(
    cfg: t057.T057SADConfig,
    *,
    gpu_index: int = 0,
    cooldown_stop_c: float = 78.0,
    cooldown_resume_c: float = 66.0,
    poll_interval_sec: float | None = None,
    cooldown_wait_sec: float = 120.0,
    cooldown_poll_sec: float = 2.0,
) -> dict[str, Any]:
    """Construct strict local RTX 5080 supervisor policy from validated T057SADConfig."""
    if cfg.target_hardware_profile != t057.LOCAL_RTX5080_PROFILE_NAME:
        raise T057SupervisorError(f"Unsupported hardware profile: {cfg.target_hardware_profile!r}")
    hw = cfg.hardware_and_thermal_profile
    base_poll = float(poll_interval_sec if poll_interval_sec is not None else hw["thermal_poll_interval_sec"])
    max_gap = float(hw["max_observation_gap_sec"])
    if not (0.0 < base_poll <= max_gap):
        raise T057SupervisorError(f"Invalid poll/gap window: poll={base_poll}, max_gap={max_gap}")

    start_max = float(hw["gpu_temp_start_max_c"])
    warn_c = float(hw["gpu_temp_warning_c"])
    abort_c = float(hw["gpu_temp_watchdog_max_c"])
    policy_abort_c = float(hw["gpu_temp_policy_abort_c"])
    mem_abort_c = float(hw["gpu_mem_temp_watchdog_max_c"])

    if not (float(cooldown_resume_c) < float(cooldown_stop_c) < abort_c <= policy_abort_c):
        raise T057SupervisorError("Invalid thermal cooldown/abort hysteresis ordering")

    return {
        "schema": T057_SUPERVISOR_SCHEMA,
        "target_hardware_profile": cfg.target_hardware_profile,
        "gpu_index": int(gpu_index),
        "expected_gpu_uuid": t044.normalize_gpu_uuid(cfg.expected_gpu_uuid),
        "expected_gpu_name_substr": cfg.expected_gpu_name_substr,
        "launch_temp_max_c": start_max,
        "cooldown_stop_c": float(cooldown_stop_c),
        "cooldown_resume_c": float(cooldown_resume_c),
        "warn_temp_ge_c": warn_c,
        "abort_temp_ge_c": abort_c,
        "policy_abort_temp_ge_c": policy_abort_c,
        "hbm_abort_temp_ge_c": mem_abort_c,
        "min_free_vram_mib": float(hw["min_free_vram_mib"]),
        "shared_gpu_vram_headroom_mib": float(hw["shared_gpu_vram_headroom_mib"]),
        "task_vram_ceiling_mib": float(hw["task_peak_vram_budget_mib"]),
        "storage_budget_mib": float(hw["checkpoint_storage_budget_mib"]),
        "wall_timeout_sec": float(hw["wall_timeout_sec"]),
        "poll_interval_sec": base_poll,
        "max_observation_gap_sec": max_gap,
        "cooldown_wait_sec": float(cooldown_wait_sec),
        "cooldown_poll_sec": float(cooldown_poll_sec),
        "max_attempts": int(hw["max_attempts"]),
        "max_updates_total": int(cfg.max_updates_total),
    }


def evaluate_t057_launch_gate(snap: Mapping[str, Any], policy: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Verify exact local RTX 5080 identity, thermal <= 75C, and VRAM >= 4096 MiB before launch."""
    reasons: list[str] = []
    if int(snap.get("gpu_index", -1)) != int(policy["gpu_index"]):
        reasons.append(f"GPU_INDEX_MISMATCH:{snap.get('gpu_index')}!={policy['gpu_index']}")
    snap_uuid = t044.normalize_gpu_uuid(str(snap.get("gpu_uuid", "")))
    if snap_uuid != str(policy["expected_gpu_uuid"]):
        reasons.append(f"GPU_UUID_MISMATCH:{snap_uuid}!={policy['expected_gpu_uuid']}")
    name_sub = str(policy["expected_gpu_name_substr"]).strip()
    if name_sub and name_sub not in str(snap.get("gpu_name", "")):
        reasons.append(f"GPU_NAME_MISMATCH:{snap.get('gpu_name')!r}")
    t_gpu = float(snap["temperature_gpu_c"])
    if t_gpu > float(policy["launch_temp_max_c"]):
        reasons.append(f"LAUNCH_TEMP_TOO_HIGH:{t_gpu:.2f}>{policy['launch_temp_max_c']:.2f}")
    t_mem = snap.get("temperature_memory_c")
    if t_mem is not None and float(t_mem) >= float(policy["hbm_abort_temp_ge_c"]):
        reasons.append(f"LAUNCH_MEM_TEMP_TOO_HIGH:{float(t_mem):.2f}>={policy['hbm_abort_temp_ge_c']:.2f}")
    free_mib = float(snap["memory_free_mib"])
    if free_mib < float(policy["min_free_vram_mib"]):
        reasons.append(f"LAUNCH_FREE_VRAM_LOW:{free_mib:.1f}<{policy['min_free_vram_mib']:.1f}")
    if free_mib < float(policy["shared_gpu_vram_headroom_mib"]):
        reasons.append(f"LAUNCH_HEADROOM_LOW:{free_mib:.1f}<{policy['shared_gpu_vram_headroom_mib']:.1f}")
    return (len(reasons) == 0), reasons


def _collect_descendant_pids(root_pid: int) -> set[int]:
    """Collect root_pid plus any Linux /proc descendants safely."""
    pids = {int(root_pid)}
    try:
        children_map: dict[int, list[int]] = {}
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            stat_path = entry / "stat"
            try:
                txt = stat_path.read_text(encoding="utf-8", errors="ignore")
                rparen = txt.rfind(")")
                if rparen < 0:
                    continue
                after = txt[rparen + 2 :].split()
                ppid = int(after[1])
                pid = int(entry.name)
                children_map.setdefault(ppid, []).append(pid)
            except Exception:
                continue
        queue = [int(root_pid)]
        while queue:
            cur = queue.pop()
            for child in children_map.get(cur, ()):
                if child not in pids:
                    pids.add(child)
                    queue.append(child)
    except Exception:
        pass
    return pids


def _query_task_vram_mib(
    snap: Mapping[str, Any],
    *,
    root_pid: int | None,
    gpu_index: int,
    baseline_used_mib: float,
) -> float:
    """Resolve task GPU VRAM consumption (synthetic probe override, nvidia-smi PID query, or safe fallback)."""
    if "task_used_vram_mib" in snap and snap["task_used_vram_mib"] is not None:
        return float(snap["task_used_vram_mib"])
    if root_pid is not None:
        try:
            pids = _collect_descendant_pids(int(root_pid))
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    str(int(gpu_index)),
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0:
                total = 0.0
                for line in proc.stdout.strip().splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
                        total += float(parts[1])
                return total
        except Exception:
            pass
    return max(0.0, float(snap.get("memory_used_mib", 0.0)) - float(baseline_used_mib))


class T057GlobalLaunchLedger:
    """Flock-protected global launch attempt ledger enforcing max_attempts <= 2."""

    def __init__(self, ledger_path: Path, *, max_attempts: int = 2) -> None:
        self.path = Path(ledger_path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.max_attempts = int(max_attempts)

    def _with_lock(self, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                if self.path.is_file():
                    doc = t044.strict_json_loads(self.path.read_bytes())
                else:
                    doc = {
                        "schema": T057_LAUNCH_LEDGER_SCHEMA,
                        "max_attempts": self.max_attempts,
                        "launch_count": 0,
                        "launches": [],
                    }
                if int(doc.get("max_attempts", -1)) != self.max_attempts:
                    raise T057SupervisorError("GLOBAL_LAUNCH_LEDGER_MAX_ATTEMPTS_MISMATCH")
                updated = fn(doc)
                t044.atomic_write_json(self.path, updated)
                return updated
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def reserve_launch(self, *, attempt_index: int, nonce_sha256: str) -> dict[str, Any]:
        def _op(doc: dict[str, Any]) -> dict[str, Any]:
            cur = int(doc.get("launch_count", 0))
            if cur >= self.max_attempts:
                raise T057SupervisorError(f"GLOBAL_MAX_ATTEMPTS_EXCEEDED:{cur}>={self.max_attempts}")
            nxt = cur + 1
            doc["launch_count"] = nxt
            doc.setdefault("launches", []).append(
                {
                    "launch_seq": nxt,
                    "attempt_index": int(attempt_index),
                    "nonce_sha256": str(nonce_sha256),
                    "status": "RUNNING",
                    "reserved_at_utc": _utc_now_iso(),
                }
            )
            return doc

        return self._with_lock(_op)

    def finalize_launch(self, *, launch_seq: int, status: str, reason: str) -> dict[str, Any]:
        def _op(doc: dict[str, Any]) -> dict[str, Any]:
            for item in doc.get("launches", []):
                if int(item.get("launch_seq", -1)) == int(launch_seq):
                    item["status"] = str(status)
                    item["reason"] = str(reason)
                    item["finished_at_utc"] = _utc_now_iso()
            return doc

        return self._with_lock(_op)


def run_preflight(
    cfg: t057.T057SADConfig,
    *,
    out_dir: Path,
    launch_ledger_path: Path | None = None,
    cum_ledger_path: Path | None = None,
    gpu_index: int = 0,
    nvidia_smi_probe: Callable[[int, str], dict[str, Any]] | None = None,
    probe_token: Any = None,
) -> dict[str, Any]:
    """Read-only hardware, VRAM, storage, launch-cap, and update-cap preflight check."""
    policy = build_t057_supervisor_policy(cfg, gpu_index=gpu_index)
    snap = t044_sup.query_nvidia_smi_snapshot(
        gpu_index=int(policy["gpu_index"]),
        nvidia_smi_probe=nvidia_smi_probe,
        probe_token=probe_token,
        phase="preflight",
    )
    gate_ok, gate_reasons = evaluate_t057_launch_gate(snap, policy)

    out_bytes = compute_dir_bytes_recursive(out_dir)
    storage_limit_bytes = int(float(policy["storage_budget_mib"]) * 1024 * 1024)
    storage_ok = out_bytes <= storage_limit_bytes
    if not storage_ok:
        gate_reasons.append(f"OUT_DIR_STORAGE_EXCEEDED:{out_bytes}>{storage_limit_bytes}")

    l_count = 0
    if launch_ledger_path is not None and Path(launch_ledger_path).is_file():
        ldoc = t044.strict_json_loads(Path(launch_ledger_path).read_bytes())
        l_count = int(ldoc.get("launch_count", 0))
    launch_cap_ok = l_count < int(policy["max_attempts"])
    if not launch_cap_ok:
        gate_reasons.append(f"GLOBAL_MAX_ATTEMPTS_REACHED:{l_count}>={policy['max_attempts']}")

    u_reserved = 0
    if cum_ledger_path is not None:
        u_reserved = int(
            t057.T057CumulativeUpdateLedger(cum_ledger_path, max_updates_total=cfg.max_updates_total)
            .snapshot()
            .get("reserved_updates", 0)
        )
    update_cap_ok = u_reserved < int(policy["max_updates_total"])
    if not update_cap_ok:
        gate_reasons.append(f"CUMULATIVE_UPDATE_CAP_REACHED:{u_reserved}>={policy['max_updates_total']}")

    return {
        "schema": T057_SUPERVISOR_SCHEMA,
        "command": "preflight",
        "checked_at_utc": _utc_now_iso(),
        "ready": bool(gate_ok and storage_ok and launch_cap_ok and update_cap_ok),
        "reasons": gate_reasons,
        "gpu_snapshot": snap,
        "out_dir_bytes": int(out_bytes),
        "out_dir_limit_bytes": int(storage_limit_bytes),
        "launch_count": int(l_count),
        "max_attempts": int(policy["max_attempts"]),
        "cumulative_updates_reserved": int(u_reserved),
        "max_updates_total": int(policy["max_updates_total"]),
        "policy": policy,
    }


def _wait_for_launch_gate_t057(
    policy: Mapping[str, Any],
    *,
    nvidia_smi_probe: Callable[[int, str], dict[str, Any]] | None,
    probe_token: Any,
) -> dict[str, Any]:
    deadline = time.monotonic() + max(0.0, float(policy["cooldown_wait_sec"]))
    poll_sec = float(policy["cooldown_poll_sec"])
    attempts = 0
    while True:
        attempts += 1
        snap = t044_sup.query_nvidia_smi_snapshot(
            gpu_index=int(policy["gpu_index"]),
            nvidia_smi_probe=nvidia_smi_probe,
            probe_token=probe_token,
            phase="launch_gate",
        )
        ok, reasons = evaluate_t057_launch_gate(snap, policy)
        if ok:
            return {"gate_ok": True, "attempts": attempts, "launch_snapshot": snap}
        if any(r.startswith(("GPU_INDEX_MISMATCH", "GPU_UUID_MISMATCH", "GPU_NAME_MISMATCH")) for r in reasons):
            raise T057SupervisorError(";".join(reasons))
        if time.monotonic() >= deadline:
            raise T057SupervisorError(f"LAUNCH_GATE_FAILED:{';'.join(reasons)}")
        time.sleep(min(poll_sec, max(0.01, deadline - time.monotonic())))


def run_supervised_t057_child(
    cmd: Sequence[str],
    *,
    cfg: t057.T057SADConfig,
    out_dir: Path,
    receipt_json_path: Path,
    telemetry_jsonl_path: Path | None = None,
    child_log_path: Path | None = None,
    nonce: str | None = None,
    manifest_sha256: str | None = None,
    nonce_ledger_path: Path | None = None,
    cum_ledger_path: Path | None = None,
    launch_ledger_path: Path | None = None,
    attempt_index: int = 1,
    gpu_index: int = 0,
    policy_overrides: Mapping[str, Any] | None = None,
    extra_env: Mapping[str, str] | None = None,
    nvidia_smi_probe: Callable[[int, str], dict[str, Any]] | None = None,
    probe_token: Any = None,
    skip_cuda_env: bool = False,
) -> dict[str, Any]:
    """Launch & externally supervise a child process on local RTX 5080 with fail-closed abort & cleanup."""
    if not cmd:
        raise T057SupervisorError("EMPTY_COMMAND")

    policy = build_t057_supervisor_policy(cfg, gpu_index=gpu_index)
    if policy_overrides:
        policy = {**policy, **dict(policy_overrides)}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_json_path = Path(receipt_json_path)
    receipt_json_path.parent.mkdir(parents=True, exist_ok=True)
    telemetry_path = Path(telemetry_jsonl_path) if telemetry_jsonl_path else (out_dir / "t057_supervisor_telemetry.jsonl")
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(child_log_path) if child_log_path else (out_dir / f"t057_child_attempt_{int(attempt_index)}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    storage_limit_bytes = int(float(policy["storage_budget_mib"]) * 1024 * 1024)
    init_bytes = compute_dir_bytes_recursive(out_dir)
    if init_bytes > storage_limit_bytes:
        raise T057SupervisorError(f"PRELAUNCH_STORAGE_BUDGET_EXCEEDED:{init_bytes}>{storage_limit_bytes}")

    cum_path = Path(cum_ledger_path) if cum_ledger_path else (out_dir / "t057_sad_cumulative_update_ledger.json")
    cum_snap = t057.T057CumulativeUpdateLedger(cum_path, max_updates_total=int(policy["max_updates_total"])).snapshot()
    if int(cum_snap.get("reserved_updates", 0)) >= int(policy["max_updates_total"]):
        raise T057SupervisorError(
            f"PRELAUNCH_CUMULATIVE_UPDATE_CAP_EXHAUSTED:{cum_snap.get('reserved_updates')}>={policy['max_updates_total']}"
        )

    gate_res = _wait_for_launch_gate_t057(
        policy,
        nvidia_smi_probe=nvidia_smi_probe,
        probe_token=probe_token,
    )
    launch_snap = gate_res["launch_snapshot"]
    baseline_used_mib = float(launch_snap.get("memory_used_mib", 0.0))

    launch_ledger = T057GlobalLaunchLedger(
        Path(launch_ledger_path) if launch_ledger_path else (out_dir / "t057_sad_global_launch_ledger.json"),
        max_attempts=int(policy["max_attempts"]),
    )
    import hashlib

    nonce_sha = hashlib.sha256(str(nonce or f"attempt_{attempt_index}").encode("utf-8")).hexdigest()
    ldoc = launch_ledger.reserve_launch(attempt_index=int(attempt_index), nonce_sha256=nonce_sha)
    launch_seq = int(ldoc["launch_count"])

    child_env = dict(os.environ)
    if not skip_cuda_env:
        child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        child_env["CUDA_VISIBLE_DEVICES"] = str(int(policy["gpu_index"]))
    child_env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        child_env.update({str(k): str(v) for k, v in extra_env.items()})

    t0 = time.monotonic()
    last_good_mono = t0
    cooldown_active = False
    cooldown_events: list[dict[str, Any]] = []
    samples = 0
    peak_gpu_temp = float(launch_snap["temperature_gpu_c"])
    launch_mem = launch_snap.get("temperature_memory_c")
    peak_mem_temp: float | None = float(launch_mem) if launch_mem is not None else None
    min_free_vram = float(launch_snap["memory_free_mib"])
    peak_task_vram = 0.0
    peak_out_bytes = init_bytes
    max_obs_gap = 0.0
    abort_reason: str | None = None
    kill_signal: str | None = None
    child_rc: int | None = None
    proc: subprocess.Popen[Any] | None = None
    nonce_cleanup: dict[str, Any] | None = None

    try:
        with log_path.open("a", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                list(cmd),
                cwd=str(SCRIPT_DIR.parent.parent),
                env=child_env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        while True:
            child_rc = proc.poll()
            now_mono = time.monotonic()
            elapsed = now_mono - t0
            if elapsed > float(policy["wall_timeout_sec"]):
                abort_reason = f"WALL_TIMEOUT_EXCEEDED:{elapsed:.2f}s>{policy['wall_timeout_sec']:.2f}s"
                kill_signal = t044_sup.terminate_process_group(proc)
                child_rc = proc.poll()
                break

            cur_bytes = compute_dir_bytes_recursive(out_dir)
            peak_out_bytes = max(peak_out_bytes, cur_bytes)
            if cur_bytes > storage_limit_bytes:
                abort_reason = f"OUT_DIR_STORAGE_BUDGET_EXCEEDED:{cur_bytes}>{storage_limit_bytes}"
                kill_signal = t044_sup.terminate_process_group(proc)
                child_rc = proc.poll()
                break

            try:
                snap = t044_sup.query_nvidia_smi_snapshot(
                    gpu_index=int(policy["gpu_index"]),
                    nvidia_smi_probe=nvidia_smi_probe,
                    probe_token=probe_token,
                    phase="runtime",
                )
            except Exception as exc:
                obs_gap = time.monotonic() - last_good_mono
                max_obs_gap = max(max_obs_gap, obs_gap)
                if obs_gap > float(policy["max_observation_gap_sec"]):
                    abort_reason = f"THERMAL_TELEMETRY_BLIND_WINDOW:{obs_gap:.2f}s>{policy['max_observation_gap_sec']:.2f}s:{exc}"
                    kill_signal = t044_sup.terminate_process_group(proc)
                    child_rc = proc.poll()
                    break
                if child_rc is not None:
                    break
                time.sleep(min(float(policy["poll_interval_sec"]), 0.25))
                continue

            obs_mono = float(snap.get("monotonic_sec", now_mono))
            gap = max(0.0, obs_mono - last_good_mono)
            max_obs_gap = max(max_obs_gap, gap)
            if gap > float(policy["max_observation_gap_sec"]):
                abort_reason = f"OBSERVATION_GAP_EXCEEDED:{gap:.2f}s>{policy['max_observation_gap_sec']:.2f}s"
                kill_signal = t044_sup.terminate_process_group(proc)
                child_rc = proc.poll()
                break
            last_good_mono = obs_mono
            samples += 1

            snap_uuid = t044.normalize_gpu_uuid(str(snap.get("gpu_uuid", "")))
            if snap_uuid != str(policy["expected_gpu_uuid"]):
                abort_reason = f"RUNTIME_GPU_UUID_MISMATCH:{snap_uuid}"
                kill_signal = t044_sup.terminate_process_group(proc)
                child_rc = proc.poll()
                break

            t_gpu = float(snap["temperature_gpu_c"])
            t_mem = snap.get("temperature_memory_c")
            free_mib = float(snap["memory_free_mib"])
            task_vram_mib = _query_task_vram_mib(
                snap, root_pid=proc.pid, gpu_index=int(policy["gpu_index"]), baseline_used_mib=baseline_used_mib
            )

            peak_gpu_temp = max(peak_gpu_temp, t_gpu)
            if t_mem is not None:
                peak_mem_temp = float(t_mem) if peak_mem_temp is None else max(peak_mem_temp, float(t_mem))
            min_free_vram = min(min_free_vram, free_mib)
            peak_task_vram = max(peak_task_vram, task_vram_mib)

            tel_entry = {
                "ts_utc": _utc_now_iso(),
                "sample": samples,
                "t_gpu_c": t_gpu,
                "t_mem_c": t_mem,
                "free_mib": free_mib,
                "task_vram_mib": task_vram_mib,
                "out_dir_bytes": cur_bytes,
                "cooldown_active": cooldown_active,
            }
            t044.append_jsonl_durable(telemetry_path, tel_entry)

            # Hard abort checks (BEFORE cooldown resume!)
            if t_gpu >= float(policy["abort_temp_ge_c"]):
                abort_reason = f"THERMAL_ABORT_TEMP_GE_{policy['abort_temp_ge_c']:.1f}C:{t_gpu:.2f}"
                kill_signal = t044_sup.terminate_process_group(proc)
                child_rc = proc.poll()
                break
            if t_mem is not None and float(t_mem) >= float(policy["hbm_abort_temp_ge_c"]):
                abort_reason = f"MEM_TEMP_ABORT_GE_{policy['hbm_abort_temp_ge_c']:.1f}C:{float(t_mem):.2f}"
                kill_signal = t044_sup.terminate_process_group(proc)
                child_rc = proc.poll()
                break
            if free_mib < float(policy["shared_gpu_vram_headroom_mib"]):
                abort_reason = f"SHARED_VRAM_HEADROOM_BELOW_{policy['shared_gpu_vram_headroom_mib']:.0f}:{free_mib:.1f}"
                kill_signal = t044_sup.terminate_process_group(proc)
                child_rc = proc.poll()
                break
            if task_vram_mib > float(policy["task_vram_ceiling_mib"]):
                abort_reason = f"TASK_VRAM_CEILING_EXCEEDED:{task_vram_mib:.1f}>{policy['task_vram_ceiling_mib']:.1f}"
                kill_signal = t044_sup.terminate_process_group(proc)
                child_rc = proc.poll()
                break

            # Active SIGSTOP / SIGCONT thermal cooldown hysteresis
            if (not cooldown_active) and (t_gpu >= float(policy["cooldown_stop_c"])):
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, signal.SIGSTOP)
                    cooldown_active = True
                    ev = {"ts_utc": _utc_now_iso(), "event": "COOLDOWN_SIGSTOP", "t_gpu_c": t_gpu}
                    cooldown_events.append(ev)
                    t044.append_jsonl_durable(telemetry_path, ev)
                except ProcessLookupError:
                    pass
            elif cooldown_active and (t_gpu <= float(policy["cooldown_resume_c"])):
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, signal.SIGCONT)
                    cooldown_active = False
                    ev = {"ts_utc": _utc_now_iso(), "event": "COOLDOWN_SIGCONT", "t_gpu_c": t_gpu}
                    cooldown_events.append(ev)
                    t044.append_jsonl_durable(telemetry_path, ev)
                except ProcessLookupError:
                    pass

            if child_rc is not None:
                break
            time.sleep(float(policy["poll_interval_sec"]))

        if child_rc is None and proc is not None:
            child_rc = proc.wait(timeout=5.0)
    finally:
        if proc is not None and proc.poll() is None:
            kill_signal = t044_sup.terminate_process_group(proc)
            child_rc = proc.poll()
        t044_sup._safe_close_proc_handles(proc)

        if nonce_ledger_path is not None and nonce and (abort_reason is not None or child_rc != 0):
            nonce_cleanup = t057.finalize_t057_nonce_ledger_if_reserved(
                Path(nonce_ledger_path),
                nonce=str(nonce),
                status="ABORTED",
                reason=abort_reason or f"CHILD_NONZERO_EXIT:{child_rc}",
                attempt_index=int(attempt_index),
                stage="t057_sad",
            )
        final_status = "COMPLETED" if (abort_reason is None and child_rc == 0) else "ABORTED"
        launch_ledger.finalize_launch(
            launch_seq=launch_seq,
            status=final_status,
            reason=abort_reason or f"rc={child_rc}",
        )

    receipt = t044.sanitize_host_text_or_obj(
        {
            "schema": T057_SUPERVISOR_SCHEMA,
            "generated_at_utc": _utc_now_iso(),
            "status": "COMPLETED" if (abort_reason is None and child_rc == 0) else "ABORTED",
            "child_rc": child_rc,
            "abort_reason": abort_reason,
            "kill_signal": kill_signal,
            "launch_seq": launch_seq,
            "attempt_index": int(attempt_index),
            "samples": samples,
            "peak_gpu_temp_c": peak_gpu_temp,
            "peak_mem_temp_c": peak_mem_temp,
            "min_free_vram_mib": min_free_vram,
            "peak_task_vram_mib": peak_task_vram,
            "peak_out_dir_bytes": peak_out_bytes,
            "storage_limit_bytes": storage_limit_bytes,
            "max_observed_gap_sec": max_obs_gap,
            "cooldown_events": cooldown_events,
            "nonce_cleanup": nonce_cleanup,
            "manifest_sha256": manifest_sha256,
        }
    )
    t044.atomic_write_json(receipt_json_path, receipt)
    return receipt


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="STC-T057-SAD Local RTX 5080 External Supervisor v1")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_pre = sub.add_parser("preflight")
    sp_pre.add_argument("--config", required=True)
    sp_pre.add_argument("--out-dir", required=True)
    sp_pre.add_argument("--launch-ledger")
    sp_pre.add_argument("--cumulative-update-ledger")
    sp_pre.add_argument("--gpu-index", type=int, default=0)
    sp_pre.add_argument("--allow-synthetic-dim", action="store_true")
    sp_pre.add_argument("--allow-synthetic-h-ref", action="store_true")
    sp_pre.add_argument("--out")

    sp_launch = sub.add_parser("launch")
    sp_launch.add_argument("--config", required=True)
    sp_launch.add_argument("--execution-manifest", required=True)
    sp_launch.add_argument("--t053-ckpt-root", required=True)
    sp_launch.add_argument("--adapter-dir", required=True)
    sp_launch.add_argument("--splits-dir", required=True)
    sp_launch.add_argument("--exclusion-manifest", required=True)
    sp_launch.add_argument("--rem215-manifest", required=True)
    sp_launch.add_argument("--out-dir", required=True)
    sp_launch.add_argument("--attempt-index", type=int, default=1)
    sp_launch.add_argument("--resume-policy", default="FRESH_ONLY", choices=("FRESH_ONLY", "RESUME_ALLOWED"))
    sp_launch.add_argument("--gpu-index", type=int, default=0)
    sp_launch.add_argument("--out")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg_raw = t044.strict_json_loads(Path(args.config).read_bytes())
    cfg_sha = t044.sha256_file(Path(args.config))

    if args.cmd == "preflight":
        cfg = t057.validate_t057_sad_config(
            cfg_raw,
            allow_synthetic_dim=bool(args.allow_synthetic_dim),
            allow_synthetic_h_ref=bool(args.allow_synthetic_h_ref),
        )
        out_dir = Path(args.out_dir)
        payload = run_preflight(
            cfg,
            out_dir=out_dir,
            launch_ledger_path=Path(args.launch_ledger) if args.launch_ledger else (out_dir / "t057_sad_global_launch_ledger.json"),
            cum_ledger_path=(
                Path(args.cumulative_update_ledger)
                if args.cumulative_update_ledger
                else (out_dir / "t057_sad_cumulative_update_ledger.json")
            ),
            gpu_index=int(args.gpu_index),
        )
        san = t044.sanitize_host_text_or_obj(payload)
        if args.out:
            t044.atomic_write_json(Path(args.out), san)
        print(json.dumps(san, indent=2, sort_keys=True))
        return 0 if san["ready"] else 4

    if args.cmd == "launch":
        cfg = t057.validate_t057_sad_config(cfg_raw)
        man_path = Path(args.execution_manifest)
        m_doc = t044.strict_json_loads(man_path.read_bytes())
        try:
            t057.verify_t057_sad_execution_manifest(
                m_doc, cfg_raw=cfg_raw, config_sha256=cfg_sha, script_dir=SCRIPT_DIR
            )
        except t057.T057SADExecutionAuthError as exc:
            err = {"schema": T057_SUPERVISOR_SCHEMA, "authorized": False, "error_code": str(exc)}
            if args.out:
                t044.atomic_write_json(Path(args.out), err)
            print(json.dumps(err, indent=2, sort_keys=True))
            return 3

        out_dir = Path(args.out_dir)
        nonce_ledger_path = out_dir / "t057_sad_nonce_ledger.json"
        cum_ledger_path = out_dir / "t057_sad_cumulative_update_ledger.json"
        runner_script = SCRIPT_DIR / t057.T057_OWN_SCRIPT_FILENAMES["t057_runner_v1"]
        cmd = [
            sys.executable,
            str(runner_script),
            "run-arm-c",
            "--config",
            str(Path(args.config).resolve()),
            "--execution-manifest",
            str(man_path.resolve()),
            "--confirm-live-gpu-training",
            "--t053-ckpt-root",
            str(Path(args.t053_ckpt_root).resolve()),
            "--adapter-dir",
            str(Path(args.adapter_dir).resolve()),
            "--splits-dir",
            str(Path(args.splits_dir).resolve()),
            "--exclusion-manifest",
            str(Path(args.exclusion_manifest).resolve()),
            "--rem215-manifest",
            str(Path(args.rem215_manifest).resolve()),
            "--out-dir",
            str(out_dir.resolve()),
            "--device",
            "cuda:0",
            "--nonce-ledger",
            str(nonce_ledger_path.resolve()),
            "--cumulative-update-ledger",
            str(cum_ledger_path.resolve()),
            "--resume-policy",
            str(args.resume_policy),
            "--attempt-index",
            str(int(args.attempt_index)),
        ]
        rec = run_supervised_t057_child(
            cmd,
            cfg=cfg,
            out_dir=out_dir,
            receipt_json_path=out_dir / f"t057_supervisor_receipt_attempt_{int(args.attempt_index)}.json",
            nonce=str(m_doc["nonce"]).strip(),
            manifest_sha256=t044.sha256_file(man_path),
            nonce_ledger_path=nonce_ledger_path,
            cum_ledger_path=cum_ledger_path,
            attempt_index=int(args.attempt_index),
            gpu_index=int(args.gpu_index),
        )
        if args.out:
            t044.atomic_write_json(Path(args.out), rec)
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["status"] == "COMPLETED" else 4

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
