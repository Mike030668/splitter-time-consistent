#!/usr/bin/env python3
"""
STC-T053 V2 External Operational Preflight, Thermal/VRAM/Wall Watchdog & Bounded Retention Supervisor.

Strictly external wrapper around the DS-accepted, immutable V2 runner/core/config:
- Never modifies any DS-accepted V2 script, template, manifest, or Drive package artifact.
- Enforces metadata-only + exact-schedule-pin preflight on TRAIN364/DEV50 (Reserve23/HELDOUT50/EXCLUDED13 sealed).
- Enforces T044 v2.2 SERVER_GPU_THERMAL_PROFILE_V1 & SHARED_SERVER_GPU_MLOPS_V1 by default
  (`server_v100s`: 80/82/83/85/85 C, free>=4096 MiB, headroom>=2560 MiB, task_peak<=1536 MiB,
  poll<=0.8s, gap<=3.0s, wall<=14400s), and supports explicit fallback profile
  `local_rtx5080_laptop` (75/79/81/85 C) when selected explicitly via `--hardware-profile`.
- Enforces global <=2 physical launch accounting across ALL nonces (no auto-retry on killed/aborted runs).
- Enforces traceable bounded checkpoint retention keeping all 3 shared Stage 1 warmups, all 6 final
  u=4096 endpoints, active resume checkpoints, and ALL checkpoint_manifest.json + rng_and_schedule_state.json
  files while keeping total checkpoint storage <= 1024 MiB.
- Finalizes V2 nonce ledger entries left RESERVED upon abrupt process-group termination to ABORTED
  and preserves the mandatory abrupt-termination caveat.

Zero top-level torch / numpy / clearml imports.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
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
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_external_thermal_supervisor_v1_2 as t044_sup  # noqa: E402
import stc_stage_a_t044_unified_trainer_core_v2_2 as t044  # noqa: E402
import stc_stage_a_t053_full_trainer_core_v2 as t053  # noqa: E402


SUPERVISOR_V2_SCHEMA = "stage-a-t053-v2-external-supervisor-v1"
LAUNCH_LEDGER_SCHEMA = "stage-a-t053-v2-launch-accounting-ledger-v1"
PRUNING_RECEIPT_SCHEMA = "stage-a-t053-v2-checkpoint-pruning-receipt-v1"

ABRUPT_TERMINATION_CAVEAT = (
    "Abrupt process termination between optimizer.step() and durable telemetry may leave an unobserved physical update."
)

PINNED_V2_ARTIFACTS: dict[str, str] = {
    "stc_stage_a_t032_v3_ladder_core_v1.py": "85a5b45426ab2cd573d6d72ab1c46709f7b66d23a2add6d36b89b19efcbc2653",
    "stc_stage_a_t044_unified_trainer_core_v2_2.py": "57f34e8c8ee527eb6852eff849fc66ff39666ae83aeff1438df60ac145cb78ba",
    "stc_stage_a_t053_full_trainer_core_v2.py": "f04ee0ac05454330d10592953de6feafe3e337ba1e32eddae3c856058ba8574c",
    "stc_stage_a_t053_full_trainer_runner_v2.py": "a0ecc6bd4d33ba20f34ed5247550274743dc6bb84cb5ac4045898008831fec66",
    "stage_a_t053_full_trainer_train364_v2.template.json": "0b997ba5a46960af0a051a73fed1c3a6114d7bf3a029f492ac1f75215a0bfe73",
    "stage_a_t053_full_trainer_execution_manifest_v2.template.json": "81864517479cbed90c59b99522c2d7e6c54ff82f02eb00f5466eed8b14588830",
    "stc_stage_a_t044_external_thermal_supervisor_v1_2.py": "cc6656fcd22d68140deee2a4819f4758d8df16e65bf60c2db8053b9a0bcb5825",
}

PINNED_CONFIG_SHA256 = "0b997ba5a46960af0a051a73fed1c3a6114d7bf3a029f492ac1f75215a0bfe73"

PINNED_TRAIN364_SCHEDULES: dict[str, str] = {
    "seed_17": "76df380a45ce98d8b7785c8b911913d272a2d4e900a202becbc2561a577d37db",
    "seed_42": "993586e511c7e81a0b603de92fdb5e2828eaaa900f42db031e5af651bebde98d",
    "seed_101": "b7f19921823af8dae1abc2f1942c3934d46d4296b5ce1ec114ae39588e603edd",
}

PINNED_SHARD_SHA256 = "6ee8f828e2d8fc0515baae788855a89d1f4950b324c541ec0f1f1bf66a47db0a"
PINNED_HEADER_SHA256 = "df19ad7593d1de13ea02273c24738f19efb770f7b33b66161b1c042b282c4584"

EXPECTED_PARAM_COUNT_V3C_256 = 6_321_921
EST_CKPT_PAYLOAD_MIB = 72.35
DEFAULT_CHECKPOINT_STORAGE_BUDGET_MIB = 1024.0
DEFAULT_MIN_DISK_FREE_MIB = 4096.0
DEFAULT_MAX_GLOBAL_LAUNCHES = 2
T046_CALIBRATED_SEC_PER_UPDATE = 0.27735

DEFAULT_HARDWARE_PROFILE = "server_v100s"
LOCAL_RTX5080_UUID = "GPU-d8b53edf-4f35-8089-ec39-ef67ee4f3614"

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "server_v100s": {
        "gpu_index": int(t044_sup.EXPECTED_GPU_INDEX),
        "expected_gpu_uuid": str(t044.EXPECTED_GPU_UUID),
        "expected_gpu_name_substr": str(t044_sup.EXPECTED_GPU_NAME_SUBSTR),
        "launch_temp_lt_c": float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["gpu_temp_start_max_c"]),
        "warn_temp_ge_c": float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["gpu_temp_warning_c"]),
        "abort_temp_ge_c": float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["gpu_temp_watchdog_max_c"]),
        "hbm_abort_temp_ge_c": float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["gpu_mem_temp_watchdog_max_c"]),
        "min_free_vram_mib": float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["min_free_vram_mib"]),
        "task_vram_ceiling_mib": float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["task_peak_vram_budget_mib"]),
        "owner_headroom_mib": float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["shared_gpu_vram_headroom_mib"]),
        "cooldown_pause_temp_ge_c": None,
        "cooldown_resume_temp_le_c": None,
        "local_fallback": False,
    },
    "local_rtx5080_laptop": {
        "gpu_index": 0,
        "expected_gpu_uuid": LOCAL_RTX5080_UUID,
        "expected_gpu_name_substr": "RTX 5080",
        "launch_temp_lt_c": 75.0,
        "warn_temp_ge_c": 79.0,
        "abort_temp_ge_c": 81.0,
        "hbm_abort_temp_ge_c": 85.0,
        "min_free_vram_mib": float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["min_free_vram_mib"]),
        "task_vram_ceiling_mib": float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["task_peak_vram_budget_mib"]),
        "owner_headroom_mib": float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["shared_gpu_vram_headroom_mib"]),
        "cooldown_pause_temp_ge_c": 78.0,
        "cooldown_resume_temp_le_c": 66.0,
        "local_fallback": True,
    },
}

_SYNTHETIC_TEST_TOKEN = t044_sup._SYNTHETIC_TEST_TOKEN


class T053V2SupervisorError(RuntimeError):
    """Fail-closed supervisor error."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_python_bin(python_bin: str | None) -> str:
    if python_bin and str(python_bin).strip():
        return str(python_bin).strip()
    venv_py = SCRIPT_DIR.parent / ".venv/bin/python"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_v2_supervisor_policy(
    *,
    hardware_profile: str = DEFAULT_HARDWARE_PROFILE,
    gpu_index: int | None = None,
    expected_gpu_uuid: str | None = None,
    wall_timeout_sec: float = float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["wall_timeout_sec"]),
    poll_interval_sec: float = float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["thermal_poll_interval_sec"]),
    max_observation_gap_sec: float = float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["max_observation_gap_sec"]),
    checkpoint_storage_budget_mib: float = DEFAULT_CHECKPOINT_STORAGE_BUDGET_MIB,
    max_global_launches: int = DEFAULT_MAX_GLOBAL_LAUNCHES,
    cooldown_wait_sec: float = 0.0,
) -> dict[str, Any]:
    if str(hardware_profile) not in HARDWARE_PROFILES:
        raise T053V2SupervisorError(f"UNSUPPORTED_HARDWARE_PROFILE:{hardware_profile}")
    if float(wall_timeout_sec) > float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["wall_timeout_sec"]):
        raise T053V2SupervisorError("WALL_TIMEOUT_RELAXATION_FORBIDDEN")
    if float(poll_interval_sec) > float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["thermal_poll_interval_sec"]):
        raise T053V2SupervisorError("POLL_INTERVAL_RELAXATION_FORBIDDEN")
    if float(max_observation_gap_sec) > float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["max_observation_gap_sec"]):
        raise T053V2SupervisorError("OBSERVATION_GAP_RELAXATION_FORBIDDEN")
    if float(checkpoint_storage_budget_mib) <= 0.0 or float(checkpoint_storage_budget_mib) > DEFAULT_CHECKPOINT_STORAGE_BUDGET_MIB:
        raise T053V2SupervisorError("CHECKPOINT_STORAGE_BUDGET_RELAXATION_FORBIDDEN")
    if int(max_global_launches) <= 0 or int(max_global_launches) > int(t053.APPROVED_HARDWARE_THERMAL_LIMITS["max_attempts"]):
        raise T053V2SupervisorError("MAX_GLOBAL_LAUNCHES_RELAXATION_FORBIDDEN")

    prof = HARDWARE_PROFILES[str(hardware_profile)]
    resolved_gpu_index = int(prof["gpu_index"]) if gpu_index is None else int(gpu_index)
    resolved_gpu_uuid = str(prof["expected_gpu_uuid"]) if expected_gpu_uuid is None else str(expected_gpu_uuid)

    base = t044_sup.build_supervisor_policy(
        gpu_index=resolved_gpu_index,
        expected_gpu_uuid=resolved_gpu_uuid,
        launch_temp_lt_c=float(prof["launch_temp_lt_c"]),
        warn_temp_ge_c=float(prof["warn_temp_ge_c"]),
        abort_temp_ge_c=float(prof["abort_temp_ge_c"]),
        hbm_abort_temp_ge_c=float(prof["hbm_abort_temp_ge_c"]),
        min_free_vram_mib=float(prof["min_free_vram_mib"]),
        task_vram_ceiling_mib=float(prof["task_vram_ceiling_mib"]),
        owner_headroom_mib=float(prof["owner_headroom_mib"]),
        wall_timeout_sec=float(wall_timeout_sec),
        poll_interval_sec=float(poll_interval_sec),
        max_observation_gap_sec=float(max_observation_gap_sec),
        cooldown_wait_sec=float(cooldown_wait_sec),
    )
    base.update(
        {
            "expected_gpu_name_substr": str(prof["expected_gpu_name_substr"]),
            "hardware_profile": str(hardware_profile),
            "local_fallback_explicitly_selected": bool(prof["local_fallback"]),
            "cooldown_pause_temp_ge_c": prof.get("cooldown_pause_temp_ge_c"),
            "cooldown_resume_temp_le_c": prof.get("cooldown_resume_temp_le_c"),
            "v2_supervisor_schema": SUPERVISOR_V2_SCHEMA,
            "checkpoint_storage_budget_mib": float(checkpoint_storage_budget_mib),
            "max_global_launches": int(max_global_launches),
            "retention_policy": "EXTERNAL_BOUNDED_RETENTION_PRESERVING_ALL_87_MANIFESTS_S1_AND_FINAL_ENDPOINTS",
            "abrupt_termination_caveat": ABRUPT_TERMINATION_CAVEAT,
        }
    )
    return base


class T053V2LaunchAccountingLedger:
    """Flock-protected global launch accounting ledger enforcing <= 2 physical launches across ALL nonces."""

    def __init__(self, ledger_path: Path, *, max_global_launches: int = DEFAULT_MAX_GLOBAL_LAUNCHES) -> None:
        self.path = Path(ledger_path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.max_global_launches = int(max_global_launches)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked():
            if not self.path.is_file():
                t044.atomic_write_json(
                    self.path,
                    {
                        "schema": LAUNCH_LEDGER_SCHEMA,
                        "max_global_launches": self.max_global_launches,
                        "launches": [],
                    },
                )

    @contextmanager
    def _locked(self) -> Any:
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def _load(self) -> dict[str, Any]:
        return t044.strict_json_loads(self.path.read_bytes())

    def snapshot(self) -> dict[str, Any]:
        with self._locked():
            return self._load()

    def reserve_launch(
        self,
        *,
        nonce: str,
        attempt_index: int,
        resume_policy: str,
        config_sha256: str,
        manifest_sha256: str,
    ) -> int:
        with self._locked():
            doc = self._load()
            launches = list(doc.get("launches", []))
            if len(launches) >= self.max_global_launches:
                raise T053V2SupervisorError(
                    f"GLOBAL_LAUNCH_CAP_EXCEEDED:used={len(launches)}>=max={self.max_global_launches}"
                )
            for prev in launches:
                if str(prev.get("status")) in {"RESERVED_LAUNCHING", "RUNNING"}:
                    raise T053V2SupervisorError(f"ACTIVE_OR_UNFINALIZED_PRIOR_LAUNCH:{prev.get('launch_index')}")
            launch_index = len(launches) + 1
            launches.append(
                {
                    "launch_index": int(launch_index),
                    "nonce_sha256": hashlib.sha256(str(nonce).encode("utf-8")).hexdigest(),
                    "attempt_index": int(attempt_index),
                    "resume_policy": str(resume_policy),
                    "config_sha256": str(config_sha256),
                    "manifest_sha256": str(manifest_sha256),
                    "status": "RESERVED_LAUNCHING",
                    "reserved_at_utc": utc_now_iso(),
                }
            )
            doc["max_global_launches"] = self.max_global_launches
            doc["launches"] = launches
            t044.atomic_write_json(self.path, doc)
            return launch_index

    def update_status(self, launch_index: int, *, status: str, reason: str, details: Mapping[str, Any] | None = None) -> None:
        with self._locked():
            doc = self._load()
            launches = list(doc.get("launches", []))
            for rec in launches:
                if int(rec.get("launch_index", -1)) == int(launch_index):
                    rec["status"] = str(status)
                    rec["reason"] = str(reason)
                    rec["updated_at_utc"] = utc_now_iso()
                    if details:
                        rec["details"] = dict(details)
                    break
            else:
                raise T053V2SupervisorError(f"LAUNCH_INDEX_NOT_FOUND:{launch_index}")
            doc["launches"] = launches
            t044.atomic_write_json(self.path, doc)


def _finalize_v2_nonce_ledger_if_reserved(
    nonce_ledger_path: Path,
    *,
    nonce: str,
    status: str,
    reason: str,
    attempt_index: int,
) -> dict[str, Any]:
    """Fail-closed cleanup when child exits or is killed before finalizing runner_v2 nonce ledger."""
    p = Path(nonce_ledger_path)
    lock_p = p.with_suffix(p.suffix + ".lock")
    if not p.is_file():
        return {"updated": False, "reason": "LEDGER_FILE_NOT_CREATED"}
    nonce_hash = hashlib.sha256(str(nonce).encode("utf-8")).hexdigest()
    p.parent.mkdir(parents=True, exist_ok=True)
    with lock_p.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            doc = t044.strict_json_loads(p.read_bytes())
            entries = dict(doc.get("entries", {}))
            rec = entries.get(nonce_hash)
            if not isinstance(rec, dict):
                return {"updated": False, "reason": "NONCE_NOT_RESERVED_BY_CHILD"}
            cur_status = str(rec.get("status", ""))
            if cur_status != "RESERVED":
                return {"updated": False, "observed_status": cur_status}
            rec_upd = dict(rec)
            rec_upd.update(
                {
                    "status": str(status),
                    "reason": str(reason),
                    "attempt_index": int(attempt_index),
                    "finalized_by_external_supervisor": True,
                    "caveat": ABRUPT_TERMINATION_CAVEAT,
                    "finalized_at_utc": utc_now_iso(),
                }
            )
            entries[nonce_hash] = rec_upd
            doc["entries"] = entries
            t044.atomic_write_json(p, doc)
            return {"updated": True, "previous_status": cur_status, "new_status": str(status)}
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def measure_checkpoint_storage_bytes(out_root: Path) -> dict[str, Any]:
    ckpt_root = Path(out_root) / "checkpoints"
    if not ckpt_root.exists():
        return {"total_bytes": 0, "payload_bytes": 0, "metadata_bytes": 0, "manifest_count": 0, "ckpt_dirs": 0}
    total_bytes = 0
    payload_bytes = 0
    metadata_bytes = 0
    manifest_count = 0
    ckpt_dirs = 0
    for dirpath, _dirnames, filenames in os.walk(ckpt_root):
        dp = Path(dirpath)
        if "checkpoint_manifest.json" in filenames:
            manifest_count += 1
        if dp.name.startswith("u") and dp.name[1:].isdigit():
            ckpt_dirs += 1
        for fn in filenames:
            fp = dp / fn
            try:
                sz = fp.stat().st_size
            except FileNotFoundError:
                continue
            total_bytes += sz
            if fn.endswith(".pt") or ".pt.tmp-" in fn:
                payload_bytes += sz
            else:
                metadata_bytes += sz
    return {
        "total_bytes": int(total_bytes),
        "total_mib": round(total_bytes / (1024.0 * 1024.0), 4),
        "payload_bytes": int(payload_bytes),
        "metadata_bytes": int(metadata_bytes),
        "manifest_count": int(manifest_count),
        "ckpt_dirs": int(ckpt_dirs),
    }


def _collect_protected_ckpt_rel_dirs(out_root: Path) -> set[str]:
    protected: set[str] = set()
    resume_dir = Path(out_root) / "resume_state"
    if not resume_dir.is_dir():
        return protected
    for rp in sorted(resume_dir.glob("*.json")):
        try:
            doc = t044.strict_json_loads(rp.read_bytes())
        except Exception:
            continue
        for key in ("ckpt_ref", "latest_ckpt_ref", "final_ckpt_ref"):
            ref = doc.get(key)
            if isinstance(ref, dict):
                rel = ref.get("checkpoint_rel_dir") or ref.get("rel_dir")
                if rel:
                    protected.add(str(rel).strip("/"))
    return protected


def _read_valid_ckpt_manifest(ckpt_dir: Path) -> tuple[dict[str, Any], str] | None:
    man_path = ckpt_dir / "checkpoint_manifest.json"
    if not man_path.is_file():
        return None
    try:
        raw = man_path.read_bytes()
        doc = t044.strict_json_loads(raw)
        if not isinstance(doc, dict) or "step" not in doc or "arm_key" not in doc:
            return None
        return doc, hashlib.sha256(raw).hexdigest()
    except Exception:
        return None


def prune_superseded_periodic_checkpoints(
    out_root: Path,
    *,
    final_step: int,
    budget_mib: float = DEFAULT_CHECKPOINT_STORAGE_BUDGET_MIB,
    pruning_receipt_jsonl_path: Path | None = None,
) -> dict[str, Any]:
    """
    Prune superseded intermediate Stage-2 weight/AdamW payloads ONLY after verifying intact
    checkpoint_manifest.json, always preserving:
    - ALL shared_stage1 checkpoints,
    - ALL final endpoint checkpoints (step >= final_step),
    - ALL active resume_state-referenced checkpoints,
    - latest completed intermediate backup per active (arm_key, seed) if endpoint not yet finalized,
    - ALL checkpoint_manifest.json and rng_and_schedule_state.json metadata files across every u<step>.
    """
    out_p = Path(out_root)
    ckpt_root = out_p / "checkpoints"
    protected_rel = _collect_protected_ckpt_rel_dirs(out_p)
    pruned_events: list[dict[str, Any]] = []
    freed_total = 0

    if ckpt_root.is_dir():
        for arm_dir in sorted(p for p in ckpt_root.iterdir() if p.is_dir()):
            arm_key = arm_dir.name
            if arm_key == "shared_stage1":
                continue
            for seed_dir in sorted(p for p in arm_dir.iterdir() if p.is_dir() and p.name.startswith("seed_")):
                seed_str = seed_dir.name.replace("seed_", "", 1)
                if not seed_str.isdigit():
                    continue
                seed_val = int(seed_str)
                committed: list[tuple[int, Path, dict[str, Any], str]] = []
                for u_dir in seed_dir.iterdir():
                    if not (u_dir.is_dir() and u_dir.name.startswith("u") and u_dir.name[1:].isdigit()):
                        continue
                    parsed = _read_valid_ckpt_manifest(u_dir)
                    if parsed is None:
                        continue
                    man_doc, man_sha = parsed
                    step_val = int(man_doc["step"])
                    committed.append((step_val, u_dir, man_doc, man_sha))

                if not committed:
                    continue
                committed.sort(key=lambda item: item[0])
                has_final = any(item[0] >= int(final_step) for item in committed)
                intermediates = [item for item in committed if item[0] < int(final_step)]
                if not intermediates:
                    continue
                # Retain the newest completed intermediate backup while endpoint u<final_step> is pending.
                candidates = intermediates if has_final else intermediates[:-1]

                for step_val, u_dir, _man_doc, man_sha in candidates:
                    rel_dir = f"checkpoints/{arm_key}/seed_{seed_val}/{u_dir.name}"
                    if rel_dir in protected_rel:
                        continue
                    removed_files: list[dict[str, Any]] = []
                    for payload_fn in ("model_state.pt", "adamw_state.pt"):
                        fp = u_dir / payload_fn
                        if fp.is_file():
                            sz = fp.stat().st_size
                            fp.unlink()
                            freed_total += sz
                            removed_files.append({"filename": payload_fn, "bytes": int(sz)})
                    if removed_files:
                        after_stats = measure_checkpoint_storage_bytes(out_p)
                        ev = {
                            "schema": PRUNING_RECEIPT_SCHEMA,
                            "ts_utc": utc_now_iso(),
                            "arm_key": arm_key,
                            "seed": seed_val,
                            "step": step_val,
                            "checkpoint_rel_dir": rel_dir,
                            "preserved_manifest_sha256": man_sha,
                            "removed_files": removed_files,
                            "freed_bytes": int(sum(x["bytes"] for x in removed_files)),
                            "remaining_ckpt_bytes": int(after_stats["total_bytes"]),
                            "budget_bytes": int(float(budget_mib) * 1024 * 1024),
                        }
                        pruned_events.append(ev)
                        if pruning_receipt_jsonl_path is not None:
                            t044.append_jsonl_durable(pruning_receipt_jsonl_path, ev)

    final_stats = measure_checkpoint_storage_bytes(out_p)
    return {
        "schema": PRUNING_RECEIPT_SCHEMA,
        "pruned_count": len(pruned_events),
        "freed_bytes": int(freed_total),
        "remaining_stats": final_stats,
        "budget_mib": float(budget_mib),
        "within_budget": bool(final_stats["total_bytes"] <= int(float(budget_mib) * 1024 * 1024)),
        "events": pruned_events,
    }


def verify_preserved_endpoints(
    out_root: Path,
    *,
    seeds: Sequence[int],
    arm_keys: Sequence[str],
    stage1_updates: int,
    final_step: int,
) -> dict[str, Any]:
    out_p = Path(out_root)
    missing: list[str] = []
    verified: list[str] = []
    targets: list[tuple[str, int, int]] = [("shared_stage1", int(s), int(stage1_updates)) for s in seeds]
    for s in seeds:
        for ak in arm_keys:
            targets.append((str(ak), int(s), int(final_step)))

    for arm_key, seed, step in targets:
        rel_dir = f"checkpoints/{arm_key}/seed_{seed}/u{step}"
        d = out_p / rel_dir
        req = (d / "model_state.pt", d / "adamw_state.pt", d / "rng_and_schedule_state.json", d / "checkpoint_manifest.json")
        if all(p.is_file() and p.stat().st_size > 0 for p in req):
            verified.append(rel_dir)
        else:
            missing.append(rel_dir)

    stats = measure_checkpoint_storage_bytes(out_p)
    return {
        "all_preserved_ok": len(missing) == 0,
        "verified_endpoints": verified,
        "missing_endpoints": missing,
        "manifest_count_on_disk": stats["manifest_count"],
        "total_ckpt_bytes": stats["total_bytes"],
        "total_ckpt_mib": stats["total_mib"],
    }


def _run_json_subprocess(cmd: Sequence[str], *, cwd: Path, allow_nonzero: bool = False) -> tuple[int, dict[str, Any], str]:
    cp = subprocess.run(list(cmd), cwd=str(cwd), capture_output=True, text=True, check=False)
    text_out = cp.stdout.strip() or cp.stderr.strip()
    if cp.returncode != 0 and not allow_nonzero:
        raise T053V2SupervisorError(f"SUBPROCESS_FAILED(rc={cp.returncode}):{' '.join(cmd)}:{text_out[:500]}")
    try:
        parsed = json.loads(cp.stdout) if cp.stdout.strip() else json.loads(cp.stderr)
    except Exception as exc:
        raise T053V2SupervisorError(f"SUBPROCESS_NON_JSON(rc={cp.returncode}):{' '.join(cmd)}:{exc}") from exc
    return int(cp.returncode), parsed, text_out


def run_operational_preflight(
    *,
    config_path: Path,
    adapter_dir: Path,
    splits_dir: Path,
    exclusion_manifest: Path,
    rem215_manifest: Path,
    out_dir: Path,
    execution_manifest_path: Path | None = None,
    python_bin: str | None = None,
    hardware_profile: str = DEFAULT_HARDWARE_PROFILE,
    gpu_index: int | None = None,
    offline_preflight_only: bool = False,
    allow_synthetic_dim: bool = False,
    allow_custom_config_for_test: bool = False,
    nvidia_smi_probe: Callable[[int, str], dict[str, Any]] | None = None,
    probe_token: Any = None,
    out_json_path: Path | None = None,
    checkpoint_storage_budget_mib: float = DEFAULT_CHECKPOINT_STORAGE_BUDGET_MIB,
    min_disk_free_mib: float = DEFAULT_MIN_DISK_FREE_MIB,
    wall_timeout_sec: float = float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["wall_timeout_sec"]),
) -> dict[str, Any]:
    """Consolidated external fail-closed operational preflight for STC-T053 V2."""
    if nvidia_smi_probe is not None and probe_token is not _SYNTHETIC_TEST_TOKEN:
        raise T053V2SupervisorError("SYNTHETIC_GPU_PROBE_FORBIDDEN_IN_PRODUCTION")

    py_runtime = _resolve_python_bin(python_bin)
    cfg_p = Path(config_path).resolve()
    raw_bytes = cfg_p.read_bytes()
    actual_cfg_sha = hashlib.sha256(raw_bytes).hexdigest()
    raw_cfg = t044.strict_json_loads(raw_bytes)
    cfg = t053.validate_t053_v2_config(raw_cfg, allow_synthetic_dim=bool(allow_synthetic_dim))

    if not allow_custom_config_for_test and actual_cfg_sha != PINNED_CONFIG_SHA256:
        raise T053V2SupervisorError(f"CONFIG_SHA256_MISMATCH:{actual_cfg_sha}!={PINNED_CONFIG_SHA256}")

    # 1. Verify exact SHA-256 of pinned scripts & templates (before executing anything)
    observed_shas: dict[str, str] = {}
    for fname, expected_sha in PINNED_V2_ARTIFACTS.items():
        fpath = SCRIPT_DIR / fname
        if not fpath.is_file():
            raise T053V2SupervisorError(f"MISSING_PINNED_ARTIFACT:{fname}")
        obs = _sha256_file(fpath)
        if obs != expected_sha:
            raise T053V2SupervisorError(f"ARTIFACT_SHA256_MISMATCH:{fname}:{obs}!={expected_sha}")
        observed_shas[fname] = obs

    runner_path = SCRIPT_DIR / "stc_stage_a_t053_full_trainer_runner_v2.py"
    work_cwd = SCRIPT_DIR.parent.parent

    # 2. Offline python3 -S -B check-config
    check_cfg_cmd = [sys.executable, "-S", "-B", str(runner_path), "check-config", "--config", str(cfg_p)]
    if allow_synthetic_dim:
        check_cfg_cmd.append("--allow-synthetic-dim")
    _, check_cfg_res, _ = _run_json_subprocess(check_cfg_cmd, cwd=work_cwd)
    if check_cfg_res.get("status") != "OK":
        raise T053V2SupervisorError(f"CHECK_CONFIG_NOT_OK:{check_cfg_res}")
    if any(bool(check_cfg_res.get(k)) for k in ("torch_imported", "numpy_imported", "clearml_imported")):
        raise T053V2SupervisorError(f"FORBIDDEN_IMPORT_IN_CHECK_CONFIG:{check_cfg_res}")

    # 3. Offline python3 -S -B audit-metadata (header-only, payload_bytes_read=0)
    audit_cmd = [
        sys.executable,
        "-S",
        "-B",
        str(runner_path),
        "audit-metadata",
        "--adapter-dir",
        str(Path(adapter_dir).resolve()),
        "--splits-dir",
        str(Path(splits_dir).resolve()),
        "--exclusion-manifest",
        str(Path(exclusion_manifest).resolve()),
        "--rem215-manifest",
        str(Path(rem215_manifest).resolve()),
    ]
    _, audit_res, _ = _run_json_subprocess(audit_cmd, cwd=work_cwd)
    if int(audit_res.get("payload_bytes_read", -1)) != 0:
        raise T053V2SupervisorError(f"AUDIT_METADATA_NONZERO_PAYLOAD_READ:{audit_res.get('payload_bytes_read')}")
    if not allow_custom_config_for_test:
        if audit_res.get("manifest_declared_shard_sha256") != PINNED_SHARD_SHA256:
            raise T053V2SupervisorError("SHARD_SHA256_MISMATCH")
        if audit_res.get("safetensors_header_sha256") != PINNED_HEADER_SHA256:
            raise T053V2SupervisorError("SAFETENSORS_HEADER_SHA256_MISMATCH")
    if (
        int(audit_res.get("train364_count", -1)) != 364
        or int(audit_res.get("reserve23_count", -1)) != 23
        or int(audit_res.get("dev50_count", -1)) != 50
        or int(audit_res.get("heldout50_count", -1)) != 50
        or int(audit_res.get("excluded13_count", -1)) != 13
    ) and not allow_synthetic_dim:
        raise T053V2SupervisorError(f"SPLIT_COUNTS_MISMATCH:{audit_res}")

    # 4. External describe-plan schedule hash pin parity (fail-closed if any seed schedule drifts)
    plan_cmd = [
        py_runtime,
        "-B",
        str(runner_path),
        "describe-plan",
        "--config",
        str(cfg_p),
        "--adapter-dir",
        str(Path(adapter_dir).resolve()),
        "--splits-dir",
        str(Path(splits_dir).resolve()),
        "--exclusion-manifest",
        str(Path(exclusion_manifest).resolve()),
        "--rem215-manifest",
        str(Path(rem215_manifest).resolve()),
    ]
    if allow_synthetic_dim:
        plan_cmd.append("--allow-synthetic-dim")
    _, plan_res, _ = _run_json_subprocess(plan_cmd, cwd=work_cwd)
    sched_summaries = plan_res.get("per_seed_schedule_summaries", {})
    expected_pins = raw_cfg.get("pinned_schedule_sha256s", PINNED_TRAIN364_SCHEDULES)
    schedule_pin_checks: dict[str, Any] = {}
    for seed in cfg.seeds:
        sk = f"seed_{seed}"
        obs_sched = str(sched_summaries.get(sk, {}).get("schedule_sha256", ""))
        exp_sched = str(expected_pins.get(sk, ""))
        if not obs_sched or not exp_sched or obs_sched != exp_sched:
            raise T053V2SupervisorError(f"SCHEDULE_PIN_MISMATCH:{sk}:actual={obs_sched}!=expected={exp_sched}")
        schedule_pin_checks[sk] = {"actual": obs_sched, "expected": exp_sched, "match": True}

    # 5. Checkpoint storage & disk feasibility accounting
    out_p = Path(out_dir).resolve()
    probe_dir = out_p if out_p.exists() else out_p.parent
    while not probe_dir.exists() and probe_dir != probe_dir.parent:
        probe_dir = probe_dir.parent
    disk_free_bytes = shutil.disk_usage(probe_dir).free
    disk_free_mib = round(disk_free_bytes / (1024.0 * 1024.0), 2)
    if disk_free_mib < float(min_disk_free_mib):
        raise T053V2SupervisorError(f"DISK_FREE_TOO_LOW:{disk_free_mib}MiB<{min_disk_free_mib}MiB")

    n_seeds = len(cfg.seeds)
    n_arms = len(cfg.arms)
    per_arm_periodic = len(cfg.eval_updates_stage2) if hasattr(cfg, "eval_updates_stage2") else len(
        list(raw_cfg.get("dev50_selection_policy", {}).get("periodic_checkpoint_and_eval_updates", [0] * 14))
    )
    raw_total_ckpts = n_seeds + (n_seeds * n_arms * per_arm_periodic)
    raw_est_mib = round(raw_total_ckpts * EST_CKPT_PAYLOAD_MIB, 2)
    # Peak retained = 3 shared S1 + 6 final/latest-backup + up to 2 transient checkpoints before poll prune
    peak_retained_slots = n_seeds + (n_seeds * n_arms) + 2
    peak_retained_est_mib = round(peak_retained_slots * EST_CKPT_PAYLOAD_MIB, 2)
    storage_feasible = peak_retained_est_mib <= float(checkpoint_storage_budget_mib)
    if not storage_feasible:
        raise T053V2SupervisorError(
            f"BOUNDED_RETENTION_PEAK_EXCEEDS_BUDGET:{peak_retained_est_mib}>{checkpoint_storage_budget_mib}"
        )

    # 6. Wall-time & controlled-resume accounting
    total_logical_updates = len(cfg.seeds) * (cfg.stage1_updates + len(cfg.arms) * cfg.stage2_updates)
    est_train_sec = round(total_logical_updates * T046_CALIBRATED_SEC_PER_UPDATE, 1)
    est_eval_sec = round(n_seeds * n_arms * per_arm_periodic * 18.0, 1)
    est_total_sec = round(est_train_sec + est_eval_sec, 1)
    wall_accounting = {
        "t046_calibrated_sec_per_update": T046_CALIBRATED_SEC_PER_UPDATE,
        "total_logical_updates": int(total_logical_updates),
        "est_train_only_sec": est_train_sec,
        "est_eval_and_ckpt_margin_sec": est_eval_sec,
        "est_total_sec": est_total_sec,
        "est_total_hours": round(est_total_sec / 3600.0, 2),
        "per_attempt_wall_timeout_sec": float(wall_timeout_sec),
        "max_global_launches": DEFAULT_MAX_GLOBAL_LAUNCHES,
        "fits_single_attempt_expected": est_total_sec < float(wall_timeout_sec),
        "controlled_pause_mechanism": "--max-stage2-steps-this-attempt (safe per-step pause writing resume_state/*.json)",
        "abrupt_termination_caveat": ABRUPT_TERMINATION_CAVEAT,
    }

    # 7. GPU thermal/identity/VRAM gate (fail-closed against wrong GPU/laptop/hot GPU)
    policy = build_v2_supervisor_policy(
        hardware_profile=str(hardware_profile),
        gpu_index=gpu_index,
        wall_timeout_sec=float(wall_timeout_sec),
        checkpoint_storage_budget_mib=float(checkpoint_storage_budget_mib),
    )
    gpu_gate: dict[str, Any]
    if offline_preflight_only:
        gpu_gate = {
            "gpu_gate_status": "SKIPPED_OFFLINE_LOCAL_PREP",
            "gate_ok": False,
            "reasons": ["OFFLINE_PREFLIGHT_ONLY_REQUESTED"],
        }
    else:
        snap = t044_sup.query_nvidia_smi_snapshot(
            gpu_index=int(policy["gpu_index"]),
            nvidia_smi_probe=nvidia_smi_probe,
            probe_token=probe_token,
            phase="preflight_gpu_gate",
        )
        ok, reasons = t044_sup.evaluate_launch_gate(snap, policy)
        if not ok:
            raise T053V2SupervisorError(f"PREFLIGHT_GPU_GATE_FAILED:{';'.join(reasons)}")
        gpu_gate = {
            "gpu_gate_status": "PASS",
            "gate_ok": True,
            "snapshot": snap,
            "reasons": [],
        }

    # 8. Owner manifest verification
    owner_activation: dict[str, Any]
    if execution_manifest_path is not None:
        man_p = Path(execution_manifest_path).resolve()
        verify_cmd = [
            sys.executable,
            "-S",
            "-B",
            str(runner_path),
            "verify-execution-manifest",
            "--config",
            str(cfg_p),
            "--execution-manifest",
            str(man_p),
        ]
        if allow_synthetic_dim:
            verify_cmd.append("--allow-synthetic-dim")
        rc_m, man_res, txt_m = _run_json_subprocess(verify_cmd, cwd=work_cwd, allow_nonzero=True)
        if rc_m != 0 or man_res.get("status") != "AUTHORIZED":
            raise T053V2SupervisorError(f"EXECUTION_MANIFEST_DENIED(rc={rc_m}):{txt_m[:400]}")
        owner_activation = {
            "owner_activation_status": "AUTHORIZED",
            "manifest_sha256": _sha256_file(man_p),
            "auth": man_res.get("auth", {}),
        }
    else:
        owner_activation = {
            "owner_activation_status": "PENDING_OWNER_SIGNED_MANIFEST",
            "ready_to_launch": False,
        }

    ready_for_live = (
        not offline_preflight_only
        and bool(gpu_gate.get("gate_ok", False))
        and owner_activation.get("owner_activation_status") == "AUTHORIZED"
    )

    receipt = {
        "schema": SUPERVISOR_V2_SCHEMA,
        "command": "preflight",
        "ts_utc": utc_now_iso(),
        "config_sha256": actual_cfg_sha,
        "observed_artifact_sha256s": observed_shas,
        "check_config": {
            "status": check_cfg_res.get("status"),
            "torch_imported": check_cfg_res.get("torch_imported"),
            "numpy_imported": check_cfg_res.get("numpy_imported"),
            "clearml_imported": check_cfg_res.get("clearml_imported"),
        },
        "metadata_audit": {
            "payload_bytes_read": audit_res.get("payload_bytes_read"),
            "header_bytes_read": audit_res.get("header_bytes_read"),
            "safetensors_header_sha256": audit_res.get("safetensors_header_sha256"),
            "manifest_declared_shard_sha256": audit_res.get("manifest_declared_shard_sha256"),
            "train364_count": audit_res.get("train364_count"),
            "reserve23_count": audit_res.get("reserve23_count"),
            "dev50_count": audit_res.get("dev50_count"),
            "heldout50_count": audit_res.get("heldout50_count"),
            "excluded13_count": audit_res.get("excluded13_count"),
            "reserve23_sealed": audit_res.get("reserve23_sealed"),
            "heldout50_sealed": audit_res.get("heldout50_sealed"),
            "excluded13_sealed": audit_res.get("excluded13_sealed"),
        },
        "schedule_pin_checks": schedule_pin_checks,
        "storage_preflight": {
            "raw_total_ckpts": int(raw_total_ckpts),
            "raw_est_mib": raw_est_mib,
            "peak_retained_slots": int(peak_retained_slots),
            "peak_retained_est_mib": peak_retained_est_mib,
            "approved_budget_mib": float(checkpoint_storage_budget_mib),
            "bounded_retention_feasible": storage_feasible,
            "target_filesystem_free_mib": disk_free_mib,
            "min_disk_free_mib": float(min_disk_free_mib),
        },
        "wall_accounting": wall_accounting,
        "policy": policy,
        "gpu_gate": gpu_gate,
        "owner_activation": owner_activation,
        "ready_for_live_launch": bool(ready_for_live),
    }
    sanitized = t044.sanitize_host_text_or_obj(receipt)
    if out_json_path is not None:
        r_sha, _ = t044.atomic_write_json(Path(out_json_path), sanitized)
        sanitized["preflight_receipt_sha256"] = r_sha
    return sanitized


def launch_supervised_t053_v2(
    *,
    config_path: Path,
    execution_manifest_path: Path,
    adapter_dir: Path,
    splits_dir: Path,
    exclusion_manifest: Path,
    rem215_manifest: Path,
    out_dir: Path,
    nonce_ledger_path: Path,
    launch_ledger_path: Path,
    supervisor_dir: Path | None = None,
    python_bin: str | None = None,
    hardware_profile: str = DEFAULT_HARDWARE_PROFILE,
    gpu_index: int | None = None,
    device: str | None = None,
    resume_policy: str = "FRESH_ONLY",
    attempt_index: int = 1,
    max_stage2_steps_this_attempt: int | None = None,
    wall_timeout_sec: float = float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["wall_timeout_sec"]),
    poll_interval_sec: float = float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["thermal_poll_interval_sec"]),
    max_observation_gap_sec: float = float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["max_observation_gap_sec"]),
    checkpoint_storage_budget_mib: float = DEFAULT_CHECKPOINT_STORAGE_BUDGET_MIB,
    allow_synthetic_dim: bool = False,
    allow_custom_config_for_test: bool = False,
    nvidia_smi_probe: Callable[[int, str], dict[str, Any]] | None = None,
    probe_token: Any = None,
    child_cmd_override: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Execute unchanged stc_stage_a_t053_full_trainer_runner_v2.py inside an external PG watchdog
    with global <=2 launch accounting and traceable bounded checkpoint retention.
    """
    if nvidia_smi_probe is not None and probe_token is not _SYNTHETIC_TEST_TOKEN:
        raise T053V2SupervisorError("SYNTHETIC_GPU_PROBE_FORBIDDEN_IN_PRODUCTION")
    if child_cmd_override is not None and probe_token is not _SYNTHETIC_TEST_TOKEN:
        raise T053V2SupervisorError("CHILD_CMD_OVERRIDE_FORBIDDEN_IN_PRODUCTION")

    py_runtime = _resolve_python_bin(python_bin)
    cfg_p = Path(config_path).resolve()
    man_p = Path(execution_manifest_path).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    sup_p = Path(supervisor_dir).resolve() if supervisor_dir is not None else (out_p / "supervisor")
    sup_p.mkdir(parents=True, exist_ok=True)

    preflight_path = sup_p / f"t053_v2_preflight_attempt_{int(attempt_index)}.json"
    preflight_res = run_operational_preflight(
        config_path=cfg_p,
        adapter_dir=adapter_dir,
        splits_dir=splits_dir,
        exclusion_manifest=exclusion_manifest,
        rem215_manifest=rem215_manifest,
        out_dir=out_p,
        execution_manifest_path=man_p,
        python_bin=py_runtime,
        hardware_profile=str(hardware_profile),
        gpu_index=gpu_index,
        offline_preflight_only=False,
        allow_synthetic_dim=bool(allow_synthetic_dim),
        allow_custom_config_for_test=bool(allow_custom_config_for_test),
        nvidia_smi_probe=nvidia_smi_probe,
        probe_token=probe_token,
        out_json_path=preflight_path,
        checkpoint_storage_budget_mib=float(checkpoint_storage_budget_mib),
        wall_timeout_sec=float(wall_timeout_sec),
    )
    if not preflight_res.get("ready_for_live_launch"):
        raise T053V2SupervisorError("PREFLIGHT_NOT_READY_FOR_LIVE_LAUNCH")

    raw_cfg = t044.strict_json_loads(cfg_p.read_bytes())
    cfg = t053.validate_t053_v2_config(raw_cfg, allow_synthetic_dim=bool(allow_synthetic_dim))
    man_doc = t044.strict_json_loads(man_p.read_bytes())
    nonce = str(man_doc["nonce"]).strip()
    manifest_sha = _sha256_file(man_p)
    config_sha = str(preflight_res["config_sha256"])

    policy = build_v2_supervisor_policy(
        hardware_profile=str(hardware_profile),
        gpu_index=gpu_index,
        wall_timeout_sec=float(wall_timeout_sec),
        poll_interval_sec=float(poll_interval_sec),
        max_observation_gap_sec=float(max_observation_gap_sec),
        checkpoint_storage_budget_mib=float(checkpoint_storage_budget_mib),
    )

    launch_ledger = T053V2LaunchAccountingLedger(
        Path(launch_ledger_path).resolve(),
        max_global_launches=int(policy["max_global_launches"]),
    )
    launch_index = launch_ledger.reserve_launch(
        nonce=nonce,
        attempt_index=int(attempt_index),
        resume_policy=str(resume_policy),
        config_sha256=config_sha,
        manifest_sha256=manifest_sha,
    )

    gate_res = t044_sup.wait_for_launch_gate(
        policy,
        nvidia_smi_probe=nvidia_smi_probe,
        probe_token=probe_token,
    )
    launch_snap = gate_res["launch_snapshot"]
    launch_used_mib = float(launch_snap["memory_used_mib"])

    runner_path = SCRIPT_DIR / "stc_stage_a_t053_full_trainer_runner_v2.py"
    # CUDA_VISIBLE_DEVICES isolates policy["gpu_index"] as ordinal cuda:0 inside the child process.
    target_device = str(device) if device else ("cpu" if allow_synthetic_dim else "cuda:0")
    if child_cmd_override is not None:
        cmd = [str(x) for x in child_cmd_override]
    else:
        cmd = [
            py_runtime,
            "-B",
            str(runner_path),
            "run-full-train",
            "--config",
            str(cfg_p),
            "--execution-manifest",
            str(man_p),
            "--adapter-dir",
            str(Path(adapter_dir).resolve()),
            "--splits-dir",
            str(Path(splits_dir).resolve()),
            "--exclusion-manifest",
            str(Path(exclusion_manifest).resolve()),
            "--rem215-manifest",
            str(Path(rem215_manifest).resolve()),
            "--out-dir",
            str(out_p),
            "--nonce-ledger",
            str(Path(nonce_ledger_path).resolve()),
            "--device",
            target_device,
            "--resume-policy",
            str(resume_policy),
            "--attempt-index",
            str(int(attempt_index)),
        ]
        if max_stage2_steps_this_attempt is not None:
            cmd.extend(["--max-stage2-steps-this-attempt", str(int(max_stage2_steps_this_attempt))])
        if allow_synthetic_dim:
            cmd.append("--allow-synthetic-dim")

    telemetry_path = sup_p / f"t053_v2_supervisor_telemetry_launch_{launch_index}.jsonl"
    heartbeat_path = sup_p / "t053_v2_supervisor_heartbeat.json"
    child_log_path = sup_p / f"t053_v2_child_launch_{launch_index}.log"
    pruning_receipt_path = sup_p / "t053_v2_checkpoint_pruning_receipt.jsonl"
    receipt_path = sup_p / f"t053_v2_supervisor_receipt_launch_{launch_index}.json"

    final_step = int(cfg.stage1_updates) + int(cfg.stage2_updates)
    budget_bytes = int(float(policy["checkpoint_storage_budget_mib"]) * 1024 * 1024)

    child_env = dict(os.environ)
    child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    child_env["CUDA_VISIBLE_DEVICES"] = str(int(policy["gpu_index"]))
    child_env["PYTHONUNBUFFERED"] = "1"

    t0 = time.monotonic()
    last_good_obs_mono = t0
    samples = 0
    warn_events: list[dict[str, Any]] = []
    peak_gpu_temp_c = float(launch_snap["temperature_gpu_c"])
    launch_hbm = launch_snap.get("temperature_memory_c")
    peak_hbm_temp_c: float | None = float(launch_hbm) if launch_hbm is not None else None
    min_free_vram_mib = float(launch_snap["memory_free_mib"])
    peak_used_vram_mib = float(launch_snap["memory_used_mib"])
    peak_delta_used_vram_mib = 0.0
    max_observed_gap_sec = 0.0
    peak_ckpt_bytes = 0
    total_pruned_files = 0
    paused_for_cooldown = False
    cooldown_pause_started_mono: float | None = None
    cooldown_pause_count = 0
    cooldown_paused_total_sec = 0.0
    cooldown_events: list[dict[str, Any]] = []
    pause_temp_c = policy.get("cooldown_pause_temp_ge_c")
    resume_temp_c = policy.get("cooldown_resume_temp_le_c")
    abort_reason: str | None = None
    kill_signal: str | None = None
    child_rc: int | None = None
    proc: subprocess.Popen[Any] | None = None

    def _finalize_cooldown_stats() -> float | None:
        nonlocal paused_for_cooldown, cooldown_pause_started_mono, cooldown_paused_total_sec
        dur: float | None = None
        if cooldown_pause_started_mono is not None:
            dur = max(0.0, time.monotonic() - cooldown_pause_started_mono)
            cooldown_paused_total_sec += dur
            cooldown_pause_started_mono = None
        paused_for_cooldown = False
        return dur

    def _terminate_proc_safely(p: subprocess.Popen[Any]) -> str:
        if paused_for_cooldown:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGCONT)
            except OSError:
                try:
                    p.send_signal(signal.SIGCONT)
                except OSError:
                    pass
            _finalize_cooldown_stats()
        return t044_sup.terminate_process_group(p)

    def _record_snap(snap: dict[str, Any], event_type: str) -> None:
        nonlocal peak_gpu_temp_c, peak_hbm_temp_c, min_free_vram_mib, peak_used_vram_mib, peak_delta_used_vram_mib, samples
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
        peak_delta_used_vram_mib = max(peak_delta_used_vram_mib, max(0.0, used_mib - launch_used_mib))
        t044.append_jsonl_durable(
            telemetry_path,
            {
                "schema": SUPERVISOR_V2_SCHEMA,
                "launch_index": launch_index,
                "event": event_type,
                "elapsed_sec": round(float(time.monotonic() - t0), 4),
                "snapshot": snap,
            },
        )

    _record_snap(launch_snap, "launch_gate")
    launch_ledger.update_status(launch_index, status="RUNNING", reason="CHILD_SPAWNING")

    try:
        with child_log_path.open("wb") as log_fh:
            proc = subprocess.Popen(
                cmd,
                cwd=str(SCRIPT_DIR.parent.parent),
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

                prune_res = prune_superseded_periodic_checkpoints(
                    out_p,
                    final_step=final_step,
                    budget_mib=float(policy["checkpoint_storage_budget_mib"]),
                    pruning_receipt_jsonl_path=pruning_receipt_path,
                )
                total_pruned_files += int(prune_res["pruned_count"])
                cur_ckpt_bytes = int(prune_res["remaining_stats"]["total_bytes"])
                peak_ckpt_bytes = max(peak_ckpt_bytes, cur_ckpt_bytes)

                if rc is not None:
                    _finalize_cooldown_stats()
                    child_rc = int(rc)
                    break

                if elapsed > float(policy["wall_timeout_sec"]):
                    abort_reason = f"WALL_TIMEOUT_ABORT:{elapsed:.2f}>{policy['wall_timeout_sec']:.2f}"
                    kill_signal = _terminate_proc_safely(proc)
                    child_rc = proc.poll()
                    break

                if cur_ckpt_bytes > budget_bytes:
                    abort_reason = f"STORAGE_BUDGET_EXCEEDED_ABORT:{cur_ckpt_bytes}>{budget_bytes}"
                    kill_signal = _terminate_proc_safely(proc)
                    child_rc = proc.poll()
                    break

                try:
                    snap = t044_sup.query_nvidia_smi_snapshot(
                        gpu_index=int(policy["gpu_index"]),
                        nvidia_smi_probe=nvidia_smi_probe,
                        probe_token=probe_token,
                        phase="runtime",
                    )
                    gap = max(0.0, time.monotonic() - last_good_obs_mono)
                    max_observed_gap_sec = max(max_observed_gap_sec, gap)
                    last_good_obs_mono = time.monotonic()

                    if t044.normalize_gpu_uuid(str(snap.get("gpu_uuid", ""))) != policy["expected_gpu_uuid"]:
                        abort_reason = f"GPU_UUID_DRIFT_ABORT:{snap.get('gpu_uuid')}"
                        kill_signal = _terminate_proc_safely(proc)
                        child_rc = proc.poll()
                        break

                    _record_snap(snap, "runtime")
                    t_gpu = float(snap["temperature_gpu_c"])
                    t_mem = snap.get("temperature_memory_c")
                    free_mib = float(snap["memory_free_mib"])
                    delta_used_mib = max(0.0, float(snap["memory_used_mib"]) - launch_used_mib)
                    task_vram_probe = float(snap.get("task_vram_mib", delta_used_mib))

                    if t_gpu >= float(policy["abort_temp_ge_c"]):
                        abort_reason = f"GPU_THERMAL_ABORT:{t_gpu:.2f}>={policy['abort_temp_ge_c']:.2f}"
                        kill_signal = _terminate_proc_safely(proc)
                        child_rc = proc.poll()
                        break
                    if t_mem is not None and float(t_mem) >= float(policy["hbm_abort_temp_ge_c"]):
                        abort_reason = f"HBM_THERMAL_ABORT:{float(t_mem):.2f}>={policy['hbm_abort_temp_ge_c']:.2f}"
                        kill_signal = _terminate_proc_safely(proc)
                        child_rc = proc.poll()
                        break
                    if free_mib < float(policy["owner_headroom_mib"]):
                        abort_reason = f"VRAM_HEADROOM_ABORT:{free_mib:.1f}<{policy['owner_headroom_mib']:.1f}"
                        kill_signal = _terminate_proc_safely(proc)
                        child_rc = proc.poll()
                        break
                    if task_vram_probe > float(policy["task_vram_ceiling_mib"]):
                        abort_reason = f"TASK_VRAM_CEILING_ABORT:{task_vram_probe:.1f}>{policy['task_vram_ceiling_mib']:.1f}"
                        kill_signal = _terminate_proc_safely(proc)
                        child_rc = proc.poll()
                        break
                    if t_gpu >= float(policy["warn_temp_ge_c"]):
                        warn_events.append({"ts_utc": snap["ts_utc"], "elapsed_sec": round(elapsed, 3), "temperature_gpu_c": t_gpu})

                    if pause_temp_c is not None and resume_temp_c is not None:
                        if (not paused_for_cooldown) and t_gpu >= float(pause_temp_c):
                            try:
                                os.killpg(os.getpgid(proc.pid), signal.SIGSTOP)
                                paused_for_cooldown = True
                                cooldown_pause_started_mono = time.monotonic()
                                cooldown_pause_count += 1
                                pause_evt = {
                                    "event": "thermal_cooldown_pause",
                                    "ts_utc": snap["ts_utc"],
                                    "elapsed_sec": round(elapsed, 3),
                                    "temperature_gpu_c": t_gpu,
                                    "cooldown_pause_count": cooldown_pause_count,
                                }
                                cooldown_events.append(pause_evt)
                                telemetry_fh.write(json.dumps(pause_evt, ensure_ascii=True, sort_keys=True) + "\n")
                                telemetry_fh.flush()
                            except OSError:
                                pass
                        elif paused_for_cooldown and t_gpu <= float(resume_temp_c):
                            dur = _finalize_cooldown_stats()
                            try:
                                os.killpg(os.getpgid(proc.pid), signal.SIGCONT)
                            except OSError:
                                pass
                            resume_evt = {
                                "event": "thermal_cooldown_resume",
                                "ts_utc": snap["ts_utc"],
                                "elapsed_sec": round(elapsed, 3),
                                "temperature_gpu_c": t_gpu,
                                "pause_duration_sec": round(float(dur or 0.0), 3),
                                "cooldown_pause_count": cooldown_pause_count,
                            }
                            cooldown_events.append(resume_evt)
                            telemetry_fh.write(json.dumps(resume_evt, ensure_ascii=True, sort_keys=True) + "\n")
                            telemetry_fh.flush()

                    active_pause_sec = (
                        max(0.0, time.monotonic() - cooldown_pause_started_mono)
                        if cooldown_pause_started_mono is not None
                        else 0.0
                    )
                    t044.atomic_write_json(
                        heartbeat_path,
                        t044.sanitize_host_text_or_obj(
                            {
                                "schema": SUPERVISOR_V2_SCHEMA,
                                "launch_index": launch_index,
                                "ts_utc": utc_now_iso(),
                                "elapsed_sec": round(elapsed, 3),
                                "samples": samples,
                                "latest_gpu_temp_c": t_gpu,
                                "peak_gpu_temp_c": peak_gpu_temp_c,
                                "min_free_vram_mib": min_free_vram_mib,
                                "cur_ckpt_mib": round(cur_ckpt_bytes / (1024.0 * 1024.0), 4),
                                "warn_count": len(warn_events),
                                "paused_for_cooldown": bool(paused_for_cooldown),
                                "cooldown_pause_count": int(cooldown_pause_count),
                                "cooldown_paused_total_sec": round(cooldown_paused_total_sec + active_pause_sec, 3),
                            }
                        ),
                    )
                except Exception as exc:
                    gap = time.monotonic() - last_good_obs_mono
                    max_observed_gap_sec = max(max_observed_gap_sec, gap)
                    if gap > float(policy["max_observation_gap_sec"]):
                        abort_reason = f"TELEMETRY_BLACKOUT_ABORT:{gap:.2f}>{policy['max_observation_gap_sec']:.2f}:{exc}"
                        kill_signal = _terminate_proc_safely(proc)
                        child_rc = proc.poll()
                        break

                time.sleep(float(policy["poll_interval_sec"]))

            if child_rc is None and proc is not None:
                child_rc = proc.wait(timeout=2.0)
    except BaseException as exc:
        if proc is not None and proc.poll() is None:
            kill_signal = _terminate_proc_safely(proc)
        _finalize_cooldown_stats()
        if abort_reason is None:
            abort_reason = f"SUPERVISOR_EXCEPTION:{type(exc).__name__}:{exc}"
        _finalize_v2_nonce_ledger_if_reserved(
            Path(nonce_ledger_path).resolve(),
            nonce=nonce,
            status="ABORTED",
            reason=str(abort_reason),
            attempt_index=int(attempt_index),
        )
        launch_ledger.update_status(launch_index, status="ABORTED", reason=str(abort_reason))
        raise
    finally:
        t044_sup._safe_close_proc_handles(proc)

    final_prune = prune_superseded_periodic_checkpoints(
        out_p,
        final_step=final_step,
        budget_mib=float(policy["checkpoint_storage_budget_mib"]),
        pruning_receipt_jsonl_path=pruning_receipt_path,
    )
    total_pruned_files += int(final_prune["pruned_count"])
    final_ckpt_bytes = int(final_prune["remaining_stats"]["total_bytes"])
    peak_ckpt_bytes = max(peak_ckpt_bytes, final_ckpt_bytes)

    run_summary_path = out_p / "t053_v2_run_summary.json"
    run_status = ""
    if run_summary_path.is_file():
        try:
            run_status = str(t044.strict_json_loads(run_summary_path.read_bytes()).get("status", ""))
        except Exception:
            run_status = ""

    if abort_reason is not None:
        sup_status = "ABORTED"
        nonce_cleanup = _finalize_v2_nonce_ledger_if_reserved(
            Path(nonce_ledger_path).resolve(),
            nonce=nonce,
            status="ABORTED",
            reason=str(abort_reason),
            attempt_index=int(attempt_index),
        )
        launch_ledger.update_status(launch_index, status="ABORTED", reason=str(abort_reason))
    elif child_rc == 0 and run_status == "COMPLETED":
        sup_status = "COMPLETED"
        nonce_cleanup = {"updated": False, "observed_status": "COMPLETED"}
        launch_ledger.update_status(launch_index, status="COMPLETED", reason="RUN_FULL_TRAIN_COMPLETED")
    elif child_rc == 0 and run_status == "PARTIAL_CHECKPOINT_SAVED":
        sup_status = "PARTIAL_PAUSED"
        nonce_cleanup = {"updated": False, "observed_status": "PARTIAL_PAUSED"}
        launch_ledger.update_status(launch_index, status="PARTIAL_PAUSED", reason="CONTROLLED_PARTIAL_PAUSE")
    else:
        sup_status = "ABORTED"
        reason_f = f"CHILD_EXIT_NONZERO_OR_MISSING_SUMMARY:rc={child_rc}:run_status={run_status}"
        nonce_cleanup = _finalize_v2_nonce_ledger_if_reserved(
            Path(nonce_ledger_path).resolve(),
            nonce=nonce,
            status="ABORTED",
            reason=reason_f,
            attempt_index=int(attempt_index),
        )
        launch_ledger.update_status(launch_index, status="ABORTED", reason=reason_f)
        abort_reason = reason_f

    endpoint_check = (
        verify_preserved_endpoints(
            out_p,
            seeds=cfg.seeds,
            arm_keys=list(cfg.arms.keys()),
            stage1_updates=cfg.stage1_updates,
            final_step=final_step,
        )
        if sup_status == "COMPLETED"
        else None
    )

    elapsed_total = round(float(time.monotonic() - t0), 4)
    log_tail = (
        t044.sanitize_host_text_or_obj(child_log_path.read_text(encoding="utf-8", errors="replace")[-4000:])
        if child_log_path.is_file()
        else ""
    )
    receipt = {
        "schema": SUPERVISOR_V2_SCHEMA,
        "command": "launch",
        "ts_utc": utc_now_iso(),
        "launch_index": int(launch_index),
        "max_global_launches": int(policy["max_global_launches"]),
        "status": sup_status,
        "child_returncode": child_rc,
        "child_run_status": run_status,
        "abort_reason": abort_reason,
        "kill_signal": kill_signal,
        "elapsed_sec": elapsed_total,
        "config_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "nonce_sha256": hashlib.sha256(nonce.encode("utf-8")).hexdigest(),
        "attempt_index": int(attempt_index),
        "resume_policy": str(resume_policy),
        "preflight_receipt_sha256": preflight_res.get("preflight_receipt_sha256"),
        "policy": policy,
        "launch_gate": gate_res,
        "telemetry_summary": {
            "samples": samples,
            "peak_gpu_temp_c": peak_gpu_temp_c,
            "peak_hbm_temp_c": peak_hbm_temp_c,
            "min_free_vram_mib": min_free_vram_mib,
            "peak_used_vram_mib": peak_used_vram_mib,
            "peak_delta_used_vram_mib": round(peak_delta_used_vram_mib, 3),
            "max_observed_gap_sec": round(max_observed_gap_sec, 4),
            "warn_count": len(warn_events),
            "warn_events": warn_events[:20],
            "cooldown_pause_count": int(cooldown_pause_count),
            "cooldown_paused_total_sec": round(cooldown_paused_total_sec, 3),
            "cooldown_events": cooldown_events[:40],
        },
        "storage_accounting": {
            "budget_bytes": budget_bytes,
            "peak_ckpt_bytes": int(peak_ckpt_bytes),
            "peak_ckpt_mib": round(peak_ckpt_bytes / (1024.0 * 1024.0), 4),
            "final_ckpt_bytes": int(final_ckpt_bytes),
            "final_ckpt_mib": round(final_ckpt_bytes / (1024.0 * 1024.0), 4),
            "pruned_payload_events_count": int(total_pruned_files),
            "manifest_count_on_disk": int(final_prune["remaining_stats"]["manifest_count"]),
            "endpoint_preservation": endpoint_check,
        },
        "nonce_ledger_supervisor_cleanup": nonce_cleanup,
        "abrupt_termination_caveat": ABRUPT_TERMINATION_CAVEAT,
        "child_log_tail": log_tail,
    }
    sanitized = t044.sanitize_host_text_or_obj(receipt)
    r_sha, _ = t044.atomic_write_json(receipt_path, sanitized)
    sanitized["receipt_sha256"] = r_sha
    return sanitized


def _cmd_check_policy(args: argparse.Namespace) -> int:
    try:
        policy = build_v2_supervisor_policy(
            hardware_profile=str(args.hardware_profile),
            gpu_index=args.gpu_index,
            wall_timeout_sec=args.wall_timeout_sec,
            poll_interval_sec=args.poll_interval_sec,
            max_observation_gap_sec=args.max_observation_gap_sec,
            checkpoint_storage_budget_mib=args.checkpoint_storage_budget_mib,
        )
    except T053V2SupervisorError as exc:
        err = {"schema": SUPERVISOR_V2_SCHEMA, "command": "check-policy", "status": "BLOCKED", "reason": str(exc)}
        print(json.dumps(t044.sanitize_host_text_or_obj(err), indent=2, sort_keys=True), file=sys.stderr)
        return 3
    out: dict[str, Any] = {
        "schema": SUPERVISOR_V2_SCHEMA,
        "command": "check-policy",
        "policy": policy,
        "pinned_v2_artifact_sha256s": PINNED_V2_ARTIFACTS,
        "pinned_train364_schedule_sha256s": PINNED_TRAIN364_SCHEDULES,
        "torch_imported": "torch" in sys.modules,
        "numpy_imported": "numpy" in sys.modules,
        "clearml_imported": "clearml" in sys.modules,
    }
    if args.probe_gpu:
        snap = t044_sup.query_nvidia_smi_snapshot(gpu_index=int(policy["gpu_index"]), phase="check_policy")
        ok, reasons = t044_sup.evaluate_launch_gate(snap, policy)
        out["live_snapshot"] = snap
        out["launch_gate_ok"] = ok
        out["launch_gate_reasons"] = reasons
    print(json.dumps(t044.sanitize_host_text_or_obj(out), indent=2, sort_keys=True))
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    try:
        res = run_operational_preflight(
            config_path=Path(args.config),
            adapter_dir=Path(args.adapter_dir),
            splits_dir=Path(args.splits_dir),
            exclusion_manifest=Path(args.exclusion_manifest),
            rem215_manifest=Path(args.rem215_manifest),
            out_dir=Path(args.out_dir),
            execution_manifest_path=Path(args.execution_manifest) if args.execution_manifest else None,
            python_bin=args.python_bin or None,
            hardware_profile=str(args.hardware_profile),
            gpu_index=args.gpu_index,
            offline_preflight_only=bool(args.offline_preflight_only),
            out_json_path=Path(args.out_json) if args.out_json else None,
            checkpoint_storage_budget_mib=float(args.checkpoint_storage_budget_mib),
            wall_timeout_sec=float(args.wall_timeout_sec),
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    except T053V2SupervisorError as exc:
        err = {"schema": SUPERVISOR_V2_SCHEMA, "command": "preflight", "status": "BLOCKED", "reason": str(exc)}
        print(json.dumps(t044.sanitize_host_text_or_obj(err), indent=2, sort_keys=True), file=sys.stderr)
        return 3


def _cmd_launch(args: argparse.Namespace) -> int:
    try:
        res = launch_supervised_t053_v2(
            config_path=Path(args.config),
            execution_manifest_path=Path(args.execution_manifest),
            adapter_dir=Path(args.adapter_dir),
            splits_dir=Path(args.splits_dir),
            exclusion_manifest=Path(args.exclusion_manifest),
            rem215_manifest=Path(args.rem215_manifest),
            out_dir=Path(args.out_dir),
            nonce_ledger_path=Path(args.nonce_ledger),
            launch_ledger_path=Path(args.launch_ledger),
            supervisor_dir=Path(args.supervisor_dir) if args.supervisor_dir else None,
            python_bin=args.python_bin or None,
            hardware_profile=str(args.hardware_profile),
            gpu_index=args.gpu_index,
            device=args.device or None,
            resume_policy=str(args.resume_policy),
            attempt_index=int(args.attempt_index),
            max_stage2_steps_this_attempt=args.max_stage2_steps_this_attempt,
            wall_timeout_sec=float(args.wall_timeout_sec),
            poll_interval_sec=float(args.poll_interval_sec),
            max_observation_gap_sec=float(args.max_observation_gap_sec),
            checkpoint_storage_budget_mib=float(args.checkpoint_storage_budget_mib),
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["status"] in {"COMPLETED", "PARTIAL_PAUSED"} else 4
    except T053V2SupervisorError as exc:
        err = {"schema": SUPERVISOR_V2_SCHEMA, "command": "launch", "status": "BLOCKED", "reason": str(exc)}
        print(json.dumps(t044.sanitize_host_text_or_obj(err), indent=2, sort_keys=True), file=sys.stderr)
        return 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="STC-T053 V2 External Operational Preflight & Watchdog Supervisor")
    sub = p.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("check-policy")
    pc.add_argument("--hardware-profile", default=DEFAULT_HARDWARE_PROFILE, choices=tuple(HARDWARE_PROFILES.keys()))
    pc.add_argument("--gpu-index", type=int, default=None)
    pc.add_argument("--wall-timeout-sec", type=float, default=float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["wall_timeout_sec"]))
    pc.add_argument("--poll-interval-sec", type=float, default=float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["thermal_poll_interval_sec"]))
    pc.add_argument("--max-observation-gap-sec", type=float, default=float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["max_observation_gap_sec"]))
    pc.add_argument("--checkpoint-storage-budget-mib", type=float, default=DEFAULT_CHECKPOINT_STORAGE_BUDGET_MIB)
    pc.add_argument("--probe-gpu", action="store_true")

    pp = sub.add_parser("preflight")
    pp.add_argument("--config", required=True)
    pp.add_argument("--adapter-dir", required=True)
    pp.add_argument("--splits-dir", required=True)
    pp.add_argument("--exclusion-manifest", required=True)
    pp.add_argument("--rem215-manifest", required=True)
    pp.add_argument("--out-dir", required=True)
    pp.add_argument("--execution-manifest", default="")
    pp.add_argument("--python-bin", default="")
    pp.add_argument("--hardware-profile", default=DEFAULT_HARDWARE_PROFILE, choices=tuple(HARDWARE_PROFILES.keys()))
    pp.add_argument("--gpu-index", type=int, default=None)
    pp.add_argument("--wall-timeout-sec", type=float, default=float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["wall_timeout_sec"]))
    pp.add_argument("--checkpoint-storage-budget-mib", type=float, default=DEFAULT_CHECKPOINT_STORAGE_BUDGET_MIB)
    pp.add_argument("--offline-preflight-only", action="store_true")
    pp.add_argument("--out-json", default="")

    pl = sub.add_parser("launch")
    pl.add_argument("--config", required=True)
    pl.add_argument("--execution-manifest", required=True)
    pl.add_argument("--adapter-dir", required=True)
    pl.add_argument("--splits-dir", required=True)
    pl.add_argument("--exclusion-manifest", required=True)
    pl.add_argument("--rem215-manifest", required=True)
    pl.add_argument("--out-dir", required=True)
    pl.add_argument("--nonce-ledger", required=True)
    pl.add_argument("--launch-ledger", required=True)
    pl.add_argument("--supervisor-dir", default="")
    pl.add_argument("--python-bin", default="")
    pl.add_argument("--hardware-profile", default=DEFAULT_HARDWARE_PROFILE, choices=tuple(HARDWARE_PROFILES.keys()))
    pl.add_argument("--gpu-index", type=int, default=None)
    pl.add_argument("--device", default="")
    pl.add_argument("--resume-policy", default="FRESH_ONLY", choices=("FRESH_ONLY", "RESUME_ALLOWED"))
    pl.add_argument("--attempt-index", type=int, default=1)
    pl.add_argument("--max-stage2-steps-this-attempt", type=int, default=None)
    pl.add_argument("--wall-timeout-sec", type=float, default=float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["wall_timeout_sec"]))
    pl.add_argument("--poll-interval-sec", type=float, default=float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["thermal_poll_interval_sec"]))
    pl.add_argument("--max-observation-gap-sec", type=float, default=float(t053.APPROVED_HARDWARE_THERMAL_LIMITS["max_observation_gap_sec"]))
    pl.add_argument("--checkpoint-storage-budget-mib", type=float, default=DEFAULT_CHECKPOINT_STORAGE_BUDGET_MIB)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check-policy":
        return _cmd_check_policy(args)
    if args.command == "preflight":
        return _cmd_preflight(args)
    if args.command == "launch":
        return _cmd_launch(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
