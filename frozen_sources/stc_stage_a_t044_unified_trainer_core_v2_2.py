#!/usr/bin/env python3
"""Unified Configuration-Driven SplitterV3 Full Trainer Core v2 (Track A T044 / T034 Completion).

Additive successor module (`stage-a-t044-unified-trainer-core-v2`) implementing the resolved T044 / T034
scientific and engineering contracts without modifying any immutable T032, T033, T038..T043, or Track B files.

Key invariants:
- Zero top-level imports of `torch`, `numpy`, or `clearml`: immutable `stc_stage_a_t032_v3_ladder_core_v1.py`
  (`85a5b454...`) is SHA-verified and loaded lazily only when model/rollout/eval functions execute.
- Preserves official T031 curriculum (`stage1_local_tf`, `stage2_multihorizon_tf`, `stage3_closed_loop`,
  `stage4_optional_isolated`), reusable `V3a/V3b/V3b_state_only/V3c` (`d_model=256`, `FULL1280`), and
  `local_only / anchor_only / local_and_anchor / hybrid` + `synthetic_bptt_only` interfaces.
- Enforces `EXISTING_SERVER_ZONE_POLICY_V1` exact-hash execution manifest + `OneShotNonceLedger` + external
  `SERVER_GPU_THERMAL_PROFILE_V1` supervisor (no new Owner Ed25519 keys).
- Prospectively resolves both scientific guardrails:
  1. `COMMON_FREE_ROLLOUT_EVAL_CONTRACT_V1`: scores BOTH `A0` and `A1` identically via closed-loop free
     rollout on `R1..R6` (`future_gt_injected_into_eval_history = False`), paired with `Persistence` and legal
     iterated `Frozen C3` on `has_prev`, plus real `Hold/C3` practical skill gates on `balanced_eval_v1`.
  2. `STATIC_FALSE_MOTION_CONTROL_V1`: synthetic `static_zero_step_probe` + `static_constant_history_rollout_probe`
     (`K=2/4`) alongside real-corpus zero-GT (`None` when empty) and bottom-decile (`p10`) low-motion strata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import fcntl
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable, Literal, Mapping, Sequence

TRAINER_CORE_SCHEMA = "stage-a-t044-unified-trainer-core-v2_2"
CONFIG_SCHEMA = "stage-a-t044-full-trainer-phase2-config-v2_2"
EXECUTION_MANIFEST_SCHEMA = "stage-a-t044-phase2-execution-manifest-v1"
AUTHORIZATION_POLICY = "EXISTING_SERVER_ZONE_POLICY_V1"
POLICY_V1_READBACK_SHA256 = "1b8ab7577d6182d974287a12b4edc64e656bf3934e610af4ea1b72772b196552"

T044_CHECKPOINT_SCHEMA = "stage-a-t044-checkpoint-v1"
T044_CHECKPOINT_MANIFEST_SCHEMA = "stage-a-t044-checkpoint-manifest-v1"
T044_COMMIT_CHAIN_SCHEMA = "stage-a-t044-commit-chain-v1"
T044_ATTEMPT_RECEIPT_SCHEMA = "stage-a-t044-attempt-receipt-v1"
T044_COMPLETED_ARM_SEED_SCHEMA = "stage-a-t044-completed-arm-seed-v1"
T044_STOP_LOCK_SCHEMA = "stage-a-t044-stop-for-ds-lock-v1"
T044_SUMMARY_SCHEMA = "stage-a-t044-phase2-summary-v1"
T044_NONCE_LEDGER_SCHEMA = "stage-a-t044-nonce-ledger-v1"
T044_READBACK_RECEIPT_SCHEMA = "stage-a-t044-t033-checkpoint-readback-v1"
T044_PHASE0_CUDA_RECEIPT_SCHEMA = "stage-a-t044-phase0-zero-corpus-cuda-preflight-v1"

EXPECTED_T032_CORE_SHA256 = "85a5b45426ab2cd573d6d72ab1c46709f7b66d23a2add6d36b89b19efcbc2653"
EXPECTED_REM215_MANIFEST_SHA256 = "76d5e751d78ff34f3c3b1e1c505de46d2c04010d482939dd9280f10e15be4e85"
EXPECTED_FIT_128_IDS_SHA256 = "d7d13eee586684e5cfe7cbd1fcab4ef769e30196031fd185d5990548f9f15f76"
EXPECTED_PROBE_64_IDS_SHA256 = "8a4ece964f654d88feff455d4ee351525115df94d2216fca900242b5a01c597c"
EXPECTED_RESERVE_23_IDS_SHA256 = "f1e0a971a2d35287d203b579b0b197befe3bbc5f462693782b7fa3c24f3d3d6e"
EXPECTED_REM215_PRIOR_RANK_IDS_SHA256 = "d7e68515653f3fe708bbbba37917312c138c689e83cca3c63126b5482d3cc86e"
EXPECTED_SPLIT_MANIFEST_SHA256 = "b94f5d104353114d08c9b571161a439af158c613562e2fe97c58112e8e215bee"
EXPECTED_TRAIN_EXCLUSION_SHA256 = "1105b57e03bf345489cef7723e0e214496414ce6e535a55b8ed7c53897e71683"
EXPECTED_HEADER_SHA256 = "df19ad7593d1de13ea02273c24738f19efb770f7b33b66161b1c042b282c4584"
EXPECTED_ELIGIBLE_TRAIN_IDS_SHA256 = "3d7f4bb67c0a274f023ae71f682e422aad875e20d8f391645135affc8265f45f"
EXPECTED_EFFECTIVE_TRAIN_PAYLOAD_SHA256 = "ab27b0b07f6c59c4f2fdcd0ee0269850d49d82415ea7dd87b9fc61d84e12e5d2"
EXPECTED_TRAIN_VIDEOS = 192
EXPECTED_PHASE2_SCHEDULE_SHA256_BY_SEED: dict[str, str] = {
    "17": "6ef39ffc4cd4a408e17ff194ebc73a4424f9a96eb88f9dc8672cf27ea55623cf",
    "42": "63ee370aef90293c62bd70bc38fa28b841792f679b132bbafc2e9d7fdaca3e69",
    "101": "6f02b4b26ec0ff3ad7f26ab7659afb93910044b55dad1aba19fbaf3b6f66bcff",
}

EXPECTED_CODE_COMMIT_SHA = "a0eccc9cb15242ec5444f10acb0e8dba7a1c94f6"
EXPECTED_CODE_TREE_SHA = "9ae52556c219cde1fe182118feee83b795083b2c"
EXPECTED_GPU_UUID = "GPU-9a1051e8-5733-33f8-064f-31285c06ce5e"

PROBE64_ROLE = "MODEL_SELECTION_SET_NOT_FINAL_HELDOUT_EVIDENCE"
LADDER_EFFECT_INTERPRETATION = "PACKAGE_EFFECT_NOT_ISOLATED_CAUSAL_COMPONENT_EFFECT"
CANONICAL_TEMPORAL_SEMANTICS = "HISTORICAL_STORED_FRAME_LABELS_ORDINAL_ONLY_NO_FPS_NO_PHYSICAL_TIME"
COMMON_FREE_ROLLOUT_CONTRACT_ID = "COMMON_FREE_ROLLOUT_EVAL_CONTRACT_V1"
STATIC_FALSE_MOTION_CONTRACT_ID = "STATIC_FALSE_MOTION_CONTROL_V1"
PHYSICAL_ACCOUNTING_CAVEAT = (
    "Abrupt process termination between `optimizer.step()` and durable telemetry "
    "may leave an unobserved physical update. Do not claim unconditional exact physical accounting."
)

OFFICIAL_STAGE_IDS = (
    "stage1_local_tf",
    "stage2_multihorizon_tf",
    "stage3_closed_loop",
    "stage4_optional_isolated",
)
WORK_PACKAGE_MODES = (
    "wp_anchor_supervision",
    "wp_hybrid_fusion",
)
ARM_POLICY_MODES = (
    "stage1_tf",
    "stage2_tf",
    "a0_matched_stage2_cont",
    "a1_stage3_detached_closed_loop",
    "synthetic_bptt_only",
)
PHASE2_ARMS = (
    "arm_a0_v3b_stage2_cont",
    "arm_a1_v3b_stage3_closed_loop",
)
CANONICAL_SEEDS = (17, 42, 101)
VALID_LEDGER_STAGES = ("phase2_t044", "synthetic_ledger_test")
NONCE_RE = re.compile(r"^[A-Za-z0-9_.:-]{8,96}$")

RESOLVED_PHASE2_GUARDRAILS_V2: dict[str, Any] = {
    "status": "RESOLVED_PREREGISTERED_PROSPECTIVE_V2",
    "common_free_rollout_contract": COMMON_FREE_ROLLOUT_CONTRACT_ID,
    "static_false_motion_contract": STATIC_FALSE_MOTION_CONTRACT_ID,
    "primary_metric": "probe64_rollout_r1_r6_final_endpoint_full1280_sl1_beta_0_05",
    "primary_ci95_upper_bound": 0.0,
    "require_all_seed_signs_favorable": True,
    "proposed_material_abs_delta_threshold": -0.0010,
    "proposed_material_rel_gain_threshold": 0.0030,
    "local_balanced_eval_v1_max_regression": 0.0015,
    "near_horizon_max_regression": 0.0010,
    "static_zero_step_norm_max_increase": 0.0100,
    "static_rollout_k4_norm_max_increase": 0.0150,
    "static_rollout_k4_sl1_max_increase": 0.0020,
    "low_motion_p10_sl1_max_regression": 0.0020,
    "nan_inf_count_max": 0,
    "practical_local_rel_threshold_vs_hold": 0.05,
    "practical_rollout_rel_threshold_vs_persistence": 0.05,
}

# Verified immutable T033 V3b u1024 checkpoint bindings (seeds 17, 42, 101).
T033_V3B_U1024_EXPECTED_REFS: dict[str, dict[str, Any]] = {
    "17": {
        "arm_key": "arm_v3b_traj_context",
        "step": 1024,
        "checkpoint_rel_dir": "checkpoints/arm_v3b_traj_context/seed_17/u1024_a001",
        "checkpoint_manifest_sha256": "7c1cdec5f68de73c5a0d9940018cab06a9b39014f670854a2b06cf689f63e609",
        "model_state_sha256": "ca6ac5f38a4e29b13999be1aa0dc478a2f27f5a81feda08dcaf05a35a6529385",
        "adamw_state_sha256": "fcfdf992c7e5f112de70a62848f720499c064fc2634222497832683178e83a42",
        "rng_and_schedule_sha256": "2ff9220a4ea5d6f10a0ac61440953dd9d6f16d84dec4ba3bf05bd6a3f41ee586",
        "schedule_sha256": "216c7f76958e60f92e7e55b134f51a624f841bc8e58ad4267b6def3e12e0a096",
    },
    "42": {
        "arm_key": "arm_v3b_traj_context",
        "step": 1024,
        "checkpoint_rel_dir": "checkpoints/arm_v3b_traj_context/seed_42/u1024_a001",
        "checkpoint_manifest_sha256": "706c42515ba80b9c3ef37b530e8ef58cae3915ba4381915d4c1af3aaf2a19fda",
        "model_state_sha256": "8dd0d5f924dc3d6123bb7f09a6b1abe6e0ec665f681e26830fa022fca8f4478e",
        "adamw_state_sha256": "ec4c25423f840f48d0379c2f8bf7b8f02bcedd90eeb79ec5772dec008c6a2fef",
        "rng_and_schedule_sha256": "3acfffd4229af0be963d43b783ed516dfeb5a88e37b7b4ee5feb9c883fbe7394",
        "schedule_sha256": "35021e5af1a299793d27b44888ce37bfc6db4c0f74ece47f481a8dd69316c7b4",
    },
    "101": {
        "arm_key": "arm_v3b_traj_context",
        "step": 1024,
        "checkpoint_rel_dir": "checkpoints/arm_v3b_traj_context/seed_101/u1024_a001",
        "checkpoint_manifest_sha256": "41ca38b9b674fca6f07bffb2902aa05392630577fd5c71cb07a976e26e11b797",
        "model_state_sha256": "8d62c05d1ea2754fa202e797a07487720c47f569aada43e842b2587bf8684dfa",
        "adamw_state_sha256": "7af4a8b621a5c37c8b3ee12d2842257bbba37616f39122d156fa40028f4dd4b6",
        "rng_and_schedule_sha256": "cd8166d440303f309a5585b30b74e83bdb125df5f894934566bbf4e37d12f0b1",
        "schedule_sha256": "42ca8b3e161ec54625483aaf4ca2f5a080ca185aac584136cf8ee04b2fc8bc9e",
    },
}


class T044Error(RuntimeError):
    """Base error for T044 unified trainer failures."""


class T044ConfigError(T044Error):
    """Raised when config schema, SHA pins, or curriculum constraints fail."""


class T044ProtectedSplitError(T044Error):
    """Raised on any attempted access outside Fit128/Probe64 or inside sealed sets."""


class T044CheckpointError(T044Error):
    """Raised on missing, corrupt, path-escaped, or mismatched checkpoints."""


class T044NonFiniteError(T044Error):
    """Raised immediately when NaN or Inf values appear in tensors or metrics."""


class T044ExecutionAuthError(T044Error):
    """Raised when Policy V1 execution manifest or nonce custody validation fails."""


_CORE_V1_CACHE: Any | None = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    if p.is_symlink():
        raise T044ExecutionAuthError(f"Symlink forbidden for verified artifact: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def atomic_write_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_bytes(data)


def atomic_write_json(path: Path, obj: Any) -> tuple[str, bytes]:
    raw = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    return atomic_write_bytes(path, raw), raw


def append_jsonl_durable(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def sanitize_host_text_or_obj(obj: Any) -> Any:
    """Recursively redact local host usernames, IPs, and paths for Cloud Drive artifacts."""
    if isinstance(obj, str):
        s = obj
        srv_prefix = "/" + "srv/"
        home_prefix = "/" + "home/"
        s = re.sub(re.escape(srv_prefix) + r"[^\s\"']+?/splitter-time-consistent/\.con" + r"trol", "<CONTROL_ROOT>", s)
        s = re.sub(re.escape(srv_prefix) + r"[^\s\"']+?/splitter-time-consistent", "<WORKSPACE_ROOT>", s)
        s = re.sub(re.escape(srv_prefix) + r"[^\s\"']+", "<SRV_PATH>", s)
        s = re.sub(re.escape(home_prefix) + r"[^/\s\"']+/splitter-time-consistent", "<WORK_ROOT>", s)
        s = re.sub(re.escape(home_prefix) + r"[^/\s\"']+/\.stc_owner_trust", "<TRUST_DIR>", s)
        s = re.sub(re.escape(home_prefix) + r"[^/\s\"']+", "<USER_HOME>", s)
        s = re.sub(r"\b(?:10|172\.(?:1[6-9]|2[0-9]|3[01])|192\.168)\.[0-9]{1,3}\.[0-9]{1,3}\b", "<INTERNAL_IP>", s)
        s = re.sub(r"\b[a-zA-Z0-9._-]+@<INTERNAL_IP>", "<HOST_USER>@<INTERNAL_IP>", s)
        s = re.sub(r"\bgpu-[a-z0-9-]+-[0-9]+\b", "<GPU_HOST>", s, flags=re.IGNORECASE)
        s = re.sub(r"\bGPUx[0-9]+-[0-9]+\b", "<GPU_HOST>", s)
        return s
    if isinstance(obj, list):
        return [sanitize_host_text_or_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {
            (sanitize_host_text_or_obj(k) if isinstance(k, str) else k): sanitize_host_text_or_obj(v)
            for k, v in obj.items()
        }
    return obj


def strict_json_loads(raw_bytes: bytes | str, *, max_bytes: int = 16 * 1024 * 1024) -> Any:
    """Strictly decode JSON rejecting duplicate keys, non-finite numbers, and oversized payloads."""
    raw = raw_bytes.encode("utf-8") if isinstance(raw_bytes, str) else bytes(raw_bytes)
    if len(raw) > max_bytes:
        raise T044ConfigError(f"JSON payload {len(raw)} B exceeds max_bytes={max_bytes}")

    def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise T044ConfigError(f"Duplicate JSON key: {k!r}")
            out[k] = v
        return out

    def _reject_bad_const(tok: str) -> Any:
        raise T044ConfigError(f"Forbidden non-finite JSON constant: {tok!r}")

    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_dup_keys,
            parse_constant=_reject_bad_const,
        )
    except T044ConfigError:
        raise
    except Exception as exc:
        raise T044ConfigError(f"Malformed strict JSON: {exc}") from exc


def normalize_gpu_uuid(raw_uuid: Any) -> str:
    s = str(raw_uuid).strip().lower()
    if s.startswith("gpu-"):
        return s[4:]
    return s


def _load_t032_core(core_path: str | Path | None = None) -> Any:
    """Lazily load immutable sibling core_v1 after exact SHA-256 verification."""
    global _CORE_V1_CACHE
    if _CORE_V1_CACHE is not None and core_path is None:
        return _CORE_V1_CACHE
    p = Path(core_path) if core_path is not None else (Path(__file__).resolve().parent / "stc_stage_a_t032_v3_ladder_core_v1.py")
    if not p.is_file():
        raise T044ConfigError(f"Missing immutable core_v1 module: {p.name}")
    actual = sha256_file(p)
    if actual != EXPECTED_T032_CORE_SHA256:
        raise T044ConfigError(f"Immutable core_v1 SHA mismatch: got {actual}, expected {EXPECTED_T032_CORE_SHA256}")
    mod_name = "stc_stage_a_t032_v3_ladder_core_v1"
    if mod_name in sys.modules and core_path is None:
        _CORE_V1_CACHE = sys.modules[mod_name]
        return _CORE_V1_CACHE
    spec = importlib.util.spec_from_file_location(mod_name, str(p))
    if spec is None or spec.loader is None:
        raise T044ConfigError("Unable to create module spec for core_v1")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    if core_path is None:
        _CORE_V1_CACHE = mod
    return mod


def _require_exact_int(val: Any, name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if type(val) is not int:
        raise T044ConfigError(f"Field {name} must be exact int, got {type(val).__name__}")
    if minimum is not None and val < minimum:
        raise T044ConfigError(f"Field {name}={val} < minimum {minimum}")
    if maximum is not None and val > maximum:
        raise T044ConfigError(f"Field {name}={val} > maximum {maximum}")
    return val


def _require_finite_float(val: Any, name: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if type(val) not in (int, float) or type(val) is bool:
        raise T044ConfigError(f"Field {name} must be real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise T044ConfigError(f"Field {name} must be finite")
    if minimum is not None and fv < minimum:
        raise T044ConfigError(f"Field {name}={fv} < minimum {minimum}")
    if maximum is not None and fv > maximum:
        raise T044ConfigError(f"Field {name}={fv} > maximum {maximum}")
    return fv


def _require_hex_sha(val: Any, name: str, *, length: int = 64) -> str:
    if type(val) is not str or len(val) != length:
        raise T044ConfigError(f"Field {name} must be {length}-char hex string")
    try:
        int(val, 16)
    except ValueError as exc:
        raise T044ConfigError(f"Field {name} is non-hex") from exc
    if val != val.lower():
        raise T044ConfigError(f"Field {name} must be lowercase hex")
    return val


class OneShotNonceLedger:
    """Crash-safe atomic nonce ledger (`RESERVED -> COMPLETED | ABORTED`) under flock."""

    def __init__(self, ledger_path: Path, *, stage: str = "phase2_t044") -> None:
        if stage not in VALID_LEDGER_STAGES:
            raise T044ExecutionAuthError(f"Invalid ledger stage: {stage!r}")
        self.ledger_path = Path(ledger_path)
        self.stage = stage
        self.lock_path = self.ledger_path.with_suffix(".lock")

    def _entry_key(self, nonce: str) -> str:
        return f"{self.stage}:{nonce}"

    def _with_lock(self, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                if self.ledger_path.exists():
                    data = strict_json_loads(self.ledger_path.read_bytes())
                else:
                    data = {"schema": T044_NONCE_LEDGER_SCHEMA, "stage": self.stage, "entries": {}}
                if data.get("stage") != self.stage:
                    raise T044ExecutionAuthError(
                        f"Ledger stage mismatch: file={data.get('stage')!r} != expected={self.stage!r}"
                    )
                updated = fn(data)
                atomic_write_json(self.ledger_path, updated)
                return updated
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def reserve(
        self,
        nonce: str,
        *,
        manifest_sha256: str,
        attempt_index: int = 1,
        resume_policy: str = "FRESH_ONLY",
    ) -> dict[str, Any]:
        if not NONCE_RE.match(str(nonce)):
            raise T044ExecutionAuthError(f"Invalid nonce format: {nonce!r}")
        _require_hex_sha(manifest_sha256, "manifest_sha256")
        key = self._entry_key(nonce)

        def _op(data: dict[str, Any]) -> dict[str, Any]:
            entries = data.setdefault("entries", {})
            if key in entries:
                raise T044ExecutionAuthError(f"ONE_SHOT_NONCE_ALREADY_CONSUMED: {key} ({entries[key]['status']})")
            entries[key] = {
                "stage": self.stage,
                "nonce": str(nonce),
                "manifest_sha256": manifest_sha256,
                "attempt_index": int(attempt_index),
                "resume_policy": str(resume_policy),
                "status": "RESERVED",
                "reserved_at_epoch": time.time(),
            }
            return data

        return self._with_lock(_op)["entries"][key]

    def finalize(
        self,
        nonce: str,
        *,
        status: Literal["COMPLETED", "ABORTED"],
        reason: str,
        counters: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if status not in ("COMPLETED", "ABORTED"):
            raise T044ExecutionAuthError(f"Invalid final ledger status: {status!r}")
        key = self._entry_key(nonce)

        def _op(data: dict[str, Any]) -> dict[str, Any]:
            entries = data.setdefault("entries", {})
            if key not in entries:
                raise T044ExecutionAuthError(f"Cannot finalize unreserved nonce: {key}")
            if entries[key]["status"] != "RESERVED":
                raise T044ExecutionAuthError(f"Nonce {key} already finalized as {entries[key]['status']}")
            entries[key]["status"] = status
            entries[key]["finalized_at_epoch"] = time.time()
            entries[key]["reason"] = str(reason)
            if counters is not None:
                entries[key]["counters"] = dict(counters)
            return data

        return self._with_lock(_op)["entries"][key]

    def snapshot(self) -> dict[str, Any]:
        if not self.ledger_path.exists():
            return {"schema": T044_NONCE_LEDGER_SCHEMA, "stage": self.stage, "entries": {}}
        return dict(strict_json_loads(self.ledger_path.read_bytes()))


@dataclass
class UnifiedTrainerConfig:
    """Validated T044 unified trainer configuration (supports T031 stages + Phase II matched study)."""

    schema: str
    execution_mode: Literal["phase2_matched_continuation", "synthetic_unit_test"]
    authorization_policy: str
    arch_variants_supported: tuple[str, ...]
    active_arch_variant: str
    d_model: int
    arms: tuple[str, ...]
    seeds: tuple[int, ...]
    continuation_updates_per_arm_seed: int
    max_updates_total: int
    batch_size: int
    history_cap: int
    huber_beta: float
    head_mode: str
    anchor_param: str
    closed_loop_mode: str
    proposed_stage3_lr: float
    proposed_stage3_min_lr: float
    proposed_stage3_warmup: int
    weight_decay: float
    clip_grad_norm: float
    eval_steps: tuple[int, ...]
    primary_eval_step: int
    checkpoint_interval_updates: int
    max_attempts: int
    max_physical_replay_updates_total: int
    rem215_manifest_sha256: str
    core_v1_sha256: str
    t044_core_sha256: str
    t044_runner_sha256: str
    t044_supervisor_sha256: str
    status: str
    release_created: bool
    raw: dict[str, Any] = field(repr=False)


EXPECTED_T044_CONFIG_TOP_KEYS = frozenset(
    {
        "schema",
        "trainer_core_schema",
        "ds_action",
        "ds_ref",
        "execution_mode",
        "status",
        "release_created",
        "authorization_policy",
        "policy_v1_readback_sha256",
        "common_free_rollout_contract",
        "static_false_motion_contract",
        "probe64_role",
        "ladder_effect_interpretation",
        "temporal_axis_semantics",
        "physical_accounting_caveat",
        "official_stage_ids",
        "work_package_modes",
        "arch_variants_supported",
        "active_arch_variant",
        "d_model",
        "arms",
        "seeds",
        "starting_checkpoint_step",
        "continuation_updates_per_arm_seed",
        "replay_updates_per_arm_seed",
        "sequence_updates_per_arm_seed",
        "sequence_k_values",
        "sequence_k_updates_each",
        "batch_size",
        "history_cap",
        "max_updates_total",
        "expected_supervised_transitions_per_arm_seed",
        "eval_steps",
        "primary_eval_step",
        "rollout_eval_k_values",
        "fit_count",
        "probe_count",
        "reserve_count",
        "reserve23_sealed",
        "dev_sealed",
        "heldout_sealed",
        "expected_train_keys_opened",
        "expected_train_bytes_read",
        "head_mode",
        "anchor_param",
        "closed_loop_mode",
        "real_anchor_or_hybrid_or_bptt_forbidden",
        "optimizer",
        "precision_policy",
        "huber_beta",
        "weight_decay",
        "betas",
        "eps",
        "amsgrad",
        "adamw_capturable",
        "adamw_fused",
        "clip_grad_norm",
        "stage_boundary_reset_step",
        "proposed_stage3_lr",
        "proposed_stage3_min_lr",
        "proposed_stage3_warmup",
        "resolved_guardrails",
        "checkpoint_interval_updates",
        "max_attempts",
        "max_physical_replay_updates_total",
        "wall_timeout_sec",
        "device",
        "expected_gpu_uuid",
        "thermal_profile_id",
        "gpu_admission_profile_id",
        "gpu_temp_start_max_c",
        "gpu_temp_warning_c",
        "gpu_temp_watchdog_max_c",
        "gpu_temp_policy_abort_c",
        "gpu_mem_temp_watchdog_max_c",
        "thermal_poll_interval_sec",
        "max_observation_gap_sec",
        "min_free_vram_mib",
        "shared_gpu_vram_headroom_mib",
        "task_peak_vram_budget_mib",
        "expected_python_major_minor",
        "expected_torch_version",
        "expected_numpy_version",
        "expected_code_commit_sha",
        "expected_code_tree_sha",
        "core_v1_sha256",
        "t044_core_sha256",
        "t044_runner_sha256",
        "t044_supervisor_sha256",
        "rem215_manifest_sha256",
        "split_manifest_sha256",
        "train_exclusion_manifest_sha256",
        "expected_fit_128_ids_sha256",
        "expected_probe_64_ids_sha256",
        "expected_reserve_23_ids_sha256",
        "expected_rem215_prior_rank_ids_sha256",
        "expected_train_videos",
        "expected_phase2_schedule_sha256_by_seed",
        "expected_header_sha256",
        "expected_eligible_train_ids_sha256",
        "expected_effective_train_payload_sha256",
        "rem215_manifest_path",
        "split_manifest_path",
        "split_ids_dir",
        "train_exclusion_manifest_path",
        "corpus_manifest_path",
        "corpus_shard_path",
        "t033_checkpoint_root",
        "output_root",
        "nonce_ledger_path",
        "t033_starting_checkpoints",
        "train387_path_budget",
    }
)


def validate_t044_config(
    raw_cfg: dict[str, Any],
    *,
    allow_synthetic_dim: bool = False,
    script_dir: str | Path | None = None,
    verify_live_script_hashes: bool = True,
) -> UnifiedTrainerConfig:
    """Strictly validate T044 unified trainer v2 config against resolved contracts & Policy V1."""
    if type(raw_cfg) is not dict:
        raise T044ConfigError("Config must be a JSON object")
    missing = EXPECTED_T044_CONFIG_TOP_KEYS - set(raw_cfg.keys())
    extra = set(raw_cfg.keys()) - EXPECTED_T044_CONFIG_TOP_KEYS
    if missing or extra:
        raise T044ConfigError(f"Config key set mismatch: missing={sorted(missing)}, extra={sorted(extra)}")

    if raw_cfg["schema"] != CONFIG_SCHEMA or raw_cfg["trainer_core_schema"] != TRAINER_CORE_SCHEMA:
        raise T044ConfigError("Config/core schema mismatch")
    exec_mode = raw_cfg["execution_mode"]
    if exec_mode not in ("phase2_matched_continuation", "synthetic_unit_test"):
        raise T044ConfigError(f"Unsupported execution_mode: {exec_mode!r}")

    if raw_cfg["authorization_policy"] != AUTHORIZATION_POLICY:
        raise T044ExecutionAuthError(f"Invalid authorization_policy: {raw_cfg['authorization_policy']!r}")
    if raw_cfg["policy_v1_readback_sha256"] != POLICY_V1_READBACK_SHA256:
        raise T044ConfigError("Policy V1 readback SHA mismatch")
    if raw_cfg["common_free_rollout_contract"] != COMMON_FREE_ROLLOUT_CONTRACT_ID:
        raise T044ConfigError("common_free_rollout_contract mismatch")
    if raw_cfg["static_false_motion_contract"] != STATIC_FALSE_MOTION_CONTRACT_ID:
        raise T044ConfigError("static_false_motion_contract mismatch")
    if raw_cfg["probe64_role"] != PROBE64_ROLE:
        raise T044ConfigError("probe64_role must strictly equal MODEL_SELECTION_SET_NOT_FINAL_HELDOUT_EVIDENCE")
    if raw_cfg["ladder_effect_interpretation"] != LADDER_EFFECT_INTERPRETATION:
        raise T044ConfigError("ladder_effect_interpretation mismatch")
    if raw_cfg["temporal_axis_semantics"] != CANONICAL_TEMPORAL_SEMANTICS:
        raise T044ConfigError("temporal_axis_semantics mismatch")
    if raw_cfg["physical_accounting_caveat"] != PHYSICAL_ACCOUNTING_CAVEAT:
        raise T044ConfigError("physical_accounting_caveat must match verbatim DS Caveat #3")

    if tuple(raw_cfg["official_stage_ids"]) != OFFICIAL_STAGE_IDS:
        raise T044ConfigError("official_stage_ids must preserve exact T031 curriculum naming")
    if tuple(raw_cfg["work_package_modes"]) != WORK_PACKAGE_MODES:
        raise T044ConfigError("work_package_modes mismatch")

    d_model = _require_exact_int(raw_cfg["d_model"], "d_model", minimum=16, maximum=1024)
    if not allow_synthetic_dim and d_model != 256:
        raise T044ConfigError(f"Production T044 requires d_model=256, got {d_model}")

    arch_supported = tuple(raw_cfg["arch_variants_supported"])
    if arch_supported != ("v3a", "v3b", "v3b_state_only", "v3c"):
        raise T044ConfigError("arch_variants_supported must preserve V3 architecture ladder")
    active_arch = str(raw_cfg["active_arch_variant"])
    if active_arch not in arch_supported:
        raise T044ConfigError(f"Unsupported active_arch_variant: {active_arch!r}")

    anchor_param = str(raw_cfg["anchor_param"])
    if anchor_param not in ("anchor_direct", "hold_relative"):
        raise T044ConfigError(f"Unsupported anchor_param: {anchor_param!r}")
    head_mode = str(raw_cfg["head_mode"])
    if head_mode not in ("local_only", "anchor_only", "local_and_anchor", "hybrid"):
        raise T044ConfigError(f"Unsupported head_mode: {head_mode!r}")
    closed_loop_mode = str(raw_cfg["closed_loop_mode"])
    if closed_loop_mode not in ("detached", "synthetic_bptt"):
        raise T044ConfigError(f"Unsupported closed_loop_mode: {closed_loop_mode!r}")

    if exec_mode == "phase2_matched_continuation":
        if raw_cfg["status"] != "RELEASE_CANDIDATE_READY_NOT_RUN" or raw_cfg["release_created"] is not False:
            raise T044ConfigError("Phase II release candidate template must keep status='RELEASE_CANDIDATE_READY_NOT_RUN' and release_created=False")
        if raw_cfg["real_anchor_or_hybrid_or_bptt_forbidden"] is not True:
            raise T044ConfigError("real_anchor_or_hybrid_or_bptt_forbidden must be True")
        if head_mode != "local_only" or closed_loop_mode != "detached" or anchor_param != "hold_relative":
            raise T044ConfigError("Real Phase II must pin head_mode='local_only', closed_loop_mode='detached', anchor_param='hold_relative'")
        if active_arch != "v3b":
            raise T044ConfigError("Phase II matched continuation selects provisional V3b")
        if tuple(raw_cfg["arms"]) != PHASE2_ARMS or tuple(raw_cfg["seeds"]) != CANONICAL_SEEDS:
            raise T044ConfigError("Phase II requires exact arms A0/A1 and seeds [17, 42, 101]")
        if _require_exact_int(raw_cfg["fit_count"], "fit_count") != 128 or _require_exact_int(raw_cfg["probe_count"], "probe_count") != 64:
            raise T044ConfigError("Fit128=128 and Probe64=64 required")
        if _require_exact_int(raw_cfg["reserve_count"], "reserve_count") != 23:
            raise T044ConfigError("Reserve23=23 required")
        if raw_cfg["reserve23_sealed"] is not True or raw_cfg["dev_sealed"] is not True or raw_cfg["heldout_sealed"] is not True:
            raise T044ProtectedSplitError("Protected splits must remain sealed=True")
        if _require_exact_int(raw_cfg["expected_train_videos"], "expected_train_videos") != EXPECTED_TRAIN_VIDEOS:
            raise T044ConfigError(f"expected_train_videos must equal {EXPECTED_TRAIN_VIDEOS}")
        if _require_exact_int(raw_cfg["expected_train_keys_opened"], "expected_train_keys_opened") != 768:
            raise T044ConfigError("expected_train_keys_opened must equal 768")
        if _require_exact_int(raw_cfg["expected_train_bytes_read"], "expected_train_bytes_read") != 52641280:
            raise T044ConfigError("expected_train_bytes_read must equal 52641280")
        if _require_exact_int(raw_cfg["checkpoint_interval_updates"], "checkpoint_interval_updates") != 32:
            raise T044ConfigError("Phase II requires canonical checkpoint_interval_updates=32")
        if _require_exact_int(raw_cfg["max_attempts"], "max_attempts") != 2:
            raise T044ConfigError("Phase II requires max_attempts=2")
        if _require_exact_int(raw_cfg["max_physical_replay_updates_total"], "max_physical_replay_updates_total") != 32:
            raise T044ConfigError("Phase II requires max_physical_replay_updates_total=32")

    cont_u = _require_exact_int(raw_cfg["continuation_updates_per_arm_seed"], "continuation_updates_per_arm_seed", minimum=4)
    rep_u = _require_exact_int(raw_cfg["replay_updates_per_arm_seed"], "replay_updates_per_arm_seed", minimum=2)
    seq_u = _require_exact_int(raw_cfg["sequence_updates_per_arm_seed"], "sequence_updates_per_arm_seed", minimum=2)
    if rep_u + seq_u != cont_u or rep_u != seq_u:
        raise T044ConfigError("50/50 optimizer-update allocation required")

    k_vals = [_require_exact_int(x, "sequence_k_values[]", minimum=2) for x in raw_cfg["sequence_k_values"]]
    k_each = _require_exact_int(raw_cfg["sequence_k_updates_each"], "sequence_k_updates_each", minimum=1)
    if k_vals != [2, 4] or k_each * len(k_vals) != seq_u:
        raise T044ConfigError("Sequence stratum must allocate exact equal updates to K=2 and K=4")

    bsz = _require_exact_int(raw_cfg["batch_size"], "batch_size", minimum=1)
    hcap = _require_exact_int(raw_cfg["history_cap"], "history_cap", minimum=6, maximum=32)
    max_tot = _require_exact_int(raw_cfg["max_updates_total"], "max_updates_total", minimum=1)
    exp_tot = len(raw_cfg["arms"]) * len(raw_cfg["seeds"]) * cont_u
    if max_tot != exp_tot or (exec_mode == "phase2_matched_continuation" and max_tot != 3072):
        raise T044ConfigError(f"max_updates_total={max_tot} mismatch against arms*seeds*cont={exp_tot}")
    exp_trans = (rep_u * bsz * 1) + sum(k_each * bsz * k for k in k_vals)
    if _require_exact_int(raw_cfg["expected_supervised_transitions_per_arm_seed"], "expected_supervised_transitions_per_arm_seed") != exp_trans:
        raise T044ConfigError("expected_supervised_transitions_per_arm_seed mismatch")

    roll_k_vals = [_require_exact_int(x, "rollout_eval_k_values[]", minimum=2) for x in raw_cfg["rollout_eval_k_values"]]
    if roll_k_vals != [2, 4]:
        raise T044ConfigError("rollout_eval_k_values must equal [2, 4]")
    start_ckpt_step = _require_exact_int(raw_cfg["starting_checkpoint_step"], "starting_checkpoint_step", minimum=0)
    reset_ckpt_step = _require_exact_int(raw_cfg["stage_boundary_reset_step"], "stage_boundary_reset_step", minimum=0)

    if exec_mode == "phase2_matched_continuation":
        if cont_u != 512 or bsz != 16 or hcap != 16 or exp_trans != 16384:
            raise T044ConfigError("Phase II budget must match 512u, batch=16, history_cap=16, 16,384 transitions")
        if raw_cfg["eval_steps"] != [1024, 1280, 1536] or _require_exact_int(raw_cfg["primary_eval_step"], "primary_eval_step") != 1536:
            raise T044ConfigError("Phase II eval_steps [1024, 1280, 1536] and primary_eval_step=1536 required")
        if start_ckpt_step != 1024 or reset_ckpt_step != 1024:
            raise T044ConfigError("Phase II requires starting_checkpoint_step=1024 and stage_boundary_reset_step=1024")

    if raw_cfg["optimizer"] != "AdamW" or raw_cfg["precision_policy"] != "FP32_STRICT_NO_AMP_NO_TF32":
        raise T044ConfigError("Optimizer/precision policy mismatch")
    if raw_cfg["amsgrad"] is not False or raw_cfg["adamw_capturable"] is not False or raw_cfg["adamw_fused"] is not False:
        raise T044ConfigError("AdamW determinism flags must stay False")

    rg = raw_cfg["resolved_guardrails"]
    if type(rg) is not dict:
        raise T044ConfigError("resolved_guardrails must be an object")
    for k, exp_v in RESOLVED_PHASE2_GUARDRAILS_V2.items():
        if rg.get(k) != exp_v:
            raise T044ConfigError(f"resolved_guardrails[{k!r}] mismatch: got {rg.get(k)!r}, expected {exp_v!r}")

    # Thermal & MLOps checks
    if (
        raw_cfg["thermal_profile_id"] != "SERVER_GPU_THERMAL_PROFILE_V1"
        or raw_cfg["gpu_admission_profile_id"] != "SHARED_SERVER_GPU_MLOPS_V1"
        or _require_exact_int(raw_cfg["gpu_temp_start_max_c"], "gpu_temp_start_max_c") > 80
        or _require_exact_int(raw_cfg["gpu_temp_warning_c"], "gpu_temp_warning_c") > 82
        or _require_exact_int(raw_cfg["gpu_temp_watchdog_max_c"], "gpu_temp_watchdog_max_c") > 83
        or _require_exact_int(raw_cfg["gpu_temp_policy_abort_c"], "gpu_temp_policy_abort_c") > 85
        or _require_exact_int(raw_cfg["gpu_mem_temp_watchdog_max_c"], "gpu_mem_temp_watchdog_max_c") > 85
        or _require_exact_int(raw_cfg["min_free_vram_mib"], "min_free_vram_mib") < 4096
        or _require_exact_int(raw_cfg["shared_gpu_vram_headroom_mib"], "shared_gpu_vram_headroom_mib") < 2560
        or _require_exact_int(raw_cfg["task_peak_vram_budget_mib"], "task_peak_vram_budget_mib") > 1536
        or _require_exact_int(raw_cfg["wall_timeout_sec"], "wall_timeout_sec") > 14400
    ):
        raise T044ConfigError("Thermal or MLOps bounds violate SERVER_GPU_THERMAL_PROFILE_V1 / SHARED_SERVER_GPU_MLOPS_V1")

    core_sha = _require_hex_sha(raw_cfg["core_v1_sha256"], "core_v1_sha256")
    if core_sha != EXPECTED_T032_CORE_SHA256:
        raise T044ConfigError("core_v1_sha256 mismatch")
    t044_core_sha = _require_hex_sha(raw_cfg["t044_core_sha256"], "t044_core_sha256")
    t044_runner_sha = _require_hex_sha(raw_cfg["t044_runner_sha256"], "t044_runner_sha256")
    t044_sup_sha = _require_hex_sha(raw_cfg["t044_supervisor_sha256"], "t044_supervisor_sha256")

    for fld, exp_sha in (
        ("rem215_manifest_sha256", EXPECTED_REM215_MANIFEST_SHA256),
        ("split_manifest_sha256", EXPECTED_SPLIT_MANIFEST_SHA256),
        ("train_exclusion_manifest_sha256", EXPECTED_TRAIN_EXCLUSION_SHA256),
        ("expected_fit_128_ids_sha256", EXPECTED_FIT_128_IDS_SHA256),
        ("expected_probe_64_ids_sha256", EXPECTED_PROBE_64_IDS_SHA256),
        ("expected_reserve_23_ids_sha256", EXPECTED_RESERVE_23_IDS_SHA256),
        ("expected_rem215_prior_rank_ids_sha256", EXPECTED_REM215_PRIOR_RANK_IDS_SHA256),
        ("expected_header_sha256", EXPECTED_HEADER_SHA256),
        ("expected_eligible_train_ids_sha256", EXPECTED_ELIGIBLE_TRAIN_IDS_SHA256),
        ("expected_effective_train_payload_sha256", EXPECTED_EFFECTIVE_TRAIN_PAYLOAD_SHA256),
    ):
        if _require_hex_sha(raw_cfg[fld], fld) != exp_sha:
            raise T044ConfigError(f"{fld} mismatch")

    sched_shas = raw_cfg["expected_phase2_schedule_sha256_by_seed"]
    if type(sched_shas) is not dict or set(sched_shas.keys()) != {str(s) for s in CANONICAL_SEEDS}:
        raise T044ConfigError("expected_phase2_schedule_sha256_by_seed must pin seeds 17, 42, 101")
    for s_str in sorted(sched_shas.keys(), key=lambda x: int(x)):
        s_sha = _require_hex_sha(sched_shas[s_str], f"expected_phase2_schedule_sha256_by_seed[{s_str}]")
        if exec_mode == "phase2_matched_continuation" and s_sha != EXPECTED_PHASE2_SCHEDULE_SHA256_BY_SEED[s_str]:
            raise T044ConfigError(
                f"expected_phase2_schedule_sha256_by_seed[{s_str}] mismatch: "
                f"got {s_sha}, expected {EXPECTED_PHASE2_SCHEDULE_SHA256_BY_SEED[s_str]}"
            )

    if raw_cfg["expected_code_commit_sha"] != EXPECTED_CODE_COMMIT_SHA or raw_cfg["expected_code_tree_sha"] != EXPECTED_CODE_TREE_SHA:
        raise T044ConfigError("expected_code_commit_sha / expected_code_tree_sha mismatch")

    if verify_live_script_hashes:
        base_dir = Path(script_dir) if script_dir is not None else Path(__file__).resolve().parent
        for fname, exp_sha in (
            ("stc_stage_a_t044_unified_trainer_core_v2_2.py", t044_core_sha),
            ("stc_stage_a_t044_full_trainer_runner_v2_2.py", t044_runner_sha),
            ("stc_stage_a_t044_external_thermal_supervisor_v1_2.py", t044_sup_sha),
        ):
            fp = base_dir / fname
            if fp.is_file():
                actual = sha256_file(fp)
                if actual != exp_sha:
                    raise T044ConfigError(f"Live script SHA mismatch for {fname}: cfg={exp_sha}, actual={actual}")

    starts = raw_cfg["t033_starting_checkpoints"]
    if type(starts) is not dict or set(starts.keys()) != {str(s) for s in CANONICAL_SEEDS}:
        raise T044ConfigError("t033_starting_checkpoints must pin seeds 17, 42, 101")
    for s_str, exp_ref in T033_V3B_U1024_EXPECTED_REFS.items():
        got_ref = starts.get(s_str)
        if type(got_ref) is not dict:
            raise T044ConfigError(f"Invalid starting checkpoint pin for seed {s_str}")
        if _require_exact_int(got_ref.get("step"), f"t033_starting_checkpoints[{s_str}].step", minimum=0) != int(exp_ref["step"]):
            raise T044CheckpointError(f"Seed {s_str} T033 u1024 pin mismatch on step")
        for fld in ("arm_key", "checkpoint_rel_dir", "checkpoint_manifest_sha256", "model_state_sha256", "adamw_state_sha256", "rng_and_schedule_sha256", "schedule_sha256"):
            if got_ref.get(fld) != exp_ref[fld]:
                raise T044CheckpointError(f"Seed {s_str} T033 u1024 pin mismatch on {fld}")

    stage3_lr = _require_finite_float(raw_cfg["proposed_stage3_lr"], "proposed_stage3_lr", minimum=1e-7, maximum=1e-1)
    stage3_min_lr = _require_finite_float(raw_cfg["proposed_stage3_min_lr"], "proposed_stage3_min_lr", minimum=0.0, maximum=1e-1)
    if stage3_min_lr > stage3_lr:
        raise T044ConfigError("proposed_stage3_min_lr must not exceed proposed_stage3_lr")

    t387 = raw_cfg["train387_path_budget"]
    if type(t387) is not dict or _require_exact_int(t387.get("eligible_train_videos"), "train387.eligible_train_videos") != 387:
        raise T044ConfigError("train387_path_budget must specify eligible_train_videos=387")

    return UnifiedTrainerConfig(
        schema=str(raw_cfg["schema"]),
        execution_mode=exec_mode,
        authorization_policy=str(raw_cfg["authorization_policy"]),
        arch_variants_supported=arch_supported,
        active_arch_variant=active_arch,
        d_model=d_model,
        arms=tuple(str(a) for a in raw_cfg["arms"]),
        seeds=tuple(int(s) for s in raw_cfg["seeds"]),
        continuation_updates_per_arm_seed=cont_u,
        max_updates_total=max_tot,
        batch_size=bsz,
        history_cap=hcap,
        huber_beta=_require_finite_float(raw_cfg["huber_beta"], "huber_beta", minimum=1e-6, maximum=1.0),
        head_mode=head_mode,
        anchor_param=anchor_param,
        closed_loop_mode=closed_loop_mode,
        proposed_stage3_lr=stage3_lr,
        proposed_stage3_min_lr=stage3_min_lr,
        proposed_stage3_warmup=_require_exact_int(raw_cfg["proposed_stage3_warmup"], "proposed_stage3_warmup", minimum=0),
        weight_decay=_require_finite_float(raw_cfg["weight_decay"], "weight_decay", minimum=0.0, maximum=1.0),
        clip_grad_norm=_require_finite_float(raw_cfg["clip_grad_norm"], "clip_grad_norm", minimum=1e-4, maximum=100.0),
        eval_steps=tuple(int(x) for x in raw_cfg["eval_steps"]),
        primary_eval_step=_require_exact_int(raw_cfg["primary_eval_step"], "primary_eval_step", minimum=1),
        checkpoint_interval_updates=_require_exact_int(raw_cfg["checkpoint_interval_updates"], "checkpoint_interval_updates", minimum=1),
        max_attempts=_require_exact_int(raw_cfg["max_attempts"], "max_attempts", minimum=1, maximum=8),
        max_physical_replay_updates_total=_require_exact_int(raw_cfg["max_physical_replay_updates_total"], "max_physical_replay_updates_total", minimum=0, maximum=128),
        rem215_manifest_sha256=EXPECTED_REM215_MANIFEST_SHA256,
        core_v1_sha256=core_sha,
        t044_core_sha256=t044_core_sha,
        t044_runner_sha256=t044_runner_sha,
        t044_supervisor_sha256=t044_sup_sha,
        status=str(raw_cfg["status"]),
        release_created=bool(raw_cfg["release_created"]),
        raw=dict(raw_cfg),
    )


def verify_t044_execution_manifest(
    manifest_doc: Any,
    *,
    cfg_raw: Mapping[str, Any] | None = None,
    config_sha256: str | None = None,
    script_dir: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed Policy V1 execution manifest verifier (replaces Ed25519 keys with exact SHA-256 + zone custody)."""
    if type(manifest_doc) is not dict:
        raise T044ExecutionAuthError("Execution manifest must be a JSON object")
    for k in manifest_doc.keys():
        kl = str(k).lower()
        if (kl.endswith("_key") and ("priv" in kl or "secret" in kl or "signing" in kl)) or kl == "signature":
            raise T044ExecutionAuthError(f"Forbidden key/signature field under Policy V1: {k}")

    if manifest_doc.get("schema") != EXECUTION_MANIFEST_SCHEMA:
        raise T044ExecutionAuthError(
            f"Expected manifest schema {EXECUTION_MANIFEST_SCHEMA!r}, got {manifest_doc.get('schema')!r}"
        )
    if manifest_doc.get("authorization_policy") != AUTHORIZATION_POLICY:
        raise T044ExecutionAuthError(f"Invalid authorization_policy: {manifest_doc.get('authorization_policy')!r}")
    if manifest_doc.get("allows_execution") is not True:
        raise T044ExecutionAuthError("manifest.allows_execution must be True")
    if manifest_doc.get("ds_release_gate_accepted") is not True:
        raise T044ExecutionAuthError("manifest.ds_release_gate_accepted must be True (DS gate required before Phase II run)")
    if manifest_doc.get("owner_activation_confirmed") is not True:
        raise T044ExecutionAuthError("manifest.owner_activation_confirmed must be True")

    nonce = str(manifest_doc.get("nonce", ""))
    if not NONCE_RE.match(nonce):
        raise T044ExecutionAuthError(f"Invalid manifest.nonce: {nonce!r}")
    attempt_idx = _require_exact_int(manifest_doc.get("attempt_index"), "manifest.attempt_index", minimum=1, maximum=8)
    resume_policy = manifest_doc.get("resume_policy")
    if resume_policy not in ("FRESH_ONLY", "RESUME_LAST_ONLY"):
        raise T044ExecutionAuthError(f"Invalid manifest.resume_policy: {resume_policy!r}")
    if resume_policy == "RESUME_LAST_ONLY":
        if not manifest_doc.get("parent_attempt_id") or not manifest_doc.get("parent_nonce"):
            raise T044ExecutionAuthError("RESUME_LAST_ONLY requires parent_attempt_id and parent_nonce")
        _require_hex_sha(manifest_doc.get("resume_from_commit_sha256"), "manifest.resume_from_commit_sha256")
    else:
        if attempt_idx != 1:
            raise T044ExecutionAuthError("FRESH_ONLY requires attempt_index == 1")

    pinned_fields = (
        "core_v1_sha256",
        "t044_core_sha256",
        "t044_runner_sha256",
        "t044_supervisor_sha256",
        "config_sha256",
        "rem215_manifest_sha256",
    )
    for pf in pinned_fields:
        _require_hex_sha(manifest_doc.get(pf), f"manifest.{pf}")

    if manifest_doc["core_v1_sha256"] != EXPECTED_T032_CORE_SHA256:
        raise T044ExecutionAuthError("manifest.core_v1_sha256 mismatch")
    if manifest_doc["rem215_manifest_sha256"] != EXPECTED_REM215_MANIFEST_SHA256:
        raise T044ExecutionAuthError("manifest.rem215_manifest_sha256 mismatch")
    if config_sha256 is not None and manifest_doc["config_sha256"] != config_sha256:
        raise T044ExecutionAuthError(f"manifest.config_sha256 mismatch vs live config ({config_sha256})")
    if cfg_raw is not None:
        max_att = _require_exact_int(cfg_raw.get("max_attempts"), "cfg.max_attempts", minimum=1, maximum=8)
        if attempt_idx > max_att:
            raise T044ExecutionAuthError(f"manifest.attempt_index={attempt_idx} exceeds cfg.max_attempts={max_att}")
        for cf in ("core_v1_sha256", "t044_core_sha256", "t044_runner_sha256", "t044_supervisor_sha256", "rem215_manifest_sha256"):
            if manifest_doc[cf] != cfg_raw[cf]:
                raise T044ExecutionAuthError(f"manifest.{cf} disagrees with config.{cf}")
    if "schedule_shas_by_seed" in manifest_doc:
        m_sched = manifest_doc.get("schedule_shas_by_seed")
        if type(m_sched) is not dict or set(m_sched.keys()) != {str(s) for s in CANONICAL_SEEDS}:
            raise T044ExecutionAuthError("manifest.schedule_shas_by_seed must pin seeds 17, 42, 101")
        exp_sched = (
            cfg_raw.get("expected_phase2_schedule_sha256_by_seed", EXPECTED_PHASE2_SCHEDULE_SHA256_BY_SEED)
            if cfg_raw is not None
            else EXPECTED_PHASE2_SCHEDULE_SHA256_BY_SEED
        )
        for s_str in sorted(m_sched.keys(), key=lambda x: int(x)):
            if _require_hex_sha(m_sched[s_str], f"manifest.schedule_shas_by_seed[{s_str}]") != exp_sched[s_str]:
                raise T044ExecutionAuthError(f"manifest.schedule_shas_by_seed[{s_str}] mismatch")
    if script_dir is not None:
        for fname, fld in (
            ("stc_stage_a_t032_v3_ladder_core_v1.py", "core_v1_sha256"),
            ("stc_stage_a_t044_unified_trainer_core_v2_2.py", "t044_core_sha256"),
            ("stc_stage_a_t044_full_trainer_runner_v2_2.py", "t044_runner_sha256"),
            ("stc_stage_a_t044_external_thermal_supervisor_v1_2.py", "t044_supervisor_sha256"),
        ):
            fp = Path(script_dir) / fname
            if not fp.is_file():
                raise T044ExecutionAuthError(f"Missing live file for manifest verification: {fname}")
            if sha256_file(fp) != manifest_doc[fld]:
                raise T044ExecutionAuthError(f"Live SHA-256 mismatch for {fname} vs manifest.{fld}")

    starts = manifest_doc.get("t033_starting_checkpoints")
    if type(starts) is not dict or set(starts.keys()) != {str(s) for s in CANONICAL_SEEDS}:
        raise T044ExecutionAuthError("manifest.t033_starting_checkpoints must pin seeds 17, 42, 101")
    for s_str, exp_ref in T033_V3B_U1024_EXPECTED_REFS.items():
        if starts[s_str] != exp_ref:
            raise T044ExecutionAuthError(f"manifest.t033_starting_checkpoints[{s_str}] mismatch")

    return {
        "schema": EXECUTION_MANIFEST_SCHEMA,
        "authorization_policy": AUTHORIZATION_POLICY,
        "manifest_sha256": sha256_json(manifest_doc),
        "nonce": nonce,
        "attempt_index": attempt_idx,
        "resume_policy": resume_policy,
        "parent_attempt_id": manifest_doc.get("parent_attempt_id"),
        "parent_nonce": manifest_doc.get("parent_nonce"),
        "resume_from_commit_sha256": manifest_doc.get("resume_from_commit_sha256"),
        "manifest_valid": True,
    }


def verify_rem215_split_manifest_v2(
    rem215_path: Path,
    *,
    expected_manifest_sha256: str = EXPECTED_REM215_MANIFEST_SHA256,
    expected_fit_sha256: str = EXPECTED_FIT_128_IDS_SHA256,
    expected_probe_sha256: str = EXPECTED_PROBE_64_IDS_SHA256,
    expected_reserve_sha256: str = EXPECTED_RESERVE_23_IDS_SHA256,
    expected_prior_rank_sha256: str = EXPECTED_REM215_PRIOR_RANK_IDS_SHA256,
) -> dict[str, Any]:
    """Fail-closed SHA-256 and disjointness verification of canonical rem215 Fit128/Probe64/Reserve23 split manifest."""
    p = Path(rem215_path)
    if not p.is_file():
        raise T044ProtectedSplitError(f"Missing canonical rem215 manifest: {p}")
    raw_bytes = p.read_bytes()
    actual_sha = sha256_bytes(raw_bytes)
    if actual_sha != expected_manifest_sha256:
        raise T044ProtectedSplitError(
            f"rem215 manifest SHA-256 mismatch: actual={actual_sha}, expected={expected_manifest_sha256}"
        )
    doc = strict_json_loads(raw_bytes)
    fit_ids = [str(x) for x in doc.get("fit_128_ids", [])]
    probe_ids = [str(x) for x in doc.get("probe_64_ids", [])]
    reserve_ids = [str(x) for x in doc.get("reserve_23_ids", [])]
    if len(fit_ids) != 128 or len(probe_ids) != 64 or len(reserve_ids) != 23:
        raise T044ProtectedSplitError(
            f"Unexpected rem215 split counts: fit={len(fit_ids)}, probe={len(probe_ids)}, reserve={len(reserve_ids)}"
        )
    fit_sha = sha256_json(fit_ids)
    probe_sha = sha256_json(probe_ids)
    reserve_sha = sha256_json(reserve_ids)
    prior_sha = str(doc.get("remaining_215_prior_rank_ids_sha256", ""))
    if fit_sha != expected_fit_sha256 or doc.get("fit_128_ids_sha256") != expected_fit_sha256:
        raise T044ProtectedSplitError(f"fit_128_ids SHA mismatch: {fit_sha}")
    if probe_sha != expected_probe_sha256 or doc.get("probe_64_ids_sha256") != expected_probe_sha256:
        raise T044ProtectedSplitError(f"probe_64_ids SHA mismatch: {probe_sha}")
    if reserve_sha != expected_reserve_sha256 or doc.get("reserve_23_ids_sha256") != expected_reserve_sha256:
        raise T044ProtectedSplitError(f"reserve_23_ids SHA mismatch: {reserve_sha}")
    if prior_sha != expected_prior_rank_sha256 or int(doc.get("remaining_215_count", -1)) != 215:
        raise T044ProtectedSplitError(f"remaining_215_prior_rank_ids_sha256 mismatch: {prior_sha}")

    all_sets = [set(fit_ids), set(probe_ids), set(reserve_ids)]
    if sum(len(s) for s in all_sets) != 215 or len(set().union(*all_sets)) != 215:
        raise T044ProtectedSplitError("rem215 split sets are not pairwise disjoint")

    return {
        "rem215_manifest_sha256": actual_sha,
        "fit_128_ids": fit_ids,
        "probe_64_ids": probe_ids,
        "reserve_23_ids": reserve_ids,
        "fit_128_ids_sha256": fit_sha,
        "probe_64_ids_sha256": probe_sha,
        "reserve_23_ids_sha256": reserve_sha,
        "remaining_215_prior_rank_ids_sha256": prior_sha,
    }


def validate_protected_split_allowlist(
    requested_ids: Sequence[str],
    *,
    fit_128_ids: Sequence[str],
    probe_64_ids: Sequence[str],
    protected_id_sets: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Enforce fail-closed Fit128/Probe64 allowlist and explicit rejection of Reserve23/sealed splits."""
    fit_set = {str(x) for x in fit_128_ids}
    probe_set = {str(x) for x in probe_64_ids}
    if fit_set & probe_set:
        raise T044ProtectedSplitError("Fit128 and Probe64 sets are not disjoint")

    allowed_union = fit_set | probe_set
    for split_name, ids in protected_id_sets.items():
        prot = {str(x) for x in ids}
        overlap_allowed = allowed_union & prot
        if overlap_allowed:
            raise T044ProtectedSplitError(f"Allowlist overlaps protected split {split_name}: {sorted(overlap_allowed)[:5]}")
        req_hit = {str(x) for x in requested_ids} & prot
        if req_hit:
            raise T044ProtectedSplitError(f"Protected split {split_name} ID(s) requested: {sorted(req_hit)[:5]}")

    unknown = sorted({str(x) for x in requested_ids} - allowed_union)
    if unknown:
        raise T044ProtectedSplitError(f"Unlisted ID(s) outside Fit128 union Probe64 rejected fail-closed: {unknown[:5]}")

    return {
        "requested_count": len(requested_ids),
        "fit_requested": sum(1 for x in requested_ids if str(x) in fit_set),
        "probe_requested": sum(1 for x in requested_ids if str(x) in probe_set),
        "protected_overlap_count": 0,
    }


def _prng_int(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little")


def _sample_t044_rollout_item(
    id_movi: str,
    ids_frames: list[int],
    *,
    k_steps: int,
    step_offset: int,
    item_idx: int,
    seed: int,
    history_cap: int = 16,
) -> dict[str, Any]:
    """Sample one deterministically paired trajectory spec (100% feasible for n_frames >= 16, K <= 4)."""
    core_v1 = _load_t032_core()
    n_frames = len(ids_frames)
    if n_frames < 16 or ids_frames != list(range(n_frames)):
        raise ValueError(f"Invalid ids_frames for {id_movi}: n={n_frames}")
    if k_steps == 1:
        sp = core_v1._sample_sampler_v3_pair(
            id_movi,
            ids_frames,
            stage=2,
            step_idx=1024 + int(step_offset),
            item_idx=int(item_idx),
            seed=int(seed),
        )
        tgt_ord = int(sp["target_ordinal"])
        pref_ords = list(sp["history_ordinals"])
        if len(pref_ords) > history_cap:
            pref_ords = [0, *pref_ords[-(history_cap - 1) :]]
        coords_seq = [list(sp["transition_coords"])]
        hz_seq = [str(sp["horizon"])]
        tgt_ords = [tgt_ord]
        stratum = "replay_k1"
        hmode = str(sp["history_mode"])
        spacing = str(sp["spacing"])
    else:
        last = n_frames - 1
        max_prefix_len = max(1, int(history_cap) - (int(k_steps) - 1))
        tag = f"stca-t034-phase2:seed={seed}:off={step_offset}:item={item_idx}:vid={id_movi}:k={k_steps}"
        h0 = _prng_int(f"{tag}:mode")
        h1 = _prng_int(f"{tag}:start")
        h2 = _prng_int(f"{tag}:span")
        h3 = _prng_int(f"{tag}:pref")

        if h0 % 4 == 0:
            start_ord = 0
            hmode = "anchor_only"
        else:
            max_start = max(1, min(last - int(k_steps), round(0.45 * last)))
            start_ord = 1 + (h1 % max_start)
            hmode = "has_prev"

        avail_future = last - start_ord
        assert avail_future >= int(k_steps)
        min_end = start_ord + int(k_steps)
        if min_end == last:
            end_ord = last
        else:
            tier = h2 % 3
            if tier == 0:
                hi_end = min(last, max(min_end, start_ord + max(int(k_steps), round(0.45 * (last - start_ord)))))
                end_ord = min_end + ((h2 // 3) % max(1, hi_end - min_end + 1))
            elif tier == 1:
                lo_mid = min(last, max(min_end, start_ord + round(0.45 * (last - start_ord))))
                hi_mid = min(last, max(lo_mid, start_ord + round(0.85 * (last - start_ord))))
                end_ord = lo_mid + ((h2 // 3) % max(1, hi_mid - lo_mid + 1))
            else:
                end_ord = last

        inner_pool = list(range(start_ord + 1, end_ord))
        need_inner = int(k_steps) - 1
        if need_inner == 0:
            tgt_ords = [end_ord]
        elif len(inner_pool) == need_inner:
            tgt_ords = [*inner_pool, end_ord]
        else:
            step_f = float(end_ord - start_ord) / float(k_steps)
            chosen: list[int] = []
            prev_choice = start_ord
            for m in range(1, int(k_steps)):
                remaining_after = int(k_steps) - m
                max_cand = end_ord - remaining_after
                ideal = int(round(start_ord + m * step_f))
                cand = max(prev_choice + 1, min(max_cand, ideal))
                chosen.append(cand)
                prev_choice = cand
            tgt_ords = [*chosen, end_ord]

        assert len(tgt_ords) == int(k_steps) and tgt_ords == sorted(set(tgt_ords))
        assert tgt_ords[0] > start_ord and tgt_ords[-1] <= last

        if start_ord == 0:
            pref_ords = [0]
            spacing = "dense"
        elif (h3 % 2 == 0) or start_ord <= 2:
            pref_ords = core_v1._dense_causal_prefix(start_ord, min(max_prefix_len, start_ord + 1))
            spacing = "dense"
        else:
            avail = list(range(1, start_ord))
            max_mid = max(1, min(len(avail), max_prefix_len - 2))
            n_mid = 1 + ((h3 // 2) % max_mid)
            mids = sorted(sorted(avail, key=lambda idx: _prng_int(f"{tag}:sm:{idx}"))[:n_mid])
            pref_ords = [0, *mids, start_ord]
            spacing = "sparse"

        coords_seq = []
        hz_seq = []
        cur_cursor = start_ord
        for t_ord in tgt_ords:
            coords_seq.append(core_v1.schedule_coords_5tuple(n_frames, cur_cursor, t_ord))
            hz_seq.append(core_v1.horizon_from_ordinals(cur_cursor, t_ord, n_frames))
            cur_cursor = t_ord
        stratum = f"sequence_k{k_steps}"

    assert pref_ords[0] == 0 and pref_ords == sorted(set(pref_ords))
    assert len(pref_ords) + (int(k_steps) - 1) <= int(history_cap)
    return {
        "id_movi": str(id_movi),
        "n_frames": int(n_frames),
        "step_offset": int(step_offset),
        "global_step": 1024 + int(step_offset),
        "batch_pos": int(item_idx),
        "stratum": stratum,
        "k_steps": int(k_steps),
        "start_ordinal": int(pref_ords[-1]),
        "prefix_ordinals": [int(x) for x in pref_ords],
        "target_ordinals": [int(x) for x in tgt_ords],
        "history_mode": hmode,
        "spacing": spacing,
        "transitions_coords": coords_seq,
        "horizons": hz_seq,
    }


def build_t044_matched_continuation_schedule(
    fit_ids: Sequence[str],
    frames_by_id: dict[str, list[int]],
    *,
    seed: int,
    continuation_updates: int = 512,
    batch_size: int = 16,
    history_cap: int = 16,
) -> dict[str, Any]:
    """Build identical Phase II continuation schedule shared verbatim between A0 and A1 per seed."""
    sorted_ids = sorted(str(v) for v in fit_ids)
    if len(set(sorted_ids)) != len(sorted_ids) or len(sorted_ids) < batch_size:
        raise T044ConfigError(f"Expected >= batch_size={batch_size} unique fit_ids")

    cont_u = int(continuation_updates)
    if cont_u < 4 or cont_u % 4 != 0:
        raise T044ConfigError(f"continuation_updates={cont_u} must be divisible by 4")

    cursor = 0
    order_cycle = 0
    cur_pool: list[str] = []

    def _next_chunk() -> list[str]:
        nonlocal cursor, order_cycle, cur_pool
        chunk: list[str] = []
        while len(chunk) < batch_size:
            if cursor >= len(cur_pool):
                cur_pool = sorted(
                    sorted_ids,
                    key=lambda vid: (_prng_int(f"stca-t034-vorder:s={seed}:c={order_cycle}:vid={vid}"), int(vid) if vid.isdigit() else 0),
                )
                order_cycle += 1
                cursor = 0
            chunk.append(cur_pool[cursor])
            cursor += 1
        return chunk

    batches: list[list[dict[str, Any]]] = []
    flat_items: list[dict[str, Any]] = []
    k_update_counts = {1: 0, 2: 0, 4: 0}
    k_item_counts = {1: 0, 2: 0, 4: 0}
    total_transitions = 0
    unique_trajectories: set[tuple[Any, ...]] = set()
    unique_transitions: set[tuple[str, int, int]] = set()
    vid_pair_counts = {vid: 0 for vid in sorted_ids}
    vid_trans_counts = {vid: 0 for vid in sorted_ids}
    max_hist_obs = 0

    for step_offset in range(1, cont_u + 1):
        if step_offset % 2 == 1:
            seq_idx = (step_offset - 1) // 2
            k_steps = 2 if (seq_idx % 2 == 0) else 4
        else:
            k_steps = 1
        k_update_counts[k_steps] += 1
        chunk = _next_chunk()
        b_list: list[dict[str, Any]] = []
        for pos, vid in enumerate(chunk):
            sp = _sample_t044_rollout_item(
                vid,
                frames_by_id[vid],
                k_steps=k_steps,
                step_offset=step_offset,
                item_idx=pos,
                seed=seed,
                history_cap=history_cap,
            )
            b_list.append(sp)
            flat_items.append(sp)
            k_item_counts[k_steps] += 1
            total_transitions += k_steps
            vid_pair_counts[vid] += 1
            vid_trans_counts[vid] += k_steps
            max_hist_obs = max(max_hist_obs, len(sp["prefix_ordinals"]) + (k_steps - 1))
            unique_trajectories.add((vid, tuple(sp["prefix_ordinals"]), tuple(sp["target_ordinals"])))
            cur_ord = sp["start_ordinal"]
            for t_ord in sp["target_ordinals"]:
                unique_transitions.add((vid, int(cur_ord), int(t_ord)))
                cur_ord = int(t_ord)
        batches.append(b_list)

    pair_vals = list(vid_pair_counts.values())
    trans_vals = list(vid_trans_counts.values())
    coverage = {
        "temporal_semantics": CANONICAL_TEMPORAL_SEMANTICS,
        "continuation_updates": cont_u,
        "replay_updates": k_update_counts[1],
        "sequence_updates": k_update_counts[2] + k_update_counts[4],
        "k_update_counts": {str(k): v for k, v in k_update_counts.items()},
        "k_item_counts": {str(k): v for k, v in k_item_counts.items()},
        "actual_transition_forwards": total_transitions,
        "target_exposures": total_transitions,
        "unique_trajectory_tuples_count": len(unique_trajectories),
        "unique_transition_keys_count": len(unique_transitions),
        "distinct_videos_touched": sum(1 for v in pair_vals if v > 0),
        "dropped_or_replaced_items": 0,
        "max_history_len_observed": int(max_hist_obs),
        "history_cap": int(history_cap),
        "per_video_pair_exposures": {
            "min": min(pair_vals),
            "mean": sum(pair_vals) / float(len(pair_vals)),
            "max": max(pair_vals),
        },
        "per_video_transition_exposures": {
            "min": min(trans_vals),
            "mean": sum(trans_vals) / float(len(trans_vals)),
            "max": max(trans_vals),
        },
    }
    return {
        "seed": int(seed),
        "continuation_updates": cont_u,
        "batch_size": int(batch_size),
        "history_cap": int(history_cap),
        "batches": batches,
        "coverage": coverage,
        "schedule_sha256": sha256_json(flat_items),
    }


def assert_all_finite_tensors(tensors: dict[str, Any], *, label: str) -> None:
    import torch

    for name, val in tensors.items():
        if isinstance(val, torch.Tensor) and val.is_floating_point():
            if not bool(torch.isfinite(val).all().item()):
                raise T044NonFiniteError(f"Non-finite tensor {name} at {label}")


def assert_all_finite_metrics(obj: Any, *, path: str = "root") -> None:
    if type(obj) is float and not math.isfinite(obj):
        raise T044NonFiniteError(f"Non-finite metric at {path}: {obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite_metrics(v, path=f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_all_finite_metrics(v, path=f"{path}[{i}]")


def build_rollout_item_tensors(
    traj_spec: dict[str, Any],
    *,
    image_f32: Any,
    unclip_f32: Any,
    text_hidden_f32: Any,
) -> dict[str, Any]:
    """Assemble causal rollout item strictly firewalling future frames from model prefix inputs."""
    import torch

    pref_ords = [int(x) for x in traj_spec["prefix_ordinals"]]
    tgt_ords = [int(x) for x in traj_spec["target_ordinals"]]
    n_frames = int(traj_spec["n_frames"])
    start_ord = int(pref_ords[-1])
    if any(o > start_ord for o in pref_ords) or any(t <= start_ord for t in tgt_ords):
        raise ValueError("Causal ordering violated in traj_spec")
    if image_f32.shape != (n_frames, 1280) or unclip_f32.shape != (1, 1280) or text_hidden_f32.shape != (1, 77, 1280):
        raise ValueError("Unexpected raw tensor shapes for historical item")
    assert_all_finite_tensors(
        {"image_f32": image_f32, "unclip_f32": unclip_f32, "text_hidden_f32": text_hidden_f32},
        label=f"item_{traj_spec['id_movi']}",
    )

    e0 = image_f32[0:1].detach()
    z0 = unclip_f32.detach()
    pref_proxy = z0 + (image_f32[pref_ords].detach() - e0)
    pref_prog = torch.tensor([[float(o) / float(n_frames - 1) for o in pref_ords]], dtype=torch.float32)

    tgt_proxy = z0 + (image_f32[tgt_ords].detach() - e0)
    cur_ords = [start_ord, *tgt_ords[:-1]]
    cur_proxy_seq = z0 + (image_f32[cur_ords].detach() - e0)
    transitions_t = torch.tensor(traj_spec["transitions_coords"], dtype=torch.float32)

    return {
        "traj_spec": dict(traj_spec),
        "causal_prefix_inputs": {
            "anchor_latent": z0.clone(),
            "current_latent": pref_proxy[-1:].clone(),
            "prefix_latents": pref_proxy.unsqueeze(0).clone(),
            "prefix_progress": pref_prog.clone(),
            "text_hidden_states": text_hidden_f32.detach().clone(),
            "text_valid_mask": torch.ones((1, 77), dtype=torch.bool),
            "transitions": transitions_t.unsqueeze(0).clone(),
            "step_progress": torch.tensor([[float(o) / float(n_frames - 1) for o in tgt_ords]], dtype=torch.float32),
        },
        "supervision": {
            "target_latents_proxy": tgt_proxy.unsqueeze(0).clone(),
            "true_step_current_latents_proxy": cur_proxy_seq.unsqueeze(0).clone(),
            "true_step_delta_local": (tgt_proxy - cur_proxy_seq).unsqueeze(0).clone(),
            "true_step_delta_anchor": (tgt_proxy - z0).unsqueeze(0).clone(),
        },
    }


def build_local_tf_eval_item(
    pair_spec: dict[str, Any],
    *,
    ids_frames: list[int],
    image_f32: Any,
    unclip_f32: Any,
    text_hidden_f32: Any,
) -> dict[str, Any]:
    """Assemble causal teacher-forced pair item compatible with core_v1.score_t032_eval_suite."""
    import torch

    cur_ord = int(pair_spec["current_ordinal"])
    tgt_ord = int(pair_spec["target_ordinal"])
    hist_ords = [int(x) for x in pair_spec["history_ordinals"]]
    n_frames = len(ids_frames)
    if any(h > cur_ord for h in hist_ords) or tgt_ord <= cur_ord:
        raise ValueError("Causal ordering violated in pair_spec")
    e0 = image_f32[0:1].detach()
    z0 = unclip_f32.detach()
    cur_z = (z0 + (image_f32[cur_ord : cur_ord + 1].detach() - e0)).clone()
    hist_z = (z0 + (image_f32[hist_ords].detach() - e0)).unsqueeze(0).clone()
    tgt_z = (z0 + (image_f32[tgt_ord : tgt_ord + 1].detach() - e0)).clone()
    return {
        "pair_spec": dict(pair_spec),
        "frozen_cpu_kwargs": {
            "anchor_latent": z0.detach().clone(),
            "current_latent": cur_z,
            "history_latents": hist_z,
            "history_progress": torch.tensor([[float(o) / float(n_frames - 1) for o in hist_ords]], dtype=torch.float32),
            "history_valid_mask": torch.ones((1, len(hist_ords)), dtype=torch.bool),
            "text_hidden_states": text_hidden_f32.detach().clone(),
            "text_valid_mask": torch.ones((1, 77), dtype=torch.bool),
            "transition": torch.tensor([pair_spec["transition_coords"]], dtype=torch.float32),
        },
        "supervision": {
            "target_delta_local": (image_f32[tgt_ord : tgt_ord + 1].detach() - image_f32[cur_ord : cur_ord + 1].detach()).clone(),
            "target_delta_anchor": (image_f32[tgt_ord : tgt_ord + 1].detach() - e0).clone(),
            "target_latent_proxy": tgt_z,
        },
    }


def materialize_local_eval_items(
    pair_specs: Sequence[dict[str, Any]],
    tensors_by_id: dict[str, tuple[list[int], Any, Any, Any]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for sp in pair_specs:
        ids_f, img, unc, th = tensors_by_id[str(sp["id_movi"])]
        items.append(build_local_tf_eval_item(sp, ids_frames=ids_f, image_f32=img, unclip_f32=unc, text_hidden_f32=th))
    return items


def compute_sequence_rollout_loss(
    pred_deltas: Any,
    target_deltas: Any,
    valid_mask: Any,
    *,
    beta: float = 0.05,
) -> Any:
    """Mean FULL1280 SmoothL1 over valid transitions within item FIRST, then batch mean (1/B per item)."""
    import torch.nn.functional as F

    if pred_deltas.shape != target_deltas.shape or pred_deltas.ndim != 3:
        raise ValueError(f"Expected [B, K, D] tensors, got {tuple(pred_deltas.shape)} vs {tuple(target_deltas.shape)}")
    if valid_mask.shape != pred_deltas.shape[:2]:
        raise ValueError("valid_mask shape must match [B, K]")
    mask_f = valid_mask.to(dtype=pred_deltas.dtype)
    denom = mask_f.sum(dim=1)
    if not bool((denom > 0.0).all().item()):
        raise ValueError("Every batch item must have at least one valid transition")
    elem_sl1 = F.smooth_l1_loss(pred_deltas, target_deltas, reduction="none", beta=float(beta)).mean(dim=-1)
    per_item_loss = (elem_sl1 * mask_f).sum(dim=1) / denom
    return per_item_loss.mean()


def _collate_rollout_batch(items: Sequence[dict[str, Any]], *, device: Any | None = None) -> dict[str, Any]:
    import torch

    bsz = len(items)
    if bsz == 0:
        raise ValueError("Empty rollout batch")
    max_pref = max(int(it["causal_prefix_inputs"]["prefix_latents"].size(1)) for it in items)
    max_k = max(int(it["causal_prefix_inputs"]["transitions"].size(1)) for it in items)

    pref_lat = torch.zeros((bsz, max_pref, 1280), dtype=torch.float32)
    pref_prog = torch.zeros((bsz, max_pref), dtype=torch.float32)
    pref_mask = torch.zeros((bsz, max_pref), dtype=torch.bool)
    transitions = torch.zeros((bsz, max_k, 5), dtype=torch.float32)
    step_prog = torch.zeros((bsz, max_k), dtype=torch.float32)
    step_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
    tgt_proxy = torch.zeros((bsz, max_k, 1280), dtype=torch.float32)
    true_cur_seq = torch.zeros((bsz, max_k, 1280), dtype=torch.float32)
    true_dloc = torch.zeros((bsz, max_k, 1280), dtype=torch.float32)
    true_danc = torch.zeros((bsz, max_k, 1280), dtype=torch.float32)

    anc_l, cur_l, th_l, tm_l = [], [], [], []
    for i, it in enumerate(items):
        inp = it["causal_prefix_inputs"]
        sup = it["supervision"]
        lp = int(inp["prefix_latents"].size(1))
        ks = int(inp["transitions"].size(1))
        pref_lat[i, :lp] = inp["prefix_latents"][0]
        pref_prog[i, :lp] = inp["prefix_progress"][0]
        pref_mask[i, :lp] = True
        transitions[i, :ks] = inp["transitions"][0]
        step_prog[i, :ks] = inp["step_progress"][0]
        step_mask[i, :ks] = True
        tgt_proxy[i, :ks] = sup["target_latents_proxy"][0]
        true_cur_seq[i, :ks] = sup["true_step_current_latents_proxy"][0]
        true_dloc[i, :ks] = sup["true_step_delta_local"][0]
        true_danc[i, :ks] = sup["true_step_delta_anchor"][0]
        anc_l.append(inp["anchor_latent"][0])
        cur_l.append(inp["current_latent"][0])
        th_l.append(inp["text_hidden_states"][0])
        tm_l.append(inp["text_valid_mask"][0])

    out: dict[str, Any] = {
        "anchor_latent": torch.stack(anc_l, dim=0),
        "current_latent": torch.stack(cur_l, dim=0),
        "prefix_latents": pref_lat,
        "prefix_progress": pref_prog,
        "prefix_mask": pref_mask,
        "text_hidden_states": torch.stack(th_l, dim=0),
        "text_valid_mask": torch.stack(tm_l, dim=0),
        "transitions": transitions,
        "step_progress": step_prog,
        "step_mask": step_mask,
        "target_latents_proxy": tgt_proxy,
        "true_step_current_latents_proxy": true_cur_seq,
        "true_step_delta_local": true_dloc,
        "true_step_delta_anchor": true_danc,
        "max_k": max_k,
    }
    if device is not None and getattr(device, "type", "cpu") != "cpu":
        out = {k: (v.to(device=device) if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
    return out


def _append_capped_history(
    hist_lat: Any,
    hist_prog: Any,
    hist_mask: Any,
    next_lat: Any,
    next_prog: Any,
    *,
    history_cap: int = 16,
) -> tuple[Any, Any, Any]:
    """Append next_lat `[B, 1280]` & next_prog `[B]` while preserving anchor 0 and keeping len <= history_cap."""
    import torch

    bsz = int(hist_lat.size(0))
    new_rows_lat: list[Any] = []
    new_rows_prog: list[Any] = []
    for i in range(bsz):
        v_idx = hist_mask[i].nonzero(as_tuple=True)[0]
        row_lat = torch.cat([hist_lat[i, v_idx], next_lat[i : i + 1]], dim=0)
        row_prog = torch.cat([hist_prog[i, v_idx], next_prog[i : i + 1]], dim=0)
        if int(row_lat.size(0)) > int(history_cap):
            keep = int(history_cap) - 1
            row_lat = torch.cat([row_lat[0:1], row_lat[-keep:]], dim=0)
            row_prog = torch.cat([row_prog[0:1], row_prog[-keep:]], dim=0)
        new_rows_lat.append(row_lat)
        new_rows_prog.append(row_prog)

    max_l = max(int(r.size(0)) for r in new_rows_lat)
    out_lat = torch.zeros((bsz, max_l, hist_lat.size(-1)), dtype=hist_lat.dtype, device=hist_lat.device)
    out_prog = torch.zeros((bsz, max_l), dtype=hist_prog.dtype, device=hist_prog.device)
    out_mask = torch.zeros((bsz, max_l), dtype=torch.bool, device=hist_lat.device)
    for i in range(bsz):
        l_i = int(new_rows_lat[i].size(0))
        out_lat[i, :l_i] = new_rows_lat[i]
        out_prog[i, :l_i] = new_rows_prog[i]
        out_mask[i, :l_i] = True
    return out_lat, out_prog, out_mask


def run_unified_forward_rollout(
    model: Any,
    batch_items: Sequence[dict[str, Any]],
    *,
    arm_policy: Literal["stage1_tf", "stage2_tf", "a0_matched_stage2_cont", "a1_stage3_detached_closed_loop", "synthetic_bptt_only"],
    head_mode: str = "local_only",
    anchor_param: str = "hold_relative",
    history_cap: int = 16,
    huber_beta: float = 0.05,
    device: Any | None = None,
) -> dict[str, Any]:
    """Forward rollout + exact loss calculation supporting Stage 1/2 TF, A0 matched, A1 detached & synthetic BPTT."""
    import torch

    if arm_policy not in ARM_POLICY_MODES:
        raise T044ConfigError(f"Unknown arm_policy: {arm_policy!r}")
    col = _collate_rollout_batch(batch_items, device=device)
    bsz = int(col["anchor_latent"].size(0))
    max_k = int(col["max_k"])
    model_mode = "local" if head_mode == "local_only" else ("anchor" if head_mode == "anchor_only" else "hybrid")

    is_closed_loop = arm_policy in ("a1_stage3_detached_closed_loop", "synthetic_bptt_only")
    is_detached = arm_policy != "synthetic_bptt_only"

    cur_lat = col["current_latent"]
    hist_lat = col["prefix_latents"]
    hist_prog = col["prefix_progress"]
    hist_mask = col["prefix_mask"]

    preds_step: list[Any] = []
    loss_preds_step: list[Any] = []
    tgt_step: list[Any] = []
    anchor_preds_step: list[Any] = []

    for k_idx in range(max_k):
        active_k = col["step_mask"][:, k_idx]
        if arm_policy in ("stage1_tf", "stage2_tf", "a0_matched_stage2_cont"):
            cur_input = col["true_step_current_latents_proxy"][:, k_idx, :]
            if k_idx > 0:
                prev_gt = col["target_latents_proxy"][:, k_idx - 1, :]
                prev_prog = col["step_progress"][:, k_idx - 1]
                hist_lat, hist_prog, hist_mask = _append_capped_history(
                    hist_lat, hist_prog, hist_mask, prev_gt, prev_prog, history_cap=history_cap
                )
        else:
            cur_input = cur_lat

        out = model(
            anchor_latent=col["anchor_latent"],
            current_latent=cur_input,
            history_latents=hist_lat if getattr(model, "uses_trajectory", True) else None,
            history_progress=hist_prog if getattr(model, "uses_trajectory", True) else None,
            history_valid_mask=hist_mask if getattr(model, "uses_trajectory", True) else None,
            text_hidden_states=col["text_hidden_states"] if getattr(model, "uses_semantic", True) else None,
            text_valid_mask=col["text_valid_mask"] if getattr(model, "uses_semantic", True) else None,
            transition=col["transitions"][:, k_idx, :],
            mode="local" if model_mode == "hybrid" and head_mode == "local_and_anchor" else model_mode,
            anchor_param=anchor_param,
        )

        if head_mode == "local_only":
            integrated_next = cur_input + out["delta_local"]
            pred_delta = out["delta_local"]
        elif head_mode == "anchor_only":
            integrated_next = out["pred_anchor"]
            pred_delta = out["delta_anchor"]
        elif head_mode == "local_and_anchor":
            integrated_next = cur_input + out["delta_local"]
            pred_delta = out["delta_local"]
        else:
            integrated_next = out["pred_hybrid"]
            pred_delta = out["pred_hybrid"] - cur_input.detach()

        preds_step.append(integrated_next)
        anchor_preds_step.append(out["delta_anchor"])

        if arm_policy in ("stage1_tf", "stage2_tf", "a0_matched_stage2_cont"):
            step_tgt_delta = col["true_step_delta_local"][:, k_idx, :] if head_mode != "anchor_only" else col["true_step_delta_anchor"][:, k_idx, :]
            loss_preds_step.append(pred_delta)
            tgt_step.append(step_tgt_delta)
        elif arm_policy == "a1_stage3_detached_closed_loop":
            tgt_latent = col["target_latents_proxy"][:, k_idx, :]
            corrective_tgt = tgt_latent - cur_input.detach()
            loss_preds_step.append(pred_delta if head_mode != "anchor_only" else out["delta_anchor"])
            tgt_step.append(corrective_tgt if head_mode != "anchor_only" else col["true_step_delta_anchor"][:, k_idx, :])
        else:
            loss_preds_step.append(integrated_next)
            tgt_step.append(col["target_latents_proxy"][:, k_idx, :])

        if is_closed_loop and k_idx + 1 < max_k:
            prop_next = integrated_next.detach() if is_detached else integrated_next
            prop_next = torch.where(active_k.unsqueeze(-1), prop_next, cur_input.detach() if is_detached else cur_input)
            cur_lat = prop_next
            hist_lat, hist_prog, hist_mask = _append_capped_history(
                hist_lat, hist_prog, hist_mask, prop_next, col["step_progress"][:, k_idx], history_cap=history_cap
            )

    pred_stack = torch.stack(loss_preds_step, dim=1)
    tgt_stack = torch.stack(tgt_step, dim=1)
    loss = compute_sequence_rollout_loss(pred_stack, tgt_stack, col["step_mask"], beta=float(huber_beta))
    if head_mode == "local_and_anchor":
        anc_stack = torch.stack(anchor_preds_step, dim=1)
        anc_loss = compute_sequence_rollout_loss(anc_stack, col["true_step_delta_anchor"], col["step_mask"], beta=float(huber_beta))
        loss = 0.5 * (loss + anc_loss)

    assert_all_finite_tensors({"loss": loss, "pred_stack": pred_stack}, label=f"forward_{arm_policy}")
    return {
        "loss": loss,
        "preds_integrated": torch.stack(preds_step, dim=1),
        "step_mask": col["step_mask"],
        "target_latents_proxy": col["target_latents_proxy"],
        "bsz": bsz,
        "max_k": max_k,
    }


def _expected_active_adamw_pids(model: Any, opt: Any, *, head_mode: str) -> set[int]:
    core_v1 = _load_t032_core()
    allowed = core_v1.active_head_prefixes(head_mode)
    name_by_obj = {id(p): n for n, p in model.named_parameters()}
    live_sd = opt.state_dict()
    pids: set[int] = set()
    for grp, sd_grp in zip(opt.param_groups, live_sd["param_groups"]):
        for p, pid in zip(grp["params"], sd_grp["params"]):
            name = name_by_obj.get(id(p), "")
            pref = name.split(".", 1)[0]
            if pref in ("local_direction_head", "anchor_direction_head", "hybrid_gate") and pref not in allowed:
                raise T044ConfigError(f"Inactive head parameter {name} leaked into AdamW")
            if getattr(p, "requires_grad", False):
                pids.add(int(pid))
    return pids


def create_t044_adamw(
    model: Any,
    *,
    head_mode: str,
    lr: float,
    weight_decay: float = 1e-4,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    amsgrad: bool = False,
    local_trained: bool = False,
    anchor_trained: bool = False,
) -> tuple[Any, set[str], list[Any]]:
    """Create AdamW strictly excluding inactive head parameters."""
    import inspect
    import torch

    core_v1 = _load_t032_core()
    groups, active_names = core_v1.build_active_param_groups(
        model,
        head_mode,
        lr=float(lr),
        weight_decay=float(weight_decay),
        local_trained=bool(local_trained),
        anchor_trained=bool(anchor_trained),
    )
    kwargs: dict[str, Any] = {
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "betas": (float(betas[0]), float(betas[1])),
        "eps": float(eps),
        "amsgrad": bool(amsgrad),
    }
    sig_params = inspect.signature(torch.optim.AdamW.__init__).parameters
    if "capturable" in sig_params:
        kwargs["capturable"] = False
    if "fused" in sig_params:
        kwargs["fused"] = False
    opt = torch.optim.AdamW(groups, **kwargs)
    return opt, active_names, list(groups[0]["params"])


def verify_inactive_heads_frozen(model: Any, *, head_mode: str, check_zero: bool = True) -> None:
    import torch

    core_v1 = _load_t032_core()
    allowed = core_v1.active_head_prefixes(head_mode)
    for name, p in model.named_parameters():
        pref = name.split(".", 1)[0]
        if pref in ("local_direction_head", "anchor_direction_head", "hybrid_gate") and pref not in allowed:
            if p.requires_grad:
                raise T044ConfigError(f"Inactive head param {name} has requires_grad=True")
            if p.grad is not None:
                raise T044ConfigError(f"Inactive head param {name} received non-None grad")
            if check_zero and not bool(torch.equal(p, torch.zeros_like(p))):
                raise T044ConfigError(f"Inactive head param {name} is non-zero")


def run_unified_training_step(
    model: Any,
    opt: Any,
    active_params: Sequence[Any],
    batch_items: Sequence[dict[str, Any]],
    *,
    arm_policy: Literal["stage1_tf", "stage2_tf", "a0_matched_stage2_cont", "a1_stage3_detached_closed_loop", "synthetic_bptt_only"],
    head_mode: str = "local_only",
    anchor_param: str = "hold_relative",
    history_cap: int = 16,
    huber_beta: float = 0.05,
    clip_grad_norm: float = 1.0,
    local_trained: bool = False,
    anchor_trained: bool = False,
    device: Any | None = None,
) -> dict[str, Any]:
    """Execute one finite-guarded training update across unified architecture/stage/head modes."""
    import torch

    core_v1 = _load_t032_core()
    core_v1.validate_hybrid_preconditions(head_mode=head_mode, local_trained=local_trained, anchor_trained=anchor_trained)
    check_inactive_zero = not (local_trained or anchor_trained)
    verify_inactive_heads_frozen(model, head_mode=head_mode, check_zero=check_inactive_zero)

    model.train()
    opt.zero_grad(set_to_none=True)
    fwd = run_unified_forward_rollout(
        model,
        batch_items,
        arm_policy=arm_policy,
        head_mode=head_mode,
        anchor_param=anchor_param,
        history_cap=history_cap,
        huber_beta=huber_beta,
        device=device,
    )
    loss = fwd["loss"]
    loss.backward()

    for name, p in model.named_parameters():
        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
            raise T044NonFiniteError(f"Non-finite gradient on {name}")
    verify_inactive_heads_frozen(model, head_mode=head_mode, check_zero=check_inactive_zero)

    pre_norm = float(torch.nn.utils.clip_grad_norm_(list(active_params), float(clip_grad_norm), error_if_nonfinite=True).item())
    if not math.isfinite(pre_norm):
        raise T044NonFiniteError("Non-finite clipped grad norm")
    opt.step()

    for name, p in model.named_parameters():
        if not bool(torch.isfinite(p).all().item()):
            raise T044NonFiniteError(f"Non-finite parameter {name} post-step")
    verify_inactive_heads_frozen(model, head_mode=head_mode, check_zero=check_inactive_zero)
    return {
        "loss": float(loss.detach().item()),
        "pre_clip_grad_norm": pre_norm,
        "clip_triggered": bool(pre_norm > float(clip_grad_norm)),
        "bsz": fwd["bsz"],
        "max_k": fwd["max_k"],
    }


def run_unified_curriculum_segment(
    *,
    model: Any,
    opt: Any,
    active_params: Sequence[Any],
    lr_schedule: Any,
    stage_steps: Sequence[dict[str, Any]],
    head_mode: str = "local_only",
    anchor_param: str = "hold_relative",
    history_cap: int = 16,
    huber_beta: float = 0.05,
    clip_grad_norm: float = 1.0,
    local_trained: bool = False,
    anchor_trained: bool = False,
    device: Any | None = None,
) -> dict[str, Any]:
    """Execute a reusable multi-stage curriculum segment (`stage1_local_tf` -> `stage2` -> `stage3` / `stage4`)."""
    core_v1 = _load_t032_core()
    transitions: list[dict[str, Any]] = []
    step_logs: list[dict[str, Any]] = []
    prev_stage_num: int | None = None

    for rec in stage_steps:
        stage_id = str(rec["stage_id"])
        if stage_id not in OFFICIAL_STAGE_IDS:
            raise T044ConfigError(f"Unknown curriculum stage_id: {stage_id!r}")
        stage_num = OFFICIAL_STAGE_IDS.index(stage_id) + 1
        step_idx = int(rec["global_step"])
        if prev_stage_num is not None and stage_num != prev_stage_num:
            if stage_num == prev_stage_num + 1 and stage_num <= 3:
                tr = core_v1.execute_stage_transition(
                    opt,
                    lr_schedule,
                    from_stage=prev_stage_num,
                    to_stage=stage_num,
                    step_at_boundary=step_idx - 1,
                )
                transitions.append(tr)
            elif stage_id == "stage4_optional_isolated":
                cleared = len(opt.state)
                opt.state.clear()
                transitions.append(
                    {"from_stage": prev_stage_num, "to_stage": 4, "step_at_boundary": step_idx - 1, "optimizer_states_cleared": cleared}
                )
            else:
                raise T044ConfigError(f"Unsupported non-monotonic stage transition {prev_stage_num} -> {stage_num}")
        lr_val = lr_schedule.apply_lr(opt, step_idx)
        res = run_unified_training_step(
            model,
            opt,
            active_params,
            rec["batch_items"],
            arm_policy=rec["arm_policy"],
            head_mode=head_mode,
            anchor_param=anchor_param,
            history_cap=history_cap,
            huber_beta=huber_beta,
            clip_grad_norm=clip_grad_norm,
            local_trained=local_trained,
            anchor_trained=anchor_trained,
            device=device,
        )
        step_logs.append({"stage_id": stage_id, "global_step": step_idx, "lr": float(lr_val), **res})
        prev_stage_num = stage_num

    return {
        "steps_executed": len(step_logs),
        "stage_transitions": transitions,
        "step_logs": step_logs,
        "final_step": int(step_logs[-1]["global_step"]) if step_logs else None,
    }


def _serialize_cpu_state(obj: Any) -> bytes:
    import torch

    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _portable_model_state_dict(model: Any) -> dict[str, Any]:
    return {k: v.detach().to(device="cpu").contiguous().clone() for k, v in model.state_dict().items()}


def _portable_opt_state_dict(opt: Any) -> dict[str, Any]:
    import torch

    sd = opt.state_dict()
    clean_state = {}
    for pid, st in sd["state"].items():
        clean_state[int(pid)] = {
            k: (v.detach().to(device="cpu").contiguous().clone() if isinstance(v, torch.Tensor) else v)
            for k, v in st.items()
        }
    return {"state": clean_state, "param_groups": json.loads(json.dumps(sd["param_groups"]))}


def _read_bounded_ckpt_file(ckpt_dir: Path, root: Path, filename: str, max_bytes: int = 128 * 1024 * 1024) -> bytes:
    fp = (ckpt_dir / filename).resolve()
    root_r = root.resolve()
    if root_r not in fp.parents:
        raise T044CheckpointError(f"Checkpoint path escapes root: {fp.name}")
    if fp.is_symlink() or not fp.is_file():
        raise T044CheckpointError(f"Missing or symlinked checkpoint artifact: {fp.name}")
    sz = fp.stat().st_size
    if sz < 1 or sz > max_bytes:
        raise T044CheckpointError(f"Checkpoint file {fp.name} size {sz} out of bounds")
    return fp.read_bytes()


def verify_and_restore_t033_checkpoint(
    *,
    ckpt_root: Path,
    expected_ref: dict[str, Any],
    model: Any,
    opt: Any | None,
    expected_schedule_sha256: str,
    device: Any,
    require_exact_schedule_sha: bool = True,
) -> dict[str, Any]:
    """Fail-closed verifier and restorer for T033 V3b u1024 starting checkpoints (seeds 17/42/101)."""
    import torch

    rel_dir = str(expected_ref["checkpoint_rel_dir"])
    ckpt_dir = (ckpt_root / rel_dir).resolve()
    if ckpt_root.resolve() not in ckpt_dir.parents:
        raise T044CheckpointError("T033 checkpoint path escapes ckpt_root")

    man_bytes = _read_bounded_ckpt_file(ckpt_dir, ckpt_root, "checkpoint_manifest.json", max_bytes=4 * 1024 * 1024)
    if sha256_bytes(man_bytes) != expected_ref["checkpoint_manifest_sha256"]:
        raise T044CheckpointError("T033 checkpoint_manifest.json SHA mismatch")
    man = strict_json_loads(man_bytes)
    if man.get("schema") != "stage-a-t033-checkpoint-manifest-v1" or man.get("checkpoint_schema") != "stage-a-t033-checkpoint-v1":
        raise T044CheckpointError("T033 checkpoint manifest schema mismatch")
    if man.get("arm_key") != expected_ref["arm_key"] or int(man.get("step", -1)) != int(expected_ref["step"]):
        raise T044CheckpointError("T033 checkpoint arm_key/step mismatch")
    if require_exact_schedule_sha and man.get("schedule_sha256") != expected_schedule_sha256:
        raise T044CheckpointError("T033 checkpoint schedule_sha256 mismatch")

    m_bytes = _read_bounded_ckpt_file(ckpt_dir, ckpt_root, "model_state.pt")
    o_bytes = _read_bounded_ckpt_file(ckpt_dir, ckpt_root, "adamw_state.pt")
    r_bytes = _read_bounded_ckpt_file(ckpt_dir, ckpt_root, "rng_and_schedule_state.json", max_bytes=4 * 1024 * 1024)
    if sha256_bytes(m_bytes) != expected_ref["model_state_sha256"]:
        raise T044CheckpointError("T033 model_state.pt SHA mismatch")
    if sha256_bytes(o_bytes) != expected_ref["adamw_state_sha256"]:
        raise T044CheckpointError("T033 adamw_state.pt SHA mismatch")
    if sha256_bytes(r_bytes) != expected_ref["rng_and_schedule_sha256"]:
        raise T044CheckpointError("T033 rng_and_schedule_state.json SHA mismatch")

    meta = strict_json_loads(r_bytes)
    if meta.get("schema") != "stage-a-t033-checkpoint-v1" or int(meta.get("step", -1)) != int(expected_ref["step"]):
        raise T044CheckpointError("T033 rng_and_schedule_state schema/step mismatch")

    model_sd = torch.load(io.BytesIO(m_bytes), map_location="cpu", weights_only=True)
    opt_sd = torch.load(io.BytesIO(o_bytes), map_location="cpu", weights_only=True)
    if (
        not isinstance(opt_sd, dict)
        or not isinstance(opt_sd.get("state"), dict)
        or not isinstance(opt_sd.get("param_groups"), list)
        or len(opt_sd["param_groups"]) == 0
    ):
        raise T044CheckpointError("T033 adamw_state.pt malformed structure")
    for pid, st in opt_sd["state"].items():
        _ = int(pid)
        if not isinstance(st, dict):
            raise T044CheckpointError(f"T033 adamw_state.pt invalid state entry for pid {pid!r}")
        for k, v in st.items():
            if isinstance(v, torch.Tensor) and not bool(torch.isfinite(v).all().item()):
                raise T044NonFiniteError(f"Non-finite restored T033 optimizer tensor: pid={pid}, key={k}")
    model.load_state_dict({k: v.to(device=device) for k, v in model_sd.items()}, strict=True)
    if opt is not None:
        remapped_state = {}
        for pid, st in opt_sd["state"].items():
            remapped_state[int(pid)] = {
                k: (v.to(device=device) if isinstance(v, torch.Tensor) and k != "step" else v)
                for k, v in st.items()
            }
        opt.load_state_dict({"state": remapped_state, "param_groups": opt_sd["param_groups"]})
        _ = _expected_active_adamw_pids(model, opt, head_mode="local_only")
        opt_states_count = len(opt.state)
    else:
        opt_states_count = len(opt_sd["state"])
    for n, p in model.named_parameters():
        if not bool(torch.isfinite(p).all().item()):
            raise T044NonFiniteError(f"Non-finite restored T033 parameter: {n}")
    verify_inactive_heads_frozen(model, head_mode="local_only", check_zero=True)

    return {
        "verified": True,
        "step": int(meta["step"]),
        "arm_key": str(man["arm_key"]),
        "seed": int(man["seed"]),
        "schedule_sha256": str(man["schedule_sha256"]),
        "checkpoint_manifest_sha256": expected_ref["checkpoint_manifest_sha256"],
        "model_state_sha256": expected_ref["model_state_sha256"],
        "adamw_state_sha256": expected_ref["adamw_state_sha256"],
        "rng_and_schedule_sha256": expected_ref["rng_and_schedule_sha256"],
        "model_bytes": len(m_bytes),
        "adamw_bytes": len(o_bytes),
        "optimizer_states_count": opt_states_count,
        "optimizer_restored": opt is not None,
    }


def verify_t033_checkpoints_bundle(
    *,
    ckpt_root: Path,
    expected_refs: Mapping[str, Mapping[str, Any]] = T033_V3B_U1024_EXPECTED_REFS,
    d_model: int = 256,
) -> dict[str, Any]:
    """Read-only SHA-256 + `V3b d_model=256` CPU state-load verification for all 3 T033 u1024 checkpoints."""
    import torch

    core_v1 = _load_t032_core()
    per_seed: dict[str, Any] = {}
    for s_str in sorted(expected_refs.keys(), key=lambda x: int(x)):
        ref = dict(expected_refs[s_str])
        model = core_v1.build_v3_ladder_model("v3b", d_model=int(d_model), dropout=0.0)
        opt, _, _ = create_t044_adamw(model, head_mode="local_only", lr=3e-5, weight_decay=1e-4)
        res = verify_and_restore_t033_checkpoint(
            ckpt_root=Path(ckpt_root),
            expected_ref=ref,
            model=model,
            opt=opt,
            expected_schedule_sha256=str(ref["schedule_sha256"]),
            device=torch.device("cpu"),
            require_exact_schedule_sha=True,
        )
        per_seed[s_str] = res
    return {
        "schema": T044_READBACK_RECEIPT_SCHEMA,
        "ok": True,
        "ckpt_root": str(ckpt_root),
        "d_model": int(d_model),
        "seeds_verified": sorted(per_seed.keys(), key=lambda x: int(x)),
        "per_seed": per_seed,
    }


def save_t044_checkpoint(
    *,
    out_root: Path,
    arm_key: str,
    seed: int,
    step: int,
    step_offset: int,
    arm_policy: str,
    head_mode: str,
    local_trained: bool,
    anchor_trained: bool,
    schedule_sha256: str,
    config_sha256: str,
    model: Any,
    opt: Any,
    lr_schedule: Any,
    rollout_pos: int,
    optimizer_just_reset: bool,
    device: Any,
) -> dict[str, Any]:
    """Atomically save full stage-aware T044 checkpoint (weights, AdamW, LR schedule, cursor, 4x RNG)."""
    import numpy as np
    import torch

    rel_dir = f"checkpoints/{arm_key}/seed_{seed}/u{step}"
    ckpt_dir = (out_root / rel_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    m_bytes = _serialize_cpu_state(_portable_model_state_dict(model))
    o_bytes = _serialize_cpu_state(_portable_opt_state_dict(opt))
    m_sha = atomic_write_bytes(ckpt_dir / "model_state.pt", m_bytes)
    o_sha = atomic_write_bytes(ckpt_dir / "adamw_state.pt", o_bytes)

    py_ver, py_inner, py_gauss = random.getstate()
    np_algo, np_keys, np_pos, np_hg, np_cached = np.random.get_state()
    torch_cpu_hex = bytes(torch.get_rng_state().cpu().tolist()).hex()
    cuda_rng_hex = None
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        idx = int(device.index if device.index is not None else torch.cuda.current_device())
        cuda_rng_hex = bytes(torch.cuda.get_rng_state(device=idx).cpu().tolist()).hex()

    last_reset = max((int(r["step_at_boundary"]) for r in lr_schedule.stage_transitions_executed), default=0)
    meta = {
        "schema": T044_CHECKPOINT_SCHEMA,
        "arm_key": str(arm_key),
        "seed": int(seed),
        "step": int(step),
        "step_offset": int(step_offset),
        "arm_policy": str(arm_policy),
        "head_mode": str(head_mode),
        "local_trained": bool(local_trained),
        "anchor_trained": bool(anchor_trained),
        "schedule_sha256": str(schedule_sha256),
        "config_sha256": str(config_sha256),
        "model_state_sha256": m_sha,
        "adamw_state_sha256": o_sha,
        "curriculum_state": {
            "stage": int(lr_schedule.current_stage),
            "last_step": int(lr_schedule.last_step),
            "optimizer_step_count": int(step) - int(last_reset),
            "optimizer_just_reset": bool(optimizer_just_reset),
            "current_lr": float(opt.param_groups[0]["lr"]),
            "lr_schedule": lr_schedule.state_dict(),
        },
        "sampler_state": {
            "schedule_sha256": str(schedule_sha256),
            "next_step_offset": int(step_offset),
            "next_global_step": int(step),
        },
        "rollout_state": {
            "rollout_pos": int(rollout_pos),
        },
        "rng": {
            "python_rng": {"version": int(py_ver), "state": list(py_inner), "gauss_next": py_gauss},
            "numpy_rng": {
                "algorithm": str(np_algo),
                "keys": [int(x) for x in np_keys.tolist()],
                "pos": int(np_pos),
                "has_gauss": int(np_hg),
                "cached_gaussian": float(np_cached),
            },
            "torch_cpu_rng_hex": torch_cpu_hex,
            "cuda_rng_hex": cuda_rng_hex,
        },
    }
    r_sha, _ = atomic_write_json(ckpt_dir / "rng_and_schedule_state.json", meta)
    manifest = {
        "schema": T044_CHECKPOINT_MANIFEST_SCHEMA,
        "checkpoint_schema": T044_CHECKPOINT_SCHEMA,
        "checkpoint_rel_dir": rel_dir,
        "arm_key": str(arm_key),
        "seed": int(seed),
        "step": int(step),
        "step_offset": int(step_offset),
        "schedule_sha256": str(schedule_sha256),
        "config_sha256": str(config_sha256),
        "files": {
            "model_state.pt": {"sha256": m_sha, "bytes": len(m_bytes)},
            "adamw_state.pt": {"sha256": o_sha, "bytes": len(o_bytes)},
            "rng_and_schedule_state.json": {"sha256": r_sha},
        },
    }
    man_sha, _ = atomic_write_json(ckpt_dir / "checkpoint_manifest.json", manifest)
    return {
        "checkpoint_rel_dir": rel_dir,
        "checkpoint_manifest_rel_path": f"{rel_dir}/checkpoint_manifest.json",
        "checkpoint_manifest_sha256": man_sha,
        "model_state_sha256": m_sha,
        "adamw_state_sha256": o_sha,
        "rng_and_schedule_sha256": r_sha,
        "step": int(step),
        "step_offset": int(step_offset),
    }


def restore_t044_checkpoint(
    *,
    out_root: Path,
    ckpt_ref: dict[str, Any],
    model: Any,
    opt: Any,
    lr_schedule: Any,
    expected_arm_key: str,
    expected_seed: int,
    expected_schedule_sha256: str,
    expected_config_sha256: str,
    device: Any,
) -> dict[str, Any]:
    """Fail-closed restore of T044 checkpoint preserving AdamW moments (0 extra optimizer resets)."""
    import numpy as np
    import torch

    ckpt_dir = (out_root / str(ckpt_ref["checkpoint_rel_dir"])).resolve()
    if out_root.resolve() not in ckpt_dir.parents:
        raise T044CheckpointError("T044 checkpoint path escapes out_root")

    man_bytes = _read_bounded_ckpt_file(ckpt_dir, out_root, "checkpoint_manifest.json", max_bytes=4 * 1024 * 1024)
    if sha256_bytes(man_bytes) != ckpt_ref["checkpoint_manifest_sha256"]:
        raise T044CheckpointError("T044 checkpoint_manifest.json SHA mismatch")
    man = strict_json_loads(man_bytes)
    if (
        man.get("schema") != T044_CHECKPOINT_MANIFEST_SCHEMA
        or man.get("arm_key") != expected_arm_key
        or int(man.get("seed", -1)) != int(expected_seed)
        or man.get("schedule_sha256") != expected_schedule_sha256
        or man.get("config_sha256") != expected_config_sha256
    ):
        raise T044CheckpointError("T044 checkpoint manifest binding mismatch")

    m_bytes = _read_bounded_ckpt_file(ckpt_dir, out_root, "model_state.pt")
    o_bytes = _read_bounded_ckpt_file(ckpt_dir, out_root, "adamw_state.pt")
    r_bytes = _read_bounded_ckpt_file(ckpt_dir, out_root, "rng_and_schedule_state.json", max_bytes=4 * 1024 * 1024)
    if (
        sha256_bytes(m_bytes) != ckpt_ref["model_state_sha256"]
        or sha256_bytes(o_bytes) != ckpt_ref["adamw_state_sha256"]
        or sha256_bytes(r_bytes) != ckpt_ref["rng_and_schedule_sha256"]
    ):
        raise T044CheckpointError("T044 persisted checkpoint file SHA mismatch")

    meta = strict_json_loads(r_bytes)
    if (
        meta.get("schema") != T044_CHECKPOINT_SCHEMA
        or meta.get("arm_key") != expected_arm_key
        or int(meta.get("seed", -1)) != int(expected_seed)
        or meta.get("schedule_sha256") != expected_schedule_sha256
        or meta.get("config_sha256") != expected_config_sha256
    ):
        raise T044CheckpointError("T044 checkpoint meta binding mismatch")

    model_sd = torch.load(io.BytesIO(m_bytes), map_location="cpu", weights_only=True)
    opt_sd = torch.load(io.BytesIO(o_bytes), map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.to(device=device) for k, v in model_sd.items()}, strict=True)

    remapped_state = {}
    for pid, st in opt_sd["state"].items():
        remapped_state[int(pid)] = {
            k: (v.to(device=device) if isinstance(v, torch.Tensor) and k != "step" else v)
            for k, v in st.items()
        }
    opt.load_state_dict({"state": remapped_state, "param_groups": opt_sd["param_groups"]})
    _ = _expected_active_adamw_pids(model, opt, head_mode=str(meta["head_mode"]))

    c_state = meta["curriculum_state"]
    lr_schedule.load_state_dict(c_state["lr_schedule"])
    rng = meta["rng"]
    py_r = rng["python_rng"]
    np_r = rng["numpy_rng"]
    random.setstate((int(py_r["version"]), tuple(int(x) for x in py_r["state"]), py_r["gauss_next"]))
    np.random.set_state(
        (
            str(np_r["algorithm"]),
            np.asarray(np_r["keys"], dtype=np.uint32),
            int(np_r["pos"]),
            int(np_r["has_gauss"]),
            float(np_r["cached_gaussian"]),
        )
    )
    cpu_t = torch.tensor(list(bytes.fromhex(rng["torch_cpu_rng_hex"])), dtype=torch.uint8, device="cpu")
    torch.set_rng_state(cpu_t)
    if getattr(device, "type", None) == "cuda" and rng.get("cuda_rng_hex") is not None:
        cuda_t = torch.tensor(list(bytes.fromhex(rng["cuda_rng_hex"])), dtype=torch.uint8, device="cpu")
        idx = int(device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.set_rng_state(cuda_t, device=idx)

    return {
        "restored_step": int(meta["step"]),
        "step_offset": int(meta["step_offset"]),
        "optimizer_step_count": int(c_state["optimizer_step_count"]),
        "optimizer_states_count": len(opt.state),
        "optimizer_just_reset": False,
        "sampler_next_step_offset": int(meta["sampler_state"]["next_step_offset"]),
        "rollout_pos": int(meta["rollout_state"]["rollout_pos"]),
    }


def write_t044_attempt_receipt(
    out_root: Path,
    *,
    attempt_id: str,
    nonce: str,
    attempt_index: int,
    resume_policy: str,
    status: str,
    config_sha256: str,
    manifest_sha256: str,
    parent_attempt_id: str | None = None,
    parent_nonce: str | None = None,
    resume_from_commit_sha256: str | None = None,
    cumulative_replay_updates: int = 0,
    reason: str | None = None,
) -> dict[str, Any]:
    """Persist durable attempt lifecycle receipt under out_root/attempts/."""
    rec = {
        "schema": T044_ATTEMPT_RECEIPT_SCHEMA,
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "attempt_id": str(attempt_id),
        "nonce": str(nonce),
        "attempt_index": int(attempt_index),
        "resume_policy": str(resume_policy),
        "status": str(status),
        "config_sha256": str(config_sha256),
        "manifest_sha256": str(manifest_sha256),
        "parent_attempt_id": parent_attempt_id,
        "parent_nonce": parent_nonce,
        "resume_from_commit_sha256": resume_from_commit_sha256,
        "cumulative_replay_updates": int(cumulative_replay_updates),
        "reason": reason,
    }
    p = Path(out_root) / "attempts" / f"attempt_{nonce}.json"
    sha, _ = atomic_write_json(p, sanitize_host_text_or_obj(rec))
    return {"path": str(p), "sha256": sha, "record": rec}


def write_t044_completed_arm_seed(
    out_root: Path,
    *,
    arm_key: str,
    seed: int,
    config_sha256: str,
    schedule_sha256: str,
    final_checkpoint_ref: dict[str, Any],
    arm_seed_result: dict[str, Any],
) -> dict[str, Any]:
    """Persist durable completed-arm receipt so subsequent resume attempts never restart completed arms."""
    rec = {
        "schema": T044_COMPLETED_ARM_SEED_SCHEMA,
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm_key": str(arm_key),
        "seed": int(seed),
        "config_sha256": str(config_sha256),
        "schedule_sha256": str(schedule_sha256),
        "final_checkpoint_ref": dict(final_checkpoint_ref),
        "arm_seed_result": dict(arm_seed_result),
    }
    p = Path(out_root) / "completed_arm_seeds" / f"{arm_key}__seed_{int(seed)}.json"
    sha, _ = atomic_write_json(p, sanitize_host_text_or_obj(rec))
    return {"path": str(p), "sha256": sha, "record": rec}


def load_t044_completed_arm_seeds(
    out_root: Path,
    *,
    expected_config_sha256: str,
    expected_schedule_shas: Mapping[str, str],
    verify_final_checkpoint_files: bool = True,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Load and cryptographically verify durable completed arm-seed receipts."""
    cdir = Path(out_root) / "completed_arm_seeds"
    out: dict[str, dict[int, dict[str, Any]]] = {}
    if not cdir.is_dir():
        return out
    root_res = Path(out_root).resolve()
    for fp in sorted(cdir.glob("*.json")):
        if fp.is_symlink():
            raise T044CheckpointError(f"Symlink forbidden in completed_arm_seeds: {fp}")
        doc = strict_json_loads(fp.read_bytes())
        if doc.get("schema") != T044_COMPLETED_ARM_SEED_SCHEMA:
            raise T044CheckpointError(f"Invalid completed_arm_seed schema: {fp.name}")
        if doc.get("config_sha256") != expected_config_sha256:
            raise T044CheckpointError(f"completed_arm_seed config SHA mismatch: {fp.name}")
        arm_key = str(doc["arm_key"])
        seed = int(doc["seed"])
        exp_sched = expected_schedule_shas.get(str(seed))
        if exp_sched is not None and doc.get("schedule_sha256") != exp_sched:
            raise T044CheckpointError(f"completed_arm_seed schedule SHA mismatch: {fp.name}")
        ckpt_ref = doc["final_checkpoint_ref"]
        if verify_final_checkpoint_files:
            ckpt_dir = (root_res / str(ckpt_ref["checkpoint_rel_dir"])).resolve()
            if root_res not in ckpt_dir.parents:
                raise T044CheckpointError(f"completed_arm_seed checkpoint escapes out_root: {fp.name}")
            man_b = _read_bounded_ckpt_file(ckpt_dir, root_res, "checkpoint_manifest.json", max_bytes=4 * 1024 * 1024)
            m_b = _read_bounded_ckpt_file(ckpt_dir, root_res, "model_state.pt")
            o_b = _read_bounded_ckpt_file(ckpt_dir, root_res, "adamw_state.pt")
            r_b = _read_bounded_ckpt_file(ckpt_dir, root_res, "rng_and_schedule_state.json", max_bytes=4 * 1024 * 1024)
            if (
                sha256_bytes(man_b) != ckpt_ref["checkpoint_manifest_sha256"]
                or sha256_bytes(m_b) != ckpt_ref["model_state_sha256"]
                or sha256_bytes(o_b) != ckpt_ref["adamw_state_sha256"]
                or sha256_bytes(r_b) != ckpt_ref["rng_and_schedule_sha256"]
            ):
                raise T044CheckpointError(f"completed_arm_seed final checkpoint corrupted on disk: {fp.name}")
        out.setdefault(arm_key, {})[seed] = dict(doc["arm_seed_result"])
    return out


def commit_t044_checkpoint_record(
    out_root: Path,
    *,
    attempt_id: str,
    nonce: str,
    attempt_index: int,
    arm_key: str,
    seed: int,
    step: int,
    ckpt_ref: dict[str, Any],
    cumulative_replay_updates: int,
    config_sha256: str,
    schedule_sha256: str,
) -> dict[str, Any]:
    """Append durable commit-chain record and atomically update CURRENT_COMMIT.json."""
    out_root = Path(out_root)
    cur_path = out_root / "CURRENT_COMMIT.json"
    prev_commit_sha = None
    if cur_path.is_file():
        prev_doc = strict_json_loads(cur_path.read_bytes())
        prev_commit_sha = str(prev_doc.get("commit_sha256") or "") or None
    payload = {
        "schema": T044_COMMIT_CHAIN_SCHEMA,
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "attempt_id": str(attempt_id),
        "nonce": str(nonce),
        "attempt_index": int(attempt_index),
        "arm_key": str(arm_key),
        "seed": int(seed),
        "step": int(step),
        "config_sha256": str(config_sha256),
        "schedule_sha256": str(schedule_sha256),
        "prev_commit_sha256": prev_commit_sha,
        "cumulative_replay_updates": int(cumulative_replay_updates),
        "checkpoint_ref": dict(ckpt_ref),
    }
    commit_sha = sha256_json(payload)
    full_rec = dict(payload)
    full_rec["commit_sha256"] = commit_sha
    commit_file = out_root / "commits" / f"commit_{arm_key}_s{int(seed)}_u{int(step):04d}_{nonce}.json"
    atomic_write_json(commit_file, sanitize_host_text_or_obj(full_rec))
    atomic_write_json(cur_path, sanitize_host_text_or_obj(full_rec))
    return full_rec


def write_t044_stop_for_ds_lock(
    out_root: Path,
    *,
    reason: str,
    attempt_index: int,
    nonce: str,
    cumulative_replay_updates: int,
) -> Path:
    """Write fail-closed STOP_FOR_DS_LOCK.json preventing silent retries after limit breach."""
    p = Path(out_root) / "STOP_FOR_DS_LOCK.json"
    doc = {
        "schema": T044_STOP_LOCK_SCHEMA,
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "locked": True,
        "reason": str(reason),
        "attempt_index": int(attempt_index),
        "nonce": str(nonce),
        "cumulative_replay_updates": int(cumulative_replay_updates),
    }
    atomic_write_json(p, sanitize_host_text_or_obj(doc))
    return p


def analyze_t044_telemetry_for_resume(
    out_root: Path,
    *,
    ckpt_step_by_arm_seed: Mapping[tuple[str, int], int] | None = None,
) -> dict[str, Any]:
    """Inspect raw_step_telemetry.jsonl to compute executed step keys and cumulative replay count."""
    tpath = Path(out_root) / "raw_step_telemetry.jsonl"
    seen_steps: set[tuple[str, int, int]] = set()
    executed_counts_by_arm_seed: dict[tuple[str, int], int] = {}
    replay_events_recorded = 0
    if not tpath.is_file():
        return {
            "seen_step_keys": seen_steps,
            "executed_counts_by_arm_seed": executed_counts_by_arm_seed,
            "replay_events_recorded": 0,
            "pending_uncommitted_replay_updates": 0,
        }
    for raw_line in tpath.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        ev = strict_json_loads(line)
        key = (str(ev["arm_key"]), int(ev["seed"]), int(ev["global_step"]))
        if key in seen_steps or bool(ev.get("is_replay", False)):
            replay_events_recorded += 1
        seen_steps.add(key)
        pair = (str(ev["arm_key"]), int(ev["seed"]))
        executed_counts_by_arm_seed[pair] = max(executed_counts_by_arm_seed.get(pair, 0), int(ev["global_step"]))

    pending_replay = 0
    if ckpt_step_by_arm_seed is not None:
        for (ak, sd), ckpt_step in ckpt_step_by_arm_seed.items():
            max_seen = max((gs for (sak, ssd, gs) in seen_steps if sak == ak and ssd == sd), default=int(ckpt_step))
            if max_seen > int(ckpt_step):
                pending_replay += int(max_seen - int(ckpt_step))
    return {
        "seen_step_keys": seen_steps,
        "executed_counts_by_arm_seed": executed_counts_by_arm_seed,
        "replay_events_recorded": int(replay_events_recorded),
        "pending_uncommitted_replay_updates": int(pending_replay),
    }


def load_and_verify_t044_resume_state(
    out_root: Path,
    *,
    manifest_doc: Mapping[str, Any],
    cfg: UnifiedTrainerConfig,
    config_sha256: str,
    schedule_shas_by_seed: Mapping[str, str],
) -> dict[str, Any]:
    """Fail-closed resume state loader binding CURRENT_COMMIT.json, completed_arm_seeds, nonce custody & replay budget."""
    out_root = Path(out_root)
    stop_lock = out_root / "STOP_FOR_DS_LOCK.json"
    if stop_lock.exists():
        raise T044ExecutionAuthError("STOP_FOR_DS_LOCK_ACTIVE: manual DS review required before any execution")

    attempt_idx = _require_exact_int(manifest_doc.get("attempt_index"), "manifest.attempt_index", minimum=1, maximum=8)
    if attempt_idx > int(cfg.max_attempts):
        write_t044_stop_for_ds_lock(
            out_root,
            reason=f"MAX_ATTEMPTS_EXCEEDED:{attempt_idx}>{cfg.max_attempts}",
            attempt_index=attempt_idx,
            nonce=str(manifest_doc.get("nonce", "")),
            cumulative_replay_updates=0,
        )
        raise T044ExecutionAuthError(f"Attempt index {attempt_idx} exceeds max_attempts={cfg.max_attempts}")

    resume_policy = str(manifest_doc["resume_policy"])
    cur_commit_path = out_root / "CURRENT_COMMIT.json"
    completed = load_t044_completed_arm_seeds(
        out_root,
        expected_config_sha256=config_sha256,
        expected_schedule_shas=schedule_shas_by_seed,
        verify_final_checkpoint_files=True,
    )

    if resume_policy == "FRESH_ONLY":
        if cur_commit_path.exists() or any(completed.values()):
            raise T044ExecutionAuthError("FRESH_ONLY rejected non-empty CURRENT_COMMIT or completed_arm_seeds")
        return {
            "resume_policy": "FRESH_ONLY",
            "attempt_index": attempt_idx,
            "precompleted_checkpoints": {},
            "resume_target_arm": None,
            "resume_target_seed": None,
            "resume_checkpoint_ref": None,
            "prior_commit_sha256": None,
            "prior_replay_updates_total": 0,
            "expected_pending_replay_updates": 0,
            "seen_step_keys": set(),
        }

    if not cur_commit_path.is_file():
        raise T044ExecutionAuthError("RESUME_LAST_ONLY requires existing CURRENT_COMMIT.json")
    cur_commit = strict_json_loads(cur_commit_path.read_bytes())
    if cur_commit.get("schema") != T044_COMMIT_CHAIN_SCHEMA or cur_commit.get("config_sha256") != config_sha256:
        raise T044ExecutionAuthError("CURRENT_COMMIT.json schema or config SHA mismatch")
    payload_wo_sha = {k: v for k, v in cur_commit.items() if k != "commit_sha256"}
    if sha256_json(payload_wo_sha) != cur_commit.get("commit_sha256"):
        raise T044ExecutionAuthError("CURRENT_COMMIT.json self-hash mismatch")
    if cur_commit.get("commit_sha256") != manifest_doc.get("resume_from_commit_sha256"):
        raise T044ExecutionAuthError("manifest.resume_from_commit_sha256 does not match CURRENT_COMMIT.json")

    parent_nonce = str(manifest_doc.get("parent_nonce", ""))
    parent_receipt_path = out_root / "attempts" / f"attempt_{parent_nonce}.json"
    if parent_receipt_path.is_file():
        p_doc = strict_json_loads(parent_receipt_path.read_bytes())
        if p_doc.get("status") != "ABORTED":
            raise T044ExecutionAuthError(f"Parent attempt {parent_nonce} has status={p_doc.get('status')!r}, expected 'ABORTED'")

    target_arm = str(cur_commit["arm_key"])
    target_seed = int(cur_commit["seed"])
    target_step = int(cur_commit["step"])
    prior_replay = int(cur_commit.get("cumulative_replay_updates", 0))

    already_completed_target = target_seed in completed.get(target_arm, {})
    ckpt_map = {} if already_completed_target else {(target_arm, target_seed): target_step}
    tel = analyze_t044_telemetry_for_resume(out_root, ckpt_step_by_arm_seed=ckpt_map)
    recorded_replay = max(prior_replay, int(tel["replay_events_recorded"]))
    projected_total_replay = recorded_replay + int(tel["pending_uncommitted_replay_updates"])
    if projected_total_replay > int(cfg.max_physical_replay_updates_total):
        write_t044_stop_for_ds_lock(
            out_root,
            reason=(
                f"REPLAY_BUDGET_EXCEEDED:{projected_total_replay}>"
                f"{int(cfg.max_physical_replay_updates_total)}"
            ),
            attempt_index=attempt_idx,
            nonce=str(manifest_doc.get("nonce", "")),
            cumulative_replay_updates=projected_total_replay,
        )
        raise T044ExecutionAuthError(
            f"Projected cumulative replay updates {projected_total_replay} exceed "
            f"max_physical_replay_updates_total={cfg.max_physical_replay_updates_total}"
        )

    return {
        "resume_policy": "RESUME_LAST_ONLY",
        "attempt_index": attempt_idx,
        "precompleted_checkpoints": completed,
        "resume_target_arm": None if already_completed_target else target_arm,
        "resume_target_seed": None if already_completed_target else target_seed,
        "resume_checkpoint_ref": None if already_completed_target else dict(cur_commit["checkpoint_ref"]),
        "prior_commit_sha256": str(cur_commit["commit_sha256"]),
        "prior_replay_updates_total": int(recorded_replay),
        "expected_pending_replay_updates": int(tel["pending_uncommitted_replay_updates"]),
        "seen_step_keys": set(tel["seen_step_keys"]),
    }


def build_phase2_rollout_eval_suite(
    video_ids: Sequence[str],
    frames_by_id: dict[str, list[int]],
) -> list[dict[str, Any]]:
    """Build fixed 6-cell Phase II rollout evaluation suite R1..R6 per video (equal cell weights, 100% feasible n>=16)."""
    core_v1 = _load_t032_core()
    items: list[dict[str, Any]] = []
    for vid in sorted(str(v) for v in video_ids):
        ids_frames = frames_by_id[vid]
        n_frames = len(ids_frames)
        if n_frames < 16:
            raise ValueError(f"Video {vid} has {n_frames} < 16 frames")
        last = n_frames - 1

        s_r2 = max(2, min(last - 2, round(0.25 * last)))
        s_r3 = max(3, min(last - 2, round(0.40 * last)))
        s_r5 = max(2, min(last - 4, round(0.20 * last)))
        s_r6 = max(4, min(last - 4, round(0.35 * last)))

        r1_tgts = [max(1, min(last - 1, round(0.25 * last))), max(2, min(last, round(0.55 * last)))]
        if r1_tgts[1] <= r1_tgts[0]:
            r1_tgts[1] = r1_tgts[0] + 1
        r2_step1 = max(s_r2 + 1, min(last - 1, round(0.55 * last)))
        r2_tgts = [r2_step1, max(r2_step1 + 1, min(last, round(0.80 * last)))]
        r3_tgts = [s_r3 + max(1, (last - s_r3) // 2), last]
        if r3_tgts[1] <= r3_tgts[0]:
            r3_tgts[0] = last - 1

        def _evenly_spaced_4(lo_excl: int, hi_incl: int) -> list[int]:
            span = hi_incl - lo_excl
            assert span >= 4
            out: list[int] = []
            prev = lo_excl
            for idx in range(1, 5):
                rem = 4 - idx
                ideal = int(round(lo_excl + (idx / 4.0) * span))
                cand = max(prev + 1, min(hi_incl - rem, ideal))
                out.append(cand)
                prev = cand
            out[-1] = hi_incl
            return out

        r4_tgts = _evenly_spaced_4(0, last)
        r5_tgts = _evenly_spaced_4(s_r5, min(last, max(s_r5 + 4, round(0.90 * last))))
        r6_tgts = _evenly_spaced_4(s_r6, last)

        specs = [
            ("R1", 2, "anchor_only", "dense", [0], r1_tgts),
            ("R2", 2, "has_prev", "dense", core_v1._dense_causal_prefix(s_r2, 8), r2_tgts),
            ("R3", 2, "has_prev", "sparse", sorted({0, max(1, s_r3 // 2), s_r3}), r3_tgts),
            ("R4", 4, "anchor_only", "dense", [0], r4_tgts),
            ("R5", 4, "has_prev", "dense", core_v1._dense_causal_prefix(s_r5, 8), r5_tgts),
            ("R6", 4, "has_prev", "sparse", sorted({0, max(1, s_r6 // 2), s_r6}), r6_tgts),
        ]
        for cell_id, k_steps, hmode, spacing, pref_ords, tgt_ords in specs:
            assert len(tgt_ords) == k_steps and tgt_ords == sorted(set(tgt_ords))
            assert pref_ords[0] == 0 and tgt_ords[0] > pref_ords[-1] and tgt_ords[-1] <= last
            coords = []
            hzs = []
            cur = pref_ords[-1]
            for t_o in tgt_ords:
                coords.append(core_v1.schedule_coords_5tuple(n_frames, cur, t_o))
                hzs.append(core_v1.horizon_from_ordinals(cur, t_o, n_frames))
                cur = t_o
            items.append(
                {
                    "id_movi": vid,
                    "n_frames": n_frames,
                    "cell_id": cell_id,
                    "k_steps": k_steps,
                    "history_mode": hmode,
                    "spacing": spacing,
                    "start_ordinal": int(pref_ords[-1]),
                    "prefix_ordinals": [int(x) for x in pref_ords],
                    "target_ordinals": [int(x) for x in tgt_ords],
                    "transitions_coords": coords,
                    "horizons": hzs,
                    "overall_horizon": core_v1.horizon_from_ordinals(pref_ords[-1], tgt_ords[-1], n_frames),
                }
            )
    return items


def compute_iterated_c3_rollout(item: dict[str, Any], *, tensors_by_id: dict[str, Any]) -> dict[str, Any]:
    """Iterated frozen C3 rollout when legal (`has_prev`); explicitly reports Persistence degeneracy on `anchor_only`."""
    core_v1 = _load_t032_core()
    vid = str(item["id_movi"])
    _, img_f32, unc_f32, _ = tensors_by_id[vid]
    e0 = img_f32[0:1]
    z0 = unc_f32
    pref = item["prefix_ordinals"]
    tgts = item["target_ordinals"]
    start_ord = int(pref[-1])
    z_start = z0 + (img_f32[start_ord : start_ord + 1] - e0)

    if item["history_mode"] == "anchor_only":
        preds = [z_start.clone() for _ in tgts]
        return {
            "legal_comparable_c3": True,
            "c3_degenerate_to_persistence": True,
            "c3_note": "anchor_only has cur_ord==0 so frozen C3 returns exact Persistence delta=0",
            "preds": preds,
        }

    prev_z = z0 + (img_f32[int(pref[-2]) : int(pref[-2]) + 1] - e0)
    prev_ord = int(pref[-2])
    cur_z = z_start.clone()
    cur_ord = start_ord
    preds = []
    for t_o in tgts:
        d = core_v1.compute_frozen_c3_delta(cur_z, prev_z, cur_ord=cur_ord, prev_ord=prev_ord, tgt_ord=int(t_o))
        nxt = cur_z + d
        preds.append(nxt)
        prev_z, prev_ord = cur_z, cur_ord
        cur_z, cur_ord = nxt, int(t_o)
    return {
        "legal_comparable_c3": True,
        "c3_degenerate_to_persistence": False,
        "c3_note": "legal iterated C3 extrapolation from causal observed prefix",
        "preds": preds,
    }


def _model_param_digest(model: Any) -> str:
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def score_phase2_rollout_suite(
    model: Any,
    rollout_specs: Sequence[dict[str, Any]],
    *,
    tensors_by_id: dict[str, Any],
    head_mode: str = "local_only",
    local_trained: bool = True,
    anchor_trained: bool = False,
    history_cap: int = 16,
    huber_beta: float = 0.05,
    device: Any | None = None,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Evaluate BOTH A0 & A1 under identical closed-loop free rollout + two-component static/false-motion control."""
    import torch
    import torch.nn.functional as F

    if head_mode not in ("local_only", "anchor_only", "local_and_anchor", "hybrid"):
        raise T044ConfigError(f"Unsupported head_mode in rollout suite: {head_mode!r}")
    if head_mode in ("local_only", "local_and_anchor", "hybrid") and not local_trained:
        raise T044ConfigError(f"Untrained local head cannot be scored in rollout suite for head_mode={head_mode!r}")
    if head_mode in ("anchor_only", "local_and_anchor", "hybrid") and not anchor_trained:
        raise T044ConfigError(f"Untrained anchor/hybrid head cannot be scored in rollout suite for head_mode={head_mode!r}")
    if head_mode == "hybrid":
        _load_t032_core().validate_hybrid_preconditions(head_mode=head_mode, local_trained=local_trained, anchor_trained=anchor_trained)
    if not rollout_specs:
        raise T044ConfigError("rollout_specs must be non-empty")

    was_training = bool(model.training)
    pre_digest = _model_param_digest(model)
    model.eval()
    try:
        endpoint_by_vid: dict[str, list[float]] = {}
        persist_end_by_vid: dict[str, list[float]] = {}
        c3_end_by_vid: dict[str, list[float]] = {}
        c3_has_prev_end_by_vid: dict[str, list[float]] = {}
        endpoint_has_prev_by_vid: dict[str, list[float]] = {}

        by_cell_end: dict[str, list[float]] = {}
        by_k_end: dict[int, list[float]] = {2: [], 4: []}
        by_k_step_errs: dict[int, dict[int, list[float]]] = {2: {1: [], 2: []}, 4: {1: [], 2: [], 3: [], 4: []}}
        by_k_cum_errs: dict[int, list[float]] = {2: [], 4: []}
        by_hz_end: dict[str, list[float]] = {"near": [], "mid": [], "far": []}

        drift_abs_deltas: list[float] = []
        drift_ratios: list[float] = []
        drift_denom_total = 0
        drift_denom_nonzero = 0

        cos_vals: list[float] = []
        norm_ratio_vals: list[float] = []
        false_motion_norms: list[float] = []
        real_item_motion_records: list[tuple[float, str, str, float, float, float]] = []

        static_zero_probe_norms: list[float] = []
        static_rollout_k2_norms: list[float] = []
        static_rollout_k4_norms: list[float] = []
        static_rollout_k4_sl1s: list[float] = []
        static_probe_seen_vids: set[str] = set()

        hm_end_errs: list[float] = []
        hm_base_errs: list[float] = []

        with torch.no_grad():
            for sp in rollout_specs:
                vid = str(sp["id_movi"])
                _, img_f32, unc_f32, th_f32 = tensors_by_id[vid]
                it = build_rollout_item_tensors(sp, image_f32=img_f32, unclip_f32=unc_f32, text_hidden_f32=th_f32)

                # Common free-rollout evaluation policy applied identically to both A0 and A1 (zero future GT leak).
                fwd = run_unified_forward_rollout(
                    model,
                    [it],
                    arm_policy="a1_stage3_detached_closed_loop",
                    head_mode=head_mode,
                    history_cap=history_cap,
                    huber_beta=huber_beta,
                    device=device,
                )
                preds = fwd["preds_integrated"][0]
                tgts = fwd["target_latents_proxy"][0]
                k_steps = int(sp["k_steps"])
                z_start = it["causal_prefix_inputs"]["current_latent"].to(device=preds.device)

                step_sl1s = [
                    float(F.smooth_l1_loss(preds[k : k + 1], tgts[k : k + 1], reduction="mean", beta=huber_beta).item())
                    for k in range(k_steps)
                ]
                end_sl1 = step_sl1s[-1]
                cum_sl1 = sum(step_sl1s) / float(k_steps)
                pers_sl1 = float(F.smooth_l1_loss(z_start, tgts[-1:], reduction="mean", beta=huber_beta).item())
                c3_info = compute_iterated_c3_rollout(sp, tensors_by_id=tensors_by_id)
                c3_pred_last = c3_info["preds"][-1].to(device=preds.device)
                c3_sl1 = float(F.smooth_l1_loss(c3_pred_last, tgts[-1:], reduction="mean", beta=huber_beta).item())

                endpoint_by_vid.setdefault(vid, []).append(end_sl1)
                persist_end_by_vid.setdefault(vid, []).append(pers_sl1)
                c3_end_by_vid.setdefault(vid, []).append(c3_sl1)
                if sp["history_mode"] == "has_prev":
                    c3_has_prev_end_by_vid.setdefault(vid, []).append(c3_sl1)
                    endpoint_has_prev_by_vid.setdefault(vid, []).append(end_sl1)

                by_cell_end.setdefault(str(sp["cell_id"]), []).append(end_sl1)
                by_k_end[k_steps].append(end_sl1)
                for k_i, val in enumerate(step_sl1s, start=1):
                    by_k_step_errs[k_steps][k_i].append(val)
                by_k_cum_errs[k_steps].append(cum_sl1)
                by_hz_end[str(sp["overall_horizon"])].append(end_sl1)

                drift_abs_deltas.append(end_sl1 - step_sl1s[0])
                drift_denom_total += 1
                if step_sl1s[0] > eps:
                    drift_denom_nonzero += 1
                    drift_ratios.append((end_sl1 - step_sl1s[0]) / step_sl1s[0])

                d_pred = preds[-1:] - z_start
                d_gt = tgts[-1:] - z_start
                pn = float(torch.linalg.vector_norm(d_pred, dim=-1).item())
                gn = float(torch.linalg.vector_norm(d_gt, dim=-1).item())
                if gn > eps:
                    norm_ratio_vals.append(pn / gn)
                    if pn > eps:
                        cos_vals.append(float(F.cosine_similarity(d_pred, d_gt, dim=-1, eps=eps).item()))
                else:
                    false_motion_norms.append(pn)
                real_item_motion_records.append((gn, vid, str(sp["cell_id"]), end_sl1, pers_sl1, pn))

                # Component A.1: static zero-step probe on anchor state (0 transition)
                inp = it["causal_prefix_inputs"]
                out_stat = model(
                    anchor_latent=inp["anchor_latent"].to(device=preds.device),
                    current_latent=inp["anchor_latent"].to(device=preds.device),
                    history_latents=inp["anchor_latent"].unsqueeze(1).to(device=preds.device) if getattr(model, "uses_trajectory", True) else None,
                    history_progress=torch.zeros((1, 1), dtype=torch.float32, device=preds.device) if getattr(model, "uses_trajectory", True) else None,
                    history_valid_mask=torch.ones((1, 1), dtype=torch.bool, device=preds.device) if getattr(model, "uses_trajectory", True) else None,
                    text_hidden_states=inp["text_hidden_states"].to(device=preds.device) if getattr(model, "uses_semantic", True) else None,
                    text_valid_mask=inp["text_valid_mask"].to(device=preds.device) if getattr(model, "uses_semantic", True) else None,
                    transition=torch.zeros((1, 5), dtype=torch.float32, device=preds.device),
                    mode="local" if head_mode in ("local_only", "local_and_anchor") else ("anchor" if head_mode == "anchor_only" else "hybrid"),
                )
                stat_d = out_stat["delta_anchor"] if head_mode == "anchor_only" else out_stat["delta_local"]
                static_zero_probe_norms.append(float(torch.linalg.vector_norm(stat_d, dim=-1).item()))

                # Component A.2: constant-history K=2 (R2) and K=4 (R5) free-rollout probe on frozen frame_0
                if sp["cell_id"] in ("R2", "R5"):
                    stat_img = img_f32[0:1].expand(int(sp["n_frames"]), 1280).contiguous()
                    stat_it = build_rollout_item_tensors(sp, image_f32=stat_img, unclip_f32=unc_f32, text_hidden_f32=th_f32)
                    stat_fwd = run_unified_forward_rollout(
                        model,
                        [stat_it],
                        arm_policy="a1_stage3_detached_closed_loop",
                        head_mode=head_mode,
                        history_cap=history_cap,
                        huber_beta=huber_beta,
                        device=device,
                    )
                    z0_dev = stat_it["causal_prefix_inputs"]["anchor_latent"].to(device=preds.device)
                    stat_end_pred = stat_fwd["preds_integrated"][0, -1:]
                    stat_drift_norm = float(torch.linalg.vector_norm(stat_end_pred - z0_dev, dim=-1).item())
                    stat_drift_sl1 = float(F.smooth_l1_loss(stat_end_pred, z0_dev, reduction="mean", beta=huber_beta).item())
                    if sp["cell_id"] == "R2":
                        static_rollout_k2_norms.append(stat_drift_norm)
                    else:
                        static_rollout_k4_norms.append(stat_drift_norm)
                        static_rollout_k4_sl1s.append(stat_drift_sl1)
                    static_probe_seen_vids.add(vid)

                if sp["history_mode"] == "has_prev":
                    hm_sp_it = {
                        **it,
                        "causal_prefix_inputs": {
                            **inp,
                            "prefix_latents": inp["current_latent"].unsqueeze(1).clone(),
                            "prefix_progress": inp["prefix_progress"][:, -1:].clone(),
                        },
                    }
                    hm_fwd = run_unified_forward_rollout(
                        model,
                        [hm_sp_it],
                        arm_policy="a1_stage3_detached_closed_loop",
                        head_mode=head_mode,
                        history_cap=history_cap,
                        huber_beta=huber_beta,
                        device=device,
                    )
                    hm_end_errs.append(float(F.smooth_l1_loss(hm_fwd["preds_integrated"][0, -1:], tgts[-1:], reduction="mean", beta=huber_beta).item()))
                    hm_base_errs.append(end_sl1)
    finally:
        model.train(was_training)

    if _model_param_digest(model) != pre_digest:
        raise T044ConfigError("Rollout suite evaluation mutated model parameters")

    # Component B: deterministic bottom-decile (p10) real-corpus low-motion stratum control
    real_sorted = sorted(real_item_motion_records, key=lambda r: (r[0], r[1], r[2]))
    k_p10 = max(1, int(math.ceil(0.10 * len(real_sorted))))
    p10_slice = real_sorted[:k_p10]
    p10_thresh = float(p10_slice[-1][0])

    pv_map = {v: sum(xs) / float(len(xs)) for v, xs in sorted(endpoint_by_vid.items())}
    pers_pv = {v: sum(xs) / float(len(xs)) for v, xs in sorted(persist_end_by_vid.items())}
    c3_pv = {v: sum(xs) / float(len(xs)) for v, xs in sorted(c3_end_by_vid.items())}
    c3_hp_pv = {v: sum(xs) / float(len(xs)) for v, xs in sorted(c3_has_prev_end_by_vid.items())}
    hp_pv = {v: sum(xs) / float(len(xs)) for v, xs in sorted(endpoint_has_prev_by_vid.items())}

    sorted_zero_norms = sorted(static_zero_probe_norms)
    p95_idx = min(len(sorted_zero_norms) - 1, int(math.floor(0.95 * (len(sorted_zero_norms) - 1))))

    out = {
        "common_free_rollout_contract": COMMON_FREE_ROLLOUT_CONTRACT_ID,
        "static_false_motion_contract": STATIC_FALSE_MOTION_CONTRACT_ID,
        "eval_rollout_policy": "common_closed_loop_free_rollout",
        "future_gt_injected_into_eval_history": False,
        "primary_endpoint_sl1_macro": sum(pv_map.values()) / float(len(pv_map)),
        "per_video_endpoint_sl1": pv_map,
        "persistence_endpoint_sl1_macro": sum(pers_pv.values()) / float(len(pers_pv)),
        "persistence_per_video_endpoint_sl1": pers_pv,
        "c3_all_cells_endpoint_sl1_macro": sum(c3_pv.values()) / float(len(c3_pv)),
        "c3_has_prev_endpoint_sl1_macro": (sum(c3_hp_pv.values()) / float(len(c3_hp_pv))) if c3_hp_pv else None,
        "c3_has_prev_per_video_endpoint_sl1": c3_hp_pv,
        "model_has_prev_endpoint_sl1_macro": (sum(hp_pv.values()) / float(len(hp_pv))) if hp_pv else None,
        "model_has_prev_per_video_endpoint_sl1": hp_pv,
        "c3_anchor_only_note": "anchor_only has zero prior history so C3 equals Persistence delta=0 on R1/R4; separate has_prev C3 reported cleanly",
        "by_cell_endpoint_sl1": {k: sum(v) / float(len(v)) for k, v in sorted(by_cell_end.items())},
        "by_k_endpoint_sl1": {str(k): (sum(v) / float(len(v)) if v else None) for k, v in sorted(by_k_end.items())},
        "by_k_step_sl1": {str(k): {str(sk): (sum(sv) / float(len(sv)) if sv else None) for sk, sv in sorted(smap.items())} for k, smap in sorted(by_k_step_errs.items())},
        "by_k_cumulative_sl1": {str(k): (sum(v) / float(len(v)) if v else None) for k, v in sorted(by_k_cum_errs.items())},
        "by_horizon_endpoint_sl1": {h: (sum(v) / float(len(v)) if v else None) for h, v in by_hz_end.items()},
        "drift_increment_abs_mean": sum(drift_abs_deltas) / float(len(drift_abs_deltas)),
        "drift_increment_rel_mean_defined": (sum(drift_ratios) / float(len(drift_ratios))) if drift_ratios else None,
        "drift_nonzero_denom_coverage": {"nonzero": drift_denom_nonzero, "total": drift_denom_total},
        "direction_cosine_mean": (sum(cos_vals) / float(len(cos_vals))) if cos_vals else None,
        "direction_norm_ratio_mean": (sum(norm_ratio_vals) / float(len(norm_ratio_vals))) if norm_ratio_vals else None,
        "cosine_coverage_count": len(cos_vals),
        "false_no_motion_gt_zero_count": len(false_motion_norms),
        "false_no_motion_pred_norm_mean": (sum(false_motion_norms) / float(len(false_motion_norms))) if false_motion_norms else None,
        "static_zero_step_probe_norm_mean": sum(static_zero_probe_norms) / float(len(static_zero_probe_norms)),
        "static_zero_step_probe_norm_p95": sorted_zero_norms[p95_idx],
        "static_zero_step_probe_norm_max": sorted_zero_norms[-1],
        "static_rollout_k2_drift_norm_mean": (sum(static_rollout_k2_norms) / float(len(static_rollout_k2_norms))) if static_rollout_k2_norms else None,
        "static_rollout_k4_drift_norm_mean": (sum(static_rollout_k4_norms) / float(len(static_rollout_k4_norms))) if static_rollout_k4_norms else None,
        "static_rollout_k4_sl1_mean": (sum(static_rollout_k4_sl1s) / float(len(static_rollout_k4_sl1s))) if static_rollout_k4_sl1s else None,
        "static_rollout_video_count": len(static_probe_seen_vids),
        "low_motion_p10_count": len(p10_slice),
        "low_motion_p10_gt_norm_threshold": p10_thresh,
        "low_motion_p10_endpoint_sl1_mean": sum(r[3] for r in p10_slice) / float(len(p10_slice)),
        "low_motion_p10_persistence_sl1_mean": sum(r[4] for r in p10_slice) / float(len(p10_slice)),
        "low_motion_p10_pred_norm_mean": sum(r[5] for r in p10_slice) / float(len(p10_slice)),
        "has_prev_history_masking_delta": (
            (sum(hm_end_errs) / float(len(hm_end_errs))) - (sum(hm_base_errs) / float(len(hm_base_errs)))
            if hm_end_errs
            else None
        ),
        "anchor_status": "TRAINED" if anchor_trained else "UNTRAINED_DIAGNOSTIC_ONLY",
        "probe64_role": PROBE64_ROLE,
    }
    assert_all_finite_metrics(out, path="score_phase2_rollout_suite")
    return out


def evaluate_phase2_decision_and_guardrails(
    *,
    a1_rollout_by_seed: dict[int, dict[str, Any]],
    a0_rollout_by_seed: dict[int, dict[str, Any]],
    a1_local_by_seed: dict[int, dict[str, Any]],
    a0_local_by_seed: dict[int, dict[str, Any]],
    hold_local_per_video: Mapping[str, float] | None = None,
    c3_local_per_video: Mapping[str, float] | None = None,
    guardrails: Mapping[str, Any] = RESOLVED_PHASE2_GUARDRAILS_V2,
) -> dict[str, Any]:
    """Run seed-pooled paired video bootstrap and apply preregistered A1 vs A0 decision, guardrails & practical gates."""
    core_v1 = _load_t032_core()
    seeds = sorted(a1_rollout_by_seed.keys())
    if not seeds or seeds != sorted(a0_rollout_by_seed.keys()):
        raise T044ConfigError("Mismatched seed sets between A1 and A0 rollout evaluations")
    vids = sorted(a1_rollout_by_seed[seeds[0]]["per_video_endpoint_sl1"].keys())

    # Assert common free-rollout contract on every seed of both arms
    for arm_lbl, arm_map in (("A0", a0_rollout_by_seed), ("A1", a1_rollout_by_seed)):
        for s in seeds:
            rdoc = arm_map[s]
            if rdoc.get("eval_rollout_policy") != "common_closed_loop_free_rollout" or rdoc.get("future_gt_injected_into_eval_history") is not False:
                raise T044ConfigError(f"Common free-rollout contract violated on {arm_lbl} seed {s}")

    def _pool(seed_map: dict[int, dict[str, Any]], key: str) -> dict[str, float]:
        return {v: sum(float(seed_map[s][key][v]) for s in seeds) / float(len(seeds)) for v in vids}

    a1_roll_pv = _pool(a1_rollout_by_seed, "per_video_endpoint_sl1")
    a0_roll_pv = _pool(a0_rollout_by_seed, "per_video_endpoint_sl1")
    pers_pv = {v: float(a0_rollout_by_seed[seeds[0]]["persistence_per_video_endpoint_sl1"][v]) for v in vids}

    hp_vids = sorted(a1_rollout_by_seed[seeds[0]].get("model_has_prev_per_video_endpoint_sl1", {}).keys())
    a1_hp_pv = (
        {v: sum(float(a1_rollout_by_seed[s]["model_has_prev_per_video_endpoint_sl1"][v]) for s in seeds) / float(len(seeds)) for v in hp_vids}
        if hp_vids
        else {}
    )
    c3_hp_pv = (
        {v: float(a0_rollout_by_seed[seeds[0]]["c3_has_prev_per_video_endpoint_sl1"][v]) for v in hp_vids}
        if hp_vids
        else {}
    )

    a1_loc_pv = {
        v: sum(float(a1_local_by_seed[s]["primary_balanced_eval_v1"]["local_sl1_per_video"][v]) for s in seeds) / float(len(seeds))
        for v in vids
    }
    a0_loc_pv = {
        v: sum(float(a0_local_by_seed[s]["primary_balanced_eval_v1"]["local_sl1_per_video"][v]) for s in seeds) / float(len(seeds))
        for v in vids
    }

    boot_roll = core_v1.canonical_paired_video_bootstrap(a1_roll_pv, a0_roll_pv, vids)
    boot_loc = core_v1.canonical_paired_video_bootstrap(a1_loc_pv, a0_loc_pv, vids)
    boot_vs_pers = core_v1.canonical_paired_video_bootstrap(a1_roll_pv, pers_pv, vids)
    boot_vs_c3_hp = core_v1.canonical_paired_video_bootstrap(a1_hp_pv, c3_hp_pv, hp_vids) if hp_vids else None

    if hold_local_per_video is not None and c3_local_per_video is not None:
        hold_pv_map = {v: float(hold_local_per_video[v]) for v in vids}
        c3_pv_map = {v: float(c3_local_per_video[v]) for v in vids}
        boot_loc_vs_hold = core_v1.canonical_paired_video_bootstrap(a1_loc_pv, hold_pv_map, vids)
        boot_loc_vs_c3 = core_v1.canonical_paired_video_bootstrap(a1_loc_pv, c3_pv_map, vids)
        hold_loc_macro = sum(hold_pv_map.values()) / float(len(vids))
        c3_loc_macro = sum(c3_pv_map.values()) / float(len(vids))
        a1_loc_macro = sum(a1_loc_pv.values()) / float(len(vids))
        practical_local = {
            "a1_local_macro": a1_loc_macro,
            "static_hold_local_macro": hold_loc_macro,
            "frozen_c3_local_macro": c3_loc_macro,
            "gate_095_hold_threshold": 0.95 * hold_loc_macro,
            "vs_hold_ci95": boot_loc_vs_hold,
            "vs_c3_ci95": boot_loc_vs_c3,
            "passes_095_hold_threshold": bool(a1_loc_macro < 0.95 * hold_loc_macro),
            "passes_vs_hold_ci95": bool(float(boot_loc_vs_hold["ci95_high"]) < 0.0),
            "passes_vs_c3_ci95": bool(float(boot_loc_vs_c3["ci95_high"]) < 0.0),
            "passes_095_hold": bool(
                a1_loc_macro < 0.95 * hold_loc_macro
                and float(boot_loc_vs_hold["ci95_high"]) < 0.0
                and float(boot_loc_vs_c3["ci95_high"]) < 0.0
            ),
        }
    else:
        hold_loc_macro = float(a0_local_by_seed[seeds[0]]["primary_balanced_eval_v1"]["baselines"]["static_hold_local_macro"])
        c3_loc_macro = float(a0_local_by_seed[seeds[0]]["primary_balanced_eval_v1"]["baselines"]["frozen_c3_local_macro"])
        a1_loc_macro = sum(a1_loc_pv.values()) / float(len(vids))
        practical_local = {
            "a1_local_macro": a1_loc_macro,
            "static_hold_local_macro": hold_loc_macro,
            "frozen_c3_local_macro": c3_loc_macro,
            "gate_095_hold_threshold": 0.95 * hold_loc_macro,
            "vs_hold_ci95": None,
            "vs_c3_ci95": None,
            "passes_095_hold_threshold": None,
            "passes_vs_hold_ci95": None,
            "passes_vs_c3_ci95": None,
            "passes_095_hold": None,
        }

    per_seed_deltas = {
        str(s): float(a1_rollout_by_seed[s]["primary_endpoint_sl1_macro"]) - float(a0_rollout_by_seed[s]["primary_endpoint_sl1_macro"])
        for s in seeds
    }
    all_seeds_favorable = all(d < 0.0 for d in per_seed_deltas.values())

    def _opt_diff(a1_val: Any, a0_val: Any) -> float | None:
        if a1_val is None or a0_val is None:
            return None
        return float(a1_val) - float(a0_val)

    per_seed_guardrails: dict[str, dict[str, Any]] = {}
    local_deltas: list[float] = []
    near_deltas: list[float] = []
    stat_zero_deltas: list[float] = []
    k4_norm_deltas: list[float] = []
    k4_sl1_deltas: list[float] = []
    low_p10_deltas: list[float] = []
    static_zero_gt_deltas: list[float] = []

    coverage_map: dict[str, dict[str, Any]] = {
        "local_balanced_eval_v1": {"covered_seeds": [], "missing_seeds": []},
        "near_horizon": {"covered_seeds": [], "missing_seeds": []},
        "static_zero_step_norm": {"covered_seeds": [], "missing_seeds": []},
        "static_rollout_k4_norm": {"covered_seeds": [], "missing_seeds": []},
        "static_rollout_k4_sl1": {"covered_seeds": [], "missing_seeds": []},
        "low_motion_p10_sl1": {"covered_seeds": [], "missing_seeds": []},
        "static_zero_gt_endpoint_sl1": {"covered_seeds": [], "missing_seeds": []},
    }

    for s in seeds:
        s_str = str(s)
        r1 = a1_rollout_by_seed[s]
        r0 = a0_rollout_by_seed[s]
        l1 = a1_local_by_seed.get(s, {}).get("primary_balanced_eval_v1", {})
        l0 = a0_local_by_seed.get(s, {}).get("primary_balanced_eval_v1", {})

        d_local = _opt_diff(l1.get("local_sl1_macro"), l0.get("local_sl1_macro"))
        d_near = _opt_diff(l1.get("local_by_horizon", {}).get("near"), l0.get("local_by_horizon", {}).get("near"))
        d_sz = _opt_diff(r1.get("static_zero_step_probe_norm_mean"), r0.get("static_zero_step_probe_norm_mean"))
        d_k4n = _opt_diff(r1.get("static_rollout_k4_drift_norm_mean"), r0.get("static_rollout_k4_drift_norm_mean"))
        d_k4s = _opt_diff(r1.get("static_rollout_k4_sl1_mean"), r0.get("static_rollout_k4_sl1_mean"))
        d_p10 = _opt_diff(r1.get("low_motion_p10_endpoint_sl1_mean"), r0.get("low_motion_p10_endpoint_sl1_mean"))
        d_zgt = _opt_diff(r1.get("static_zero_gt_endpoint_sl1_mean"), r0.get("static_zero_gt_endpoint_sl1_mean"))

        for cname, cval, dst in (
            ("local_balanced_eval_v1", d_local, local_deltas),
            ("near_horizon", d_near, near_deltas),
            ("static_zero_step_norm", d_sz, stat_zero_deltas),
            ("static_rollout_k4_norm", d_k4n, k4_norm_deltas),
            ("static_rollout_k4_sl1", d_k4s, k4_sl1_deltas),
            ("low_motion_p10_sl1", d_p10, low_p10_deltas),
            ("static_zero_gt_endpoint_sl1", d_zgt, static_zero_gt_deltas),
        ):
            if cval is not None:
                coverage_map[cname]["covered_seeds"].append(s_str)
                dst.append(cval)
            else:
                coverage_map[cname]["missing_seeds"].append(s_str)

        s_checks = {
            "rollout_favorable": bool(per_seed_deltas[s_str] < 0.0),
            "local_balanced_eval_v1_ok": bool(d_local is not None and d_local <= float(guardrails["local_balanced_eval_v1_max_regression"])),
            "near_horizon_ok": bool(d_near is not None and d_near <= float(guardrails["near_horizon_max_regression"])),
            "static_zero_step_norm_ok": bool(d_sz is not None and d_sz <= float(guardrails["static_zero_step_norm_max_increase"])),
            "static_rollout_k4_norm_ok": bool(d_k4n is not None and d_k4n <= float(guardrails["static_rollout_k4_norm_max_increase"])),
            "static_rollout_k4_sl1_ok": bool(d_k4s is not None and d_k4s <= float(guardrails["static_rollout_k4_sl1_max_increase"])),
            "low_motion_p10_sl1_ok": bool(d_p10 is not None and d_p10 <= float(guardrails["low_motion_p10_sl1_max_regression"])),
        }
        per_seed_guardrails[s_str] = {
            "rollout_delta_a1_minus_a0": float(per_seed_deltas[s_str]),
            "local_balanced_delta_a1_minus_a0": d_local,
            "near_horizon_delta_a1_minus_a0": d_near,
            "static_zero_step_norm_delta_a1_minus_a0": d_sz,
            "static_rollout_k4_norm_delta_a1_minus_a0": d_k4n,
            "static_rollout_k4_sl1_delta_a1_minus_a0": d_k4s,
            "low_motion_p10_sl1_delta_a1_minus_a0": d_p10,
            "static_zero_gt_endpoint_sl1_delta_a1_minus_a0": d_zgt,
            "checks": s_checks,
            "all_required_guardrails_pass": bool(
                s_checks["local_balanced_eval_v1_ok"]
                and s_checks["near_horizon_ok"]
                and s_checks["static_zero_step_norm_ok"]
                and s_checks["static_rollout_k4_norm_ok"]
                and s_checks["static_rollout_k4_sl1_ok"]
                and s_checks["low_motion_p10_sl1_ok"]
            ),
        }

    required_guardrail_keys = (
        "local_balanced_eval_v1",
        "near_horizon",
        "static_zero_step_norm",
        "static_rollout_k4_norm",
        "static_rollout_k4_sl1",
        "low_motion_p10_sl1",
    )
    for cname, cdoc in coverage_map.items():
        cdoc["expected_seeds"] = len(seeds)
        cdoc["covered_count"] = len(cdoc["covered_seeds"])
        cdoc["complete_coverage"] = len(cdoc["missing_seeds"]) == 0
    complete_guardrail_coverage = all(coverage_map[k]["complete_coverage"] for k in required_guardrail_keys)

    near_delta_mean = (sum(near_deltas) / float(len(near_deltas))) if coverage_map["near_horizon"]["complete_coverage"] else None
    stat_zero_delta_mean = (sum(stat_zero_deltas) / float(len(stat_zero_deltas))) if coverage_map["static_zero_step_norm"]["complete_coverage"] else None
    stat_k4_norm_delta = (sum(k4_norm_deltas) / float(len(k4_norm_deltas))) if coverage_map["static_rollout_k4_norm"]["complete_coverage"] else None
    stat_k4_sl1_delta = (sum(k4_sl1_deltas) / float(len(k4_sl1_deltas))) if coverage_map["static_rollout_k4_sl1"]["complete_coverage"] else None
    low_p10_delta = (sum(low_p10_deltas) / float(len(low_p10_deltas))) if coverage_map["low_motion_p10_sl1"]["complete_coverage"] else None

    a0_roll_mean = sum(a0_roll_pv.values()) / float(len(vids))
    a1_roll_mean = sum(a1_roll_pv.values()) / float(len(vids))
    pers_mean = sum(pers_pv.values()) / float(len(vids))
    material_abs_delta = float(boot_roll["point_estimate"])
    material_rel_gain = ((a0_roll_mean - a1_roll_mean) / a0_roll_mean) if a0_roll_mean > 1e-12 else None

    primary_ci_pass = bool(float(boot_roll["ci95_high"]) < float(guardrails["primary_ci95_upper_bound"]))
    material_pass = bool(material_abs_delta <= float(guardrails["proposed_material_abs_delta_threshold"]))
    material_rel_pass = bool(
        material_rel_gain is not None and material_rel_gain >= float(guardrails["proposed_material_rel_gain_threshold"])
    )
    material_either_pass = bool(material_pass or material_rel_pass)
    local_gr_pass = bool(coverage_map["local_balanced_eval_v1"]["complete_coverage"] and float(boot_loc["point_estimate"]) <= float(guardrails["local_balanced_eval_v1_max_regression"]))
    near_gr_pass = bool(near_delta_mean is not None and near_delta_mean <= float(guardrails["near_horizon_max_regression"]))
    stat_zero_pass = bool(stat_zero_delta_mean is not None and stat_zero_delta_mean <= float(guardrails["static_zero_step_norm_max_increase"]))
    stat_k4_norm_pass = bool(stat_k4_norm_delta is not None and stat_k4_norm_delta <= float(guardrails["static_rollout_k4_norm_max_increase"]))
    stat_k4_sl1_pass = bool(stat_k4_sl1_delta is not None and stat_k4_sl1_delta <= float(guardrails["static_rollout_k4_sl1_max_increase"]))
    low_p10_pass = bool(low_p10_delta is not None and low_p10_delta <= float(guardrails["low_motion_p10_sl1_max_regression"]))

    guardrails_pass = (
        complete_guardrail_coverage
        and local_gr_pass
        and near_gr_pass
        and stat_zero_pass
        and stat_k4_norm_pass
        and stat_k4_sl1_pass
        and low_p10_pass
    )
    all_seeds_worse = all(d > 0.0 for d in per_seed_deltas.values())
    strict_ci_worsening = bool(float(boot_roll["ci95_low"]) > float(guardrails["primary_ci95_upper_bound"]))

    if (not guardrails_pass) or strict_ci_worsening or all_seeds_worse:
        decision = "STAGE3_REGRESSES_OR_FAILS_GUARDRAIL"
    elif primary_ci_pass and all_seeds_favorable and material_either_pass and guardrails_pass:
        decision = "SUPPORT_STAGE3_CURRICULUM_CANDIDATE"
    else:
        decision = "INCONCLUSIVE"

    out = {
        "probe64_role": PROBE64_ROLE,
        "common_free_rollout_contract": COMMON_FREE_ROLLOUT_CONTRACT_ID,
        "common_free_rollout_verified": True,
        "static_false_motion_contract": STATIC_FALSE_MOTION_CONTRACT_ID,
        "decision": decision,
        "primary_rollout_contrast_a1_minus_a0": boot_roll,
        "local_balanced_contrast_a1_minus_a0": boot_loc,
        "rollout_vs_persistence_a1_minus_pers": boot_vs_pers,
        "rollout_has_prev_vs_c3_a1_minus_c3": boot_vs_c3_hp,
        "per_seed_rollout_deltas": per_seed_deltas,
        "per_seed_guardrails": per_seed_guardrails,
        "guardrail_coverage": {
            "complete_coverage": complete_guardrail_coverage,
            "required_guardrails": list(required_guardrail_keys),
            "by_metric": coverage_map,
        },
        "all_seeds_favorable": all_seeds_favorable,
        "near_horizon_delta_a1_minus_a0": near_delta_mean,
        "static_zero_step_norm_delta_a1_minus_a0": stat_zero_delta_mean,
        "static_rollout_k4_norm_delta_a1_minus_a0": stat_k4_norm_delta,
        "static_rollout_k4_sl1_delta_a1_minus_a0": stat_k4_sl1_delta,
        "low_motion_p10_sl1_delta_a1_minus_a0": low_p10_delta,
        "material_abs_delta_a1_minus_a0": material_abs_delta,
        "material_rel_gain_vs_a0": material_rel_gain,
        "guardrail_checks": {
            "primary_ci_upper_lt_zero": primary_ci_pass,
            "all_seeds_favorable": all_seeds_favorable,
            "material_abs_threshold_met": material_pass,
            "material_rel_threshold_met": material_rel_pass,
            "material_either_threshold_met": material_either_pass,
            "complete_guardrail_coverage": complete_guardrail_coverage,
            "local_balanced_eval_v1_ok": local_gr_pass,
            "near_horizon_ok": near_gr_pass,
            "static_zero_step_norm_ok": stat_zero_pass,
            "static_rollout_k4_norm_ok": stat_k4_norm_pass,
            "static_rollout_k4_sl1_ok": stat_k4_sl1_pass,
            "low_motion_p10_sl1_ok": low_p10_pass,
            "all_guardrails_pass": guardrails_pass,
        },
        "practical_local_gate_095_hold": practical_local,
        "practical_rollout_gate_095_persistence": {
            "a1_rollout_macro": a1_roll_mean,
            "persistence_macro": pers_mean,
            "gate_095_threshold": 0.95 * pers_mean,
            "a1_has_prev_macro": (sum(a1_hp_pv.values()) / float(len(hp_vids))) if hp_vids else None,
            "c3_has_prev_macro": (sum(c3_hp_pv.values()) / float(len(hp_vids))) if hp_vids else None,
            "passes_095_persistence": bool(a1_roll_mean < 0.95 * pers_mean and float(boot_vs_pers["ci95_high"]) < 0.0),
        },
    }
    assert_all_finite_metrics(out, path="evaluate_phase2_decision_and_guardrails")
    return out


def compute_t044_resource_and_train387_projection(
    *,
    d_model: int = 256,
    batch_size: int = 16,
    history_cap: int = 16,
    max_k_rollout: int = 4,
    total_updates: int = 3072,
    measured_sec_per_update: float | None = None,
    t033_phase1b_sec: float = 12756.367,
    t033_phase1b_updates: int = 9216,
) -> dict[str, Any]:
    """Analytical VRAM & wall-time projection for Phase II (3,072u) and finite path to full TRAIN387 training."""
    core_v1 = _load_t032_core()
    base_vram = core_v1.compute_analytical_t032_vram_budget_mib(
        d_model=d_model,
        batch_size=batch_size,
        max_hist_len=history_cap,
    )
    act_single = float(base_vram["activations_est_mib"])
    detached_k4_act = act_single * float(max_k_rollout) * 1.15
    v3b_params_mib = (5_433_345 * 16.0) / (1024.0 * 1024.0)
    detached_k4_peak_mib = round(v3b_params_mib + detached_k4_act + float(base_vram["cuda_context_est_mib"]), 2)
    bptt_k4_peak_mib = round(v3b_params_mib + (act_single * float(max_k_rollout) * 1.8) + float(base_vram["cuda_context_est_mib"]), 2)

    sec_per_update_t033 = float(t033_phase1b_sec) / float(t033_phase1b_updates)
    est_wall_sec = round(float(total_updates) * (float(measured_sec_per_update) if measured_sec_per_update is not None else sec_per_update_t033 * 1.85), 1)
    # Full TRAIN387 unified V3b path (separately gated after Phase II decision):
    # Stage 1 (1,536u TF) + Stage 2 (1,536u TF) + Stage 3 (1,536u 50/50) = 4,608u per seed x 3 seeds = 13,824u max.
    train387_updates_per_seed = 4608
    train387_total_updates = train387_updates_per_seed * 3
    train387_per_seed_wall_sec = round(float(train387_updates_per_seed) * (float(measured_sec_per_update) if measured_sec_per_update is not None else sec_per_update_t033 * 1.85), 1)

    return {
        "t033_v3b_actual_peak_vram_mib": 128.58,
        "detached_k4_v3b_analytical_peak_vram_mib": detached_k4_peak_mib,
        "synthetic_bptt_k4_analytical_upper_mib": bptt_k4_peak_mib,
        "vram_budget_mib": 1536,
        "within_vram_budget": bool(detached_k4_peak_mib < 1536.0),
        "estimated_total_wall_sec_3072u": est_wall_sec,
        "wall_timeout_sec_per_attempt": 14400,
        "within_single_attempt_wall_budget": bool(est_wall_sec < 14400.0),
        "checkpoint_interval_updates": 32,
        "checkpoints_per_arm_seed_512u": 512 // 32,
        "train387_finite_path": {
            "status": "PROSPECTIVE_SEPARATELY_GATED_POST_PHASE2",
            "prerequisite_gates": [
                "Phase II u1536 DS review & Stage3 policy decision",
                "Explicit TRAIN387 + DEV50 calibration / HELDOUT50 one-shot authorization",
            ],
            "eligible_train_videos": 387,
            "curriculum_per_seed": {
                "stage1_local_tf_updates": 1536,
                "stage2_multihorizon_tf_updates": 1536,
                "stage3_closed_loop_updates": 1536,
                "total_updates_per_seed": train387_updates_per_seed,
            },
            "seeds": [17, 42, 101],
            "total_updates_3_seeds": train387_total_updates,
            "estimated_wall_sec_per_seed_session": train387_per_seed_wall_sec,
            "within_single_attempt_wall_budget_per_seed": bool(train387_per_seed_wall_sec < 14400.0),
        },
        "note": "Projection grounded in measured T033 V100S execution (12,756.367s, 128.58 MiB own VRAM); shared runtime benchmark comparability not claimed.",
    }
