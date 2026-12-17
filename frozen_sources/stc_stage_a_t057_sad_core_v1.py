#!/usr/bin/env python3
"""STC-T057-SAD Core: Step-Aware Delta Learning (Arm C) on Frozen V3c Architecture.

Pure-stdlib-importable at module top level (zero torch/numpy/clearml imports)
so offline `check-config`, `audit-metadata-and-href`, `describe-plan`, and
pre-execution fail-closed gates execute cleanly under `python3 -S`.

Scientific Design Summary (Arm C = `arm_c_sad_sl1_stepaware_dir_mag`):
1. Preserves unmodified V3c (`SplitterV3`, `d_model=256`, `head_mode='local_only'`),
   resumes identically from each seed's shared Stage-1 `u512` checkpoint (`17, 42, 101`)
   with AdamW state reset and identical Stage-2 `stage2_tf` LR/schedule (`3,584` updates).
2. Preserves `SmoothL1(beta=0.05)` UNWEIGHTED over all active step elements.
3. Applies bounded step-aware scaling `w(h) = min(1, (|h| / h_ref)^2)` ONLY to auxiliary
   cosine direction (`dir_weight=0.25`) and squared log-ratio magnitude (`mag_weight=0.10`)
   terms on valid non-zero target steps (`||target|| > 1e-6`), retaining the fixed denominator
   `geom_denom = sum(valid_tgt_f)` (NEVER `sum(w)`) so small-step gradient inflation is damped.
4. Adds SmoothL1 quadratic-regime occupancy (`|pred - target| < beta`) and step-stratified
   error/weight telemetry (`small <= 0.10`, `0.10 < medium <= 0.25`, `large > 0.25`).
"""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Literal, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_unified_trainer_core_v2_2 as t044  # noqa: E402
import stc_stage_a_t053_full_trainer_core_v2 as t053  # noqa: E402

T057_SAD_CORE_SCHEMA = "stage-a-t057-sad-core-v1"
T057_SAD_CONFIG_SCHEMA = "stage-a-t057-sad-config-v1"
T057_SAD_EXECUTION_MANIFEST_SCHEMA = "stage-a-t057-sad-execution-manifest-v1"

PRECISION_POLICY = t053.PRECISION_POLICY
CANONICAL_SEEDS = (17, 42, 101)
CANONICAL_ARM_C_KEY = "arm_c_sad_sl1_stepaware_dir_mag"
CANONICAL_STAGE2_H_REF = 3.0 / 17.0  # Exact Stage-2 median |h| on TRAIN364 across seeds (17, 42, 101)
DEFAULT_H_REF_MIN = 1e-6
DEFAULT_H_BINS: tuple[tuple[str, float, float], ...] = (
    ("small", 0.0, 0.10),
    ("medium", 0.10, 0.25),
    ("large", 0.25, 1.01),
)
CANONICAL_STEP_PROBES: tuple[tuple[str, float], ...] = (
    ("N30_1_30", 1.0 / 30.0),
    ("N15_1_15", 1.0 / 15.0),
    ("N10_1_10", 1.0 / 10.0),
    ("h_ref_3_17", 3.0 / 17.0),
    ("N5_1_5", 1.0 / 5.0),
)

EXPECTED_UPSTREAM_SCRIPT_SHA256S: dict[str, str] = {
    "t032_core": t053.EXPECTED_T032_CORE_SHA256,
    "t044_core": t053.EXPECTED_T044_CORE_SHA256,
    "t044_supervisor": "cc6656fcd22d68140deee2a4819f4758d8df16e65bf60c2db8053b9a0bcb5825",
    "t053_core_v2": "f04ee0ac05454330d10592953de6feafe3e337ba1e32eddae3c856058ba8574c",
    "t053_runner_v2": "a0ecc6bd4d33ba20f34ed5247550274743dc6bb84cb5ac4045898008831fec66",
    "t053_dev50_diag": "f5ea8f8a3a68582cf404b9cbffd420c128bfb46a4d90d8006d5994a2e0a08d81",
    "t056_cpu": "9f37e473f6eaca71aeba02145c2cc85f8bea06f4214ce355dfc742c888e33ce1",
    "t056_d1": "b613f8701871c3978226b90171b4b1d3f4f10705197ba224472e6ffc104c3f04",
}

T057_OWN_SCRIPT_FILENAMES: dict[str, str] = {
    "t057_core_v1": "stc_stage_a_t057_sad_core_v1.py",
    "t057_runner_v1": "stc_stage_a_t057_sad_runner_v1.py",
    "t057_eval_v1": "stc_stage_a_t057_sad_eval_v1.py",
    "t057_supervisor_v1": "stc_stage_a_t057_sad_external_supervisor_v1.py",
}

LOCAL_RTX5080_PROFILE_NAME = "local_rtx5080_laptop"
LOCAL_RTX5080_UUID = "GPU-d8b53edf-4f35-8089-ec39-ef67ee4f3614"
LOCAL_RTX5080_NAME_SUBSTR = "RTX 5080"
T057_NONCE_RE = re.compile(r"^[A-Za-z0-9_.:-]{8,96}$")
T057_LEDGER_SCHEMA = "stage-a-t057-sad-cumulative-update-ledger-v1"
T057_NONCE_LEDGER_SCHEMA = "stage-a-t057-sad-nonce-ledger-v1"

PINNED_STAGE2_SCHEDULE_SHA256S: dict[str, str] = {
    "seed_17": "76df380a45ce98d8b7785c8b911913d272a2d4e900a202becbc2561a577d37db",
    "seed_42": "993586e511c7e81a0b603de92fdb5e2828eaaa900f42db031e5af651bebde98d",
    "seed_101": "b7f19921823af8dae1abc2f1942c3934d46d4296b5ce1ec114ae39588e603edd",
}

PINNED_SHARED_STAGE1_U512_SHA256S: dict[str, dict[str, str]] = {
    "seed_17": {
        "model_state_pt": "8a65fb5ff362c7b4e85a2a3dc3df1c955d0068544987ab6cc4fc4943489bf43c",
        "adamw_state_pt": "b0e357400682feb435d4aca76e254d5712540c506b38f6355feba4bd8e620081",
        "rng_and_schedule_state_json": "35d02aacbc09f6eae6caa2bee16f4e666b7127091fe28dc004cea8c765b53589",
        "checkpoint_manifest_json": "5a09f73def967dda9afe754f61db0acbbea4634fcfddb68d45f29777ea2c929f",
    },
    "seed_42": {
        "model_state_pt": "04faa39651ad36525baa998b199a3d9b4ffb65c7f163606fc24379f73cbe448a",
        "adamw_state_pt": "d9e1d13f6dd6fb1799e736ad47a362fdf5753c21b6abcd4663c1789766d27cbc",
        "rng_and_schedule_state_json": "0e759320f661d4452b602abedd77e46da8d56cca4b1139a4c7e2b320fa6cf6a6",
        "checkpoint_manifest_json": "8de641cbc16bac9e7fd9f25fc30d818dc23a8972ab4fa6a98cca43b129358cfc",
    },
    "seed_101": {
        "model_state_pt": "ce805843cdc3acd659fe9a636c1bf624eee0ff561fe68667b3b5fc01c149e9bf",
        "adamw_state_pt": "47266e578f8d6a7cfa3bfa848986a4ff6dbec67ff152d2ace49967247295e633",
        "rng_and_schedule_state_json": "a5d5eab3cd5403d339cde7e242a626a71bbaf25979b9d783a628c7fb0a4f157b",
        "checkpoint_manifest_json": "b479195fa3c34f17a5f708f591786dba9cd875e34f5473d4860a473cb2dea405",
    },
}

PINNED_T053_REFERENCE_U4096_MODEL_SHA256S: dict[str, dict[str, str]] = {
    "arm_a_sl1_local": {
        "seed_17": "e42ce72af503b9fab18dccc375ca3154f14b2956de9e0d19e2de88ef2ad098cf",
        "seed_42": "d483fe17ff9188b49cbe0a9685de139d6e9b6ce40aa8ba33c87312278243c35e",
        "seed_101": "cbf860f037ee699574c0309ab9caf84d567d79ebc0cc50775851b75031b6c011",
    },
    "arm_b_sl1_dir_mag": {
        "seed_17": "d536776c84eac83f85f0cffc59d3de974004bb12e1154461c6457cf47eba1e4b",
        "seed_42": "8f7729e6f76d91f3a0969a0f55bd244486f5892e659dabdd7969c3ebf6243737",
        "seed_101": "e99e91797379cf34ce796c5616d6cb0adeb062a84f161c4b9b5563766de3d3be",
    },
}

# Verified T053 V2 empirical baselines (read-only immutable references)
T053_OBSERVED_DEV50_BASELINES: dict[str, Any] = {
    "arm_a_sl1_local": {
        "cos_1e4": 0.002188,
        "mag_log_err_1e4": 1.097041,
        "sl1": 0.334728,
        "k1_cos_1e4": -0.002890,
        "k1_sl1": 0.304821,
        "k1_mag_1e4": 1.288842,
        "s2_clip_rate": 0.0,
    },
    "arm_b_sl1_dir_mag": {
        "cos_1e4": 0.003236,
        "mag_log_err_1e4": 0.508321,
        "sl1": 0.355304,
        "k1_cos_1e4": 0.005426,
        "k1_sl1": 0.322805,
        "k1_mag_1e4": 0.501454,
        "s2_clip_rates_per_seed": {"seed_17": 29 / 3584, "seed_42": 22 / 3584, "seed_101": 20 / 3584},
        "s2_mag_weighted_over_sl1_per_seed": {"seed_17": 3.682, "seed_42": 2.616, "seed_101": 3.271},
    },
    "paired_b_minus_a_ci_3seed": {
        "cos_1e4": {"mean": 0.001048, "ci95": [-0.011887, 0.014257]},
        "mag_log_err_1e4": {"mean": -0.588720, "ci95": [-0.691119, -0.474151]},
        "sl1": {"mean": 0.020576, "ci95": [0.016834, 0.024544]},
    },
    "controls_seed42": {
        "hold_persistence_sl1": 0.318043,
        "fit_mean_delta_sl1": 0.318039,
    },
}

_PLACEHOLDER_STRINGS = frozenset(
    {"", "TBD", "TODO", "NONE", "NULL", "REPLACE_WITH_OWNER_ONE_SHOT_NONCE", "PENDING_OWNER_SIGNOFF"}
)


class T057SADConfigError(ValueError):
    """Raised when T057-SAD configuration, custody, step-weight, or numerical invariants fail."""


class T057SADExecutionAuthError(PermissionError):
    """Raised when fail-closed T057-SAD execution manifest validation rejects execution."""


@dataclass(frozen=True)
class T057SADArmSpec:
    """Validated hyper-parameters for T057-SAD Arm C."""

    arm_key: str
    arch_variant: Literal["v3c"] = "v3c"
    head_mode: str = "local_only"
    stage2_policy: Literal["stage2_tf"] = "stage2_tf"
    huber_beta: float = 0.05
    dir_weight: float = 0.25
    mag_weight: float = 0.10
    mag_loss_mode: Literal["log_ratio"] = "log_ratio"
    step_aware_mode: Literal["none", "quad_cap", "linear_cap"] = "quad_cap"
    h_ref: float = CANONICAL_STAGE2_H_REF
    allow_linear_cap_ablation: bool = False
    eps: float = 1e-6
    target_zero_threshold: float = 1e-6


@dataclass(frozen=True)
class T057SADConfig:
    """Validated frozen configuration for T057-SAD Stage-2 Arm C execution."""

    schema: str
    profile_name: str
    authorization_policy: str
    execution_mode: str
    precision_policy: str
    legal_train_partition: str
    expected_train_video_count: int
    d_model: int
    stage1_updates: int
    stage2_updates: int
    stage3_updates: int
    init_from_shared_stage1_u512: bool
    batch_size: int
    history_cap: int
    stage1_lr: float
    stage1_min_lr: float
    stage1_warmup: int
    stage2_lr: float
    stage2_min_lr: float
    stage2_warmup: int
    weight_decay: float
    clip_grad_norm: float
    seeds: tuple[int, ...]
    checkpoint_interval_updates: int
    eval_interval_updates: int
    component_grad_telemetry_interval: int
    arm: T057SADArmSpec
    hardware_and_thermal_profile: dict[str, Any]
    target_hardware_profile: str
    expected_gpu_uuid: str
    expected_gpu_name_substr: str
    allow_cpu_fallback_for_live_training: bool
    allow_host_fallback: bool
    pinned_schedule_sha256s: dict[str, str]
    pinned_shared_stage1_u512_sha256s: dict[str, dict[str, str]]
    pinned_t053_reference_u4096_sha256s: dict[str, dict[str, str]]
    pinned_script_sha256s: dict[str, str]
    max_updates_total: int
    reserve23_sealed: bool = True
    heldout50_sealed: bool = True
    excluded13_sealed: bool = True


def _validate_arm_spec(
    raw_arms: Mapping[str, Any],
    *,
    allow_synthetic_h_ref: bool = False,
    allow_ablation_weight_mode: bool = False,
) -> T057SADArmSpec:
    if not isinstance(raw_arms, Mapping) or list(raw_arms.keys()) != [CANONICAL_ARM_C_KEY]:
        raise T057SADConfigError(f"arms MUST contain strictly {[CANONICAL_ARM_C_KEY]}, got {list(raw_arms.keys()) if isinstance(raw_arms, Mapping) else raw_arms!r}")
    a = raw_arms[CANONICAL_ARM_C_KEY]
    if not isinstance(a, Mapping):
        raise T057SADConfigError("arm_c spec must be an object")
    if str(a.get("arch_variant", "")) != "v3c":
        raise T057SADConfigError(f"Arm C arch_variant MUST be 'v3c', got {a.get('arch_variant')!r}")
    if str(a.get("head_mode", "")) != "local_only":
        raise T057SADConfigError(f"Arm C head_mode MUST be 'local_only', got {a.get('head_mode')!r}")
    if str(a.get("stage2_policy", "")) != "stage2_tf":
        raise T057SADConfigError(f"Arm C stage2_policy MUST be 'stage2_tf', got {a.get('stage2_policy')!r}")
    if str(a.get("mag_loss_mode", "")) != "log_ratio":
        raise T057SADConfigError(f"Arm C mag_loss_mode MUST be 'log_ratio', got {a.get('mag_loss_mode')!r}")

    huber_beta = float(a.get("huber_beta", -1.0))
    dir_weight = float(a.get("dir_weight", -1.0))
    mag_weight = float(a.get("mag_weight", -1.0))
    eps = float(a.get("eps", -1.0))
    tgt_thr = float(a.get("target_zero_threshold", -1.0))
    if abs(huber_beta - 0.05) > 1e-12 or abs(dir_weight - 0.25) > 1e-12 or abs(mag_weight - 0.10) > 1e-12:
        raise T057SADConfigError("Arm C must match T053 Arm B base loss weights: beta=0.05, dir=0.25, mag=0.10")
    if abs(eps - 1e-6) > 1e-12 or abs(tgt_thr - 1e-6) > 1e-12:
        raise T057SADConfigError("Arm C eps and target_zero_threshold MUST equal 1e-6")

    step_mode = str(a.get("step_aware_mode", ""))
    allow_lin = bool(a.get("allow_linear_cap_ablation", False))
    if step_mode not in ("none", "quad_cap", "linear_cap"):
        raise T057SADConfigError(f"Unsupported step_aware_mode: {step_mode!r}")
    if step_mode != "quad_cap" and not allow_ablation_weight_mode:
        raise T057SADConfigError(f"Canonical Arm C requires step_aware_mode='quad_cap', got {step_mode!r}")
    if step_mode == "linear_cap" and not allow_lin and not allow_ablation_weight_mode:
        raise T057SADConfigError("linear_cap requires explicit ablation mode")

    h_ref = float(a.get("h_ref", 0.0))
    if not math.isfinite(h_ref) or h_ref <= DEFAULT_H_REF_MIN:
        raise T057SADConfigError(f"Degenerate or non-finite h_ref={h_ref!r}; must exceed {DEFAULT_H_REF_MIN}")
    if not allow_synthetic_h_ref and abs(h_ref - CANONICAL_STAGE2_H_REF) > 1e-9:
        raise T057SADConfigError(
            f"Canonical h_ref mismatch: {h_ref:.15f} != {CANONICAL_STAGE2_H_REF:.15f}"
        )

    return T057SADArmSpec(
        arm_key=CANONICAL_ARM_C_KEY,
        arch_variant="v3c",
        head_mode="local_only",
        stage2_policy="stage2_tf",
        huber_beta=huber_beta,
        dir_weight=dir_weight,
        mag_weight=mag_weight,
        mag_loss_mode="log_ratio",
        step_aware_mode=step_mode,  # type: ignore[arg-type]
        h_ref=h_ref,
        allow_linear_cap_ablation=allow_lin,
        eps=eps,
        target_zero_threshold=tgt_thr,
    )


def validate_t057_sad_config(
    raw_cfg: Mapping[str, Any],
    *,
    allow_synthetic_dim: bool = False,
    allow_synthetic_h_ref: bool = False,
    allow_ablation_weight_mode: bool = False,
) -> T057SADConfig:
    """Strictly validate STC-T057-SAD configuration against DS custody, architecture, and thermal bounds."""
    if not isinstance(raw_cfg, Mapping):
        raise T057SADConfigError("Config must be a JSON object")
    if str(raw_cfg.get("schema", "")) != T057_SAD_CONFIG_SCHEMA:
        raise T057SADConfigError(f"Unsupported schema: {raw_cfg.get('schema')!r}")
    if str(raw_cfg.get("authorization_policy", "")) != t044.AUTHORIZATION_POLICY:
        raise T057SADConfigError(f"Unsupported authorization_policy: {raw_cfg.get('authorization_policy')!r}")
    if str(raw_cfg.get("precision_policy", "")) != PRECISION_POLICY:
        raise T057SADConfigError(f"precision_policy must be {PRECISION_POLICY!r}")

    if bool(raw_cfg.get("include_reserve23_in_train387", False)):
        raise T057SADConfigError("include_reserve23_in_train387 MUST be false (Reserve23 sealed)")
    if not bool(raw_cfg.get("reserve23_sealed", False)):
        raise T057SADConfigError("reserve23_sealed MUST be true")
    if not bool(raw_cfg.get("heldout50_sealed", False)) or not bool(raw_cfg.get("excluded13_sealed", False)):
        raise T057SADConfigError("HELDOUT50 and EXCLUDED13 MUST remain sealed")
    if str(raw_cfg.get("legal_train_partition", "")) != "TRAIN364":
        raise T057SADConfigError("legal_train_partition MUST be 'TRAIN364'")
    exp_train_count = int(raw_cfg.get("expected_train_video_count", 0))
    if not allow_synthetic_dim and exp_train_count != 364:
        raise T057SADConfigError("expected_train_video_count MUST be 364")
    if allow_synthetic_dim and exp_train_count <= 0:
        raise T057SADConfigError("expected_train_video_count MUST be > 0")

    for forbidden_flag in (
        "secondary_compatibility_profile_active",
        "geofeedback_training_active",
        "optional_stage3_active",
    ):
        if bool(raw_cfg.get(forbidden_flag, True)):
            raise T057SADConfigError(f"{forbidden_flag} MUST be false")

    if not bool(raw_cfg.get("init_from_shared_stage1_u512", False)):
        raise T057SADConfigError("Arm C MUST initialize from shared Stage-1 u512 checkpoints")
    if int(raw_cfg.get("stage1_updates", -1)) != 0:
        raise T057SADConfigError("stage1_updates MUST be 0 (do not rerun shared Stage 1)")
    if int(raw_cfg.get("stage3_updates", -1)) != 0:
        raise T057SADConfigError("stage3_updates MUST be 0")
    s2_updates = int(raw_cfg.get("stage2_updates", 0))
    if not allow_synthetic_dim and s2_updates != 3584:
        raise T057SADConfigError(f"Canonical stage2_updates MUST be 3584, got {s2_updates}")
    if allow_synthetic_dim and s2_updates <= 0:
        raise T057SADConfigError(f"stage2_updates MUST be > 0, got {s2_updates}")

    d_model = int(raw_cfg.get("d_model", 0))
    if not allow_synthetic_dim and d_model != 256:
        raise T057SADConfigError(f"Canonical d_model MUST be 256, got {d_model}")
    if allow_synthetic_dim and d_model <= 0:
        raise T057SADConfigError(f"d_model MUST be > 0, got {d_model}")

    seeds = tuple(int(s) for s in raw_cfg.get("seeds", ()))
    if not allow_synthetic_dim and seeds != CANONICAL_SEEDS:
        raise T057SADConfigError(f"Canonical seeds MUST be {CANONICAL_SEEDS}, got {seeds}")
    if allow_synthetic_dim and (not seeds or any(s not in CANONICAL_SEEDS for s in seeds)):
        raise T057SADConfigError(f"Synthetic seeds MUST be a non-empty subset of {CANONICAL_SEEDS}, got {seeds}")

    batch_size = int(raw_cfg.get("batch_size", 0))
    history_cap = int(raw_cfg.get("history_cap", 0))
    if not allow_synthetic_dim and (batch_size != 32 or history_cap != 16):
        raise T057SADConfigError(f"Canonical batch_size=32, history_cap=16 required; got {batch_size}, {history_cap}")
    if allow_synthetic_dim and (batch_size <= 0 or history_cap != 16):
        raise T057SADConfigError(f"Synthetic batch_size > 0 and history_cap=16 required; got {batch_size}, {history_cap}")

    stage2_lr = float(raw_cfg.get("stage2_lr", 0.0))
    stage2_min_lr = float(raw_cfg.get("stage2_min_lr", 0.0))
    stage2_warmup = int(raw_cfg.get("stage2_warmup", -1))
    weight_decay = float(raw_cfg.get("weight_decay", -1.0))
    clip_grad_norm = float(raw_cfg.get("clip_grad_norm", 0.0))
    if (
        abs(stage2_lr - 1e-4) > 1e-12
        or abs(stage2_min_lr - 1e-5) > 1e-12
        or stage2_warmup != 128
        or abs(weight_decay - 1e-2) > 1e-12
        or abs(clip_grad_norm - 1.0) > 1e-12
    ):
        raise T057SADConfigError("Stage-2 optimizer/LR hyperparameters must match frozen T053 V2 exact values")

    target_hw_profile = str(raw_cfg.get("target_hardware_profile", ""))
    if target_hw_profile != LOCAL_RTX5080_PROFILE_NAME:
        raise T057SADConfigError(
            f"target_hardware_profile MUST be {LOCAL_RTX5080_PROFILE_NAME!r}, got {target_hw_profile!r}"
        )
    exp_gpu_uuid = str(raw_cfg.get("expected_gpu_uuid", ""))
    if t044.normalize_gpu_uuid(exp_gpu_uuid) != t044.normalize_gpu_uuid(LOCAL_RTX5080_UUID):
        raise T057SADConfigError(f"expected_gpu_uuid MUST match local RTX 5080 ({LOCAL_RTX5080_UUID}), got {exp_gpu_uuid!r}")
    exp_gpu_name = str(raw_cfg.get("expected_gpu_name_substr", ""))
    if LOCAL_RTX5080_NAME_SUBSTR not in exp_gpu_name:
        raise T057SADConfigError(f"expected_gpu_name_substr MUST contain {LOCAL_RTX5080_NAME_SUBSTR!r}, got {exp_gpu_name!r}")
    if bool(raw_cfg.get("allow_cpu_fallback_for_live_training", True)):
        raise T057SADConfigError("allow_cpu_fallback_for_live_training MUST be false")
    if bool(raw_cfg.get("allow_host_fallback", True)):
        raise T057SADConfigError("allow_host_fallback MUST be false")

    try:
        hw = t053._validate_hardware_and_thermal_profile(raw_cfg.get("hardware_and_thermal_profile"))
    except t053.T053ConfigError as exc:
        raise T057SADConfigError(str(exc)) from exc
    if (
        int(hw["gpu_temp_start_max_c"]) > 75
        or int(hw["gpu_temp_warning_c"]) > 80
        or int(hw["gpu_temp_watchdog_max_c"]) > 82
        or int(hw["gpu_temp_policy_abort_c"]) > 83
        or int(hw["gpu_mem_temp_watchdog_max_c"]) > 84
        or int(hw["min_free_vram_mib"]) < 4096
        or int(hw["shared_gpu_vram_headroom_mib"]) < 2560
        or int(hw["task_peak_vram_budget_mib"]) > 1536
        or int(hw["checkpoint_storage_budget_mib"]) > 512
        or int(hw["wall_timeout_sec"]) > 7200
        or int(hw["max_attempts"]) > 2
    ):
        raise T057SADConfigError(
            "Local RTX 5080 Laptop limits violated: require temp<=75/80/82/83/mem84C, VRAM>=4096/headroom>=2560/task<=1536MiB, wall<=7200s, storage<=512MiB, attempts<=2"
        )

    arm = _validate_arm_spec(
        raw_cfg.get("arms", {}),
        allow_synthetic_h_ref=allow_synthetic_h_ref,
        allow_ablation_weight_mode=allow_ablation_weight_mode,
    )

    pinned_sched = {str(k): str(v) for k, v in dict(raw_cfg.get("pinned_schedule_sha256s", {})).items()}
    if not allow_synthetic_dim and pinned_sched != PINNED_STAGE2_SCHEDULE_SHA256S:
        raise T057SADConfigError("pinned_schedule_sha256s must match canonical T053 Stage-2 seeds (17, 42, 101)")

    pinned_u512 = dict(raw_cfg.get("pinned_shared_stage1_u512_sha256s", {}))
    if pinned_u512 != PINNED_SHARED_STAGE1_U512_SHA256S:
        raise T057SADConfigError("pinned_shared_stage1_u512_sha256s mismatch against canonical T053 Stage-1 u512 hashes")

    pinned_ref = dict(raw_cfg.get("pinned_t053_reference_u4096_sha256s", {}))
    if pinned_ref != PINNED_T053_REFERENCE_U4096_MODEL_SHA256S:
        raise T057SADConfigError("pinned_t053_reference_u4096_sha256s mismatch against T053 reference u4096 hashes")

    pinned_scripts = {str(k): str(v) for k, v in dict(raw_cfg.get("pinned_script_sha256s", {})).items()}
    for k, exp in EXPECTED_UPSTREAM_SCRIPT_SHA256S.items():
        if pinned_scripts.get(k) != exp:
            raise T057SADConfigError(f"pinned_script_sha256s[{k!r}] mismatch: {pinned_scripts.get(k)!r} != {exp!r}")
    for req_self in T057_OWN_SCRIPT_FILENAMES:
        val = pinned_scripts.get(req_self, "")
        if len(val) != 64:
            raise T057SADConfigError(f"pinned_script_sha256s[{req_self!r}] must be a 64-char sha256 hex digest")

    max_updates_total = int(raw_cfg.get("max_updates_total", 0))
    expected_total = len(seeds) * s2_updates
    if max_updates_total != expected_total:
        raise T057SADConfigError(f"max_updates_total must equal {expected_total}, got {max_updates_total}")

    return T057SADConfig(
        schema=T057_SAD_CONFIG_SCHEMA,
        profile_name=str(raw_cfg.get("profile_name", "")),
        authorization_policy=t044.AUTHORIZATION_POLICY,
        execution_mode=str(raw_cfg.get("execution_mode", "")),
        precision_policy=PRECISION_POLICY,
        legal_train_partition="TRAIN364",
        expected_train_video_count=exp_train_count,
        d_model=d_model,
        stage1_updates=0,
        stage2_updates=s2_updates,
        stage3_updates=0,
        init_from_shared_stage1_u512=True,
        batch_size=batch_size,
        history_cap=history_cap,
        stage1_lr=float(raw_cfg.get("stage1_lr", 3e-4)),
        stage1_min_lr=float(raw_cfg.get("stage1_min_lr", 1e-4)),
        stage1_warmup=int(raw_cfg.get("stage1_warmup", 64)),
        stage2_lr=stage2_lr,
        stage2_min_lr=stage2_min_lr,
        stage2_warmup=stage2_warmup,
        weight_decay=weight_decay,
        clip_grad_norm=clip_grad_norm,
        seeds=seeds,
        checkpoint_interval_updates=int(raw_cfg.get("checkpoint_interval_updates", 512)),
        eval_interval_updates=int(raw_cfg.get("eval_interval_updates", 512)),
        component_grad_telemetry_interval=int(raw_cfg.get("component_grad_telemetry_interval", 64)),
        arm=arm,
        hardware_and_thermal_profile=hw,
        target_hardware_profile=target_hw_profile,
        expected_gpu_uuid=t044.normalize_gpu_uuid(exp_gpu_uuid),
        expected_gpu_name_substr=exp_gpu_name,
        allow_cpu_fallback_for_live_training=False,
        allow_host_fallback=False,
        pinned_schedule_sha256s=pinned_sched,
        pinned_shared_stage1_u512_sha256s=pinned_u512,
        pinned_t053_reference_u4096_sha256s=pinned_ref,
        pinned_script_sha256s=pinned_scripts,
        max_updates_total=max_updates_total,
    )


def adapt_t053_loader_payload(
    loaded: Mapping[str, Any],
    *,
    expected_train_count: int = 364,
    expected_dev_count: int = 50,
    allow_synthetic_counts: bool = False,
) -> dict[str, Any]:
    """Adapt T053 load_500_1_legal_split_tensors_v2 payload strictly and reject sealed/malformed keys."""
    if not isinstance(loaded, Mapping):
        raise T057SADConfigError("Loader payload must be a mapping")
    if "audit" not in loaded or "tensors" not in loaded:
        raise T057SADConfigError(f"Loader payload missing 'audit' or 'tensors': got {sorted(loaded.keys())}")
    if int(loaded.get("forbidden_keys_touched", -1)) != 0:
        raise T057SADConfigError(f"Loader touched forbidden keys: {loaded.get('forbidden_keys_touched')!r}")

    audit = loaded["audit"]
    tensors_by_id = loaded["tensors"]
    if not isinstance(audit, Mapping) or not isinstance(tensors_by_id, Mapping):
        raise T057SADConfigError("Loader 'audit' and 'tensors' must be mappings")

    for req_audit in ("train364_ids", "dev50_ids", "frames_by_id"):
        if req_audit not in audit:
            raise T057SADConfigError(f"Loader audit missing required field {req_audit!r}")

    train_ids = [str(x) for x in audit["train364_ids"]]
    eval_ids = [str(x) for x in audit["dev50_ids"]]
    frames_by_id = {str(k): list(v) for k, v in dict(audit["frames_by_id"]).items()}
    sealed_ids = {str(x) for x in audit.get("sealed_ids", ())}
    for extra_sealed in ("reserve23_ids", "heldout50_ids", "excluded13_ids"):
        sealed_ids.update(str(x) for x in audit.get(extra_sealed, ()))

    if not allow_synthetic_counts:
        if len(train_ids) != int(expected_train_count) or len(eval_ids) != int(expected_dev_count):
            raise T057SADConfigError(
                f"Legal split counts mismatch: train={len(train_ids)} (exp {expected_train_count}), dev={len(eval_ids)} (exp {expected_dev_count})"
            )
    if len(set(train_ids)) != len(train_ids) or len(set(eval_ids)) != len(eval_ids):
        raise T057SADConfigError("Duplicate IDs detected in train364_ids or dev50_ids")

    train_set = set(train_ids)
    eval_set = set(eval_ids)
    if train_set & eval_set:
        raise T057SADConfigError("TRAIN364 and DEV50 overlap is forbidden")
    legal_set = train_set | eval_set
    if legal_set & sealed_ids:
        raise T057SADConfigError(f"Sealed ID leaked into legal set: {sorted(legal_set & sealed_ids)[:3]}")

    tensor_keys = {str(k) for k in tensors_by_id.keys()}
    if tensor_keys & sealed_ids:
        raise T057SADConfigError(f"Forbidden sealed ID present in tensors dict: {sorted(tensor_keys & sealed_ids)[:3]}")
    if tensor_keys != legal_set:
        missing = sorted(legal_set - tensor_keys)[:3]
        extra = sorted(tensor_keys - legal_set)[:3]
        raise T057SADConfigError(f"Tensor keys do not match exact legal IDs: missing={missing}, extra={extra}")

    req_rec_keys = ("proxy", "text_hidden_states", "text_valid_mask")
    normalized_tensors: dict[str, Any] = {}
    for vid in sorted(legal_set):
        if vid not in frames_by_id or not frames_by_id[vid]:
            raise T057SADConfigError(f"frames_by_id missing or empty for legal id {vid}")
        rec = tensors_by_id[vid]
        if not isinstance(rec, Mapping):
            raise T057SADConfigError(f"Tensor record for {vid} must be a mapping")
        for rk in req_rec_keys:
            if rk not in rec:
                raise T057SADConfigError(f"Tensor record for {vid} missing required key {rk!r}")
        normalized_tensors[vid] = rec

    return {
        "train_ids": train_ids,
        "eval_ids": eval_ids,
        "frames_by_id": frames_by_id,
        "tensors_by_id": normalized_tensors,
        "audit": audit,
        "shard_sha256": loaded.get("shard_sha256"),
        "sealed_ids_skipped": int(loaded.get("sealed_ids_skipped", len(sealed_ids))),
    }


def compute_step_aware_weight_scalar(
    h: float,
    *,
    h_ref: float = CANONICAL_STAGE2_H_REF,
    step_aware_mode: Literal["none", "quad_cap", "linear_cap"] = "quad_cap",
) -> float:
    """Compute scalar bounded step weight w(h) in [0, 1] with non-degenerate h_ref check."""
    hf = float(h)
    href = float(h_ref)
    if not math.isfinite(hf):
        raise T057SADConfigError(f"Non-finite step size h={h!r}")
    if not math.isfinite(href) or href <= DEFAULT_H_REF_MIN:
        raise T057SADConfigError(f"Degenerate or non-finite h_ref={h_ref!r}")
    if step_aware_mode == "none":
        return 1.0
    ratio = abs(hf) / href
    if step_aware_mode == "quad_cap":
        return min(1.0, ratio * ratio)
    if step_aware_mode == "linear_cap":
        return min(1.0, ratio)
    raise T057SADConfigError(f"Unsupported step_aware_mode: {step_aware_mode!r}")


def compute_step_aware_weights_tensor(
    step_h: Any,
    *,
    h_ref: float = CANONICAL_STAGE2_H_REF,
    step_aware_mode: Literal["none", "quad_cap", "linear_cap"] = "quad_cap",
) -> Any:
    """Compute tensor w(h) = min(1, (|h|/h_ref)^p) with explicit finiteness and non-degeneracy checks."""
    import torch

    href = float(h_ref)
    if not math.isfinite(href) or href <= DEFAULT_H_REF_MIN:
        raise T057SADConfigError(f"Degenerate or non-finite h_ref={h_ref!r}")
    if not bool(torch.isfinite(step_h).all().item()):
        raise T057SADConfigError("Non-finite step_h encountered in step-aware weight calculation")
    if step_aware_mode == "none":
        return torch.ones_like(step_h)
    ratio = torch.abs(step_h) / href
    if step_aware_mode == "quad_cap":
        return torch.clamp(ratio * ratio, min=0.0, max=1.0)
    if step_aware_mode == "linear_cap":
        return torch.clamp(ratio, min=0.0, max=1.0)
    raise T057SADConfigError(f"Unsupported step_aware_mode: {step_aware_mode!r}")


def _compute_step_bin_metrics(
    *,
    pred: Any,
    target: Any,
    per_elem_sl1: Any,
    dir_loss_item: Any,
    mag_item: Any,
    w: Any,
    step_h: Any,
    step_mask: Any,
    valid_tgt: Any,
    huber_beta: float,
) -> dict[str, dict[str, Any]]:
    """Compute non-grad step-stratified telemetry across small/medium/large |h| bins."""
    import torch

    abs_h = torch.abs(step_h)
    quad_hit_elem = (torch.abs(pred - target) < float(huber_beta)).to(dtype=pred.dtype)
    elem_sl1_mean_step = per_elem_sl1.mean(dim=-1)
    quad_occ_step = quad_hit_elem.mean(dim=-1)

    bins_out: dict[str, dict[str, Any]] = {}
    for name, lo, hi in DEFAULT_H_BINS:
        if lo == 0.0:
            in_bin = step_mask.bool() & (abs_h <= hi)
        else:
            in_bin = step_mask.bool() & (abs_h > lo) & (abs_h <= hi)
        in_valid = in_bin & valid_tgt.bool()
        n_active = int(in_bin.sum().item())
        n_valid = int(in_valid.sum().item())
        if n_active == 0:
            bins_out[name] = {
                "h_range": [lo, hi],
                "active_steps": 0,
                "valid_target_steps": 0,
                "mean_w": None,
                "sl1_mean": None,
                "sl1_quad_occupancy": None,
                "unweighted_dir_loss_mean": None,
                "unweighted_mag_loss_mean": None,
            }
            continue
        bins_out[name] = {
            "h_range": [lo, hi],
            "active_steps": n_active,
            "valid_target_steps": n_valid,
            "mean_w": float(w[in_bin].mean().item()),
            "sl1_mean": float(elem_sl1_mean_step[in_bin].mean().item()),
            "sl1_quad_occupancy": float(quad_occ_step[in_bin].mean().item()),
            "unweighted_dir_loss_mean": float(dir_loss_item[in_valid].mean().item()) if n_valid > 0 else None,
            "unweighted_mag_loss_mean": float(mag_item[in_valid].mean().item()) if n_valid > 0 else None,
        }
    return bins_out


def compute_t057_sad_loss_components(
    pred: Any,
    target: Any,
    step_mask: Any,
    *,
    step_h: Any | None = None,
    step_aware_mode: Literal["none", "quad_cap", "linear_cap"] = "quad_cap",
    h_ref: float = CANONICAL_STAGE2_H_REF,
    huber_beta: float = 0.05,
    dir_weight: float = 0.25,
    mag_weight: float = 0.10,
    mag_loss_mode: Literal["none", "log_ratio"] = "log_ratio",
    eps: float = 1e-6,
    target_zero_threshold: float = 1e-6,
) -> dict[str, Any]:
    """Compute Arm C Step-Aware Delta loss: unweighted SmoothL1 + w(h)-damped Dir/Mag (fixed N_valid denom)."""
    import torch
    import torch.nn.functional as F

    if pred.shape != target.shape or pred.ndim != 3:
        raise T057SADConfigError(f"Expected matching [B, K, D] tensors, got {tuple(pred.shape)} vs {tuple(target.shape)}")
    bsz, k_len, dim = pred.shape
    mask_bool = step_mask.bool()
    mask_f = mask_bool.to(dtype=pred.dtype)

    if step_h is None:
        if step_aware_mode != "none":
            raise T057SADConfigError("step_h is required when step_aware_mode != 'none'")
        step_h_t = torch.ones((bsz, k_len), dtype=pred.dtype, device=pred.device)
    else:
        if tuple(step_h.shape) != (bsz, k_len):
            raise T057SADConfigError(f"step_h shape {tuple(step_h.shape)} != {(bsz, k_len)}")
        step_h_t = step_h.to(dtype=pred.dtype)

    w = compute_step_aware_weights_tensor(step_h_t, h_ref=h_ref, step_aware_mode=step_aware_mode).to(dtype=pred.dtype)

    # 1) Completely UNWEIGHTED SmoothL1 over active step elements
    per_elem_sl1 = F.smooth_l1_loss(pred, target, reduction="none", beta=float(huber_beta))
    sl1_denom = (mask_f.sum() * float(dim)).clamp_min(1.0)
    sl1_mean = (per_elem_sl1 * mask_f.unsqueeze(-1)).sum() / sl1_denom

    pred_sq = (pred * pred).sum(dim=-1)
    tgt_sq = (target * target).sum(dim=-1)
    tgt_norm_raw = torch.sqrt(tgt_sq.clamp_min(0.0))

    valid_tgt = mask_bool & (tgt_norm_raw > float(target_zero_threshold))
    valid_tgt_f = valid_tgt.to(dtype=pred.dtype)
    valid_count = int(valid_tgt.sum().item())
    active_count = int(mask_bool.sum().item())

    pred_norm_stab = torch.sqrt(pred_sq.clamp_min(0.0) + float(eps) * float(eps))
    tgt_norm_stab = torch.sqrt(tgt_sq.clamp_min(0.0) + float(eps) * float(eps))

    dot_ft = (pred * target).sum(dim=-1)
    cos_ft = (dot_ft / (pred_norm_stab * tgt_norm_stab)).clamp(-1.0, 1.0)
    dir_loss_item = 1.0 - cos_ft

    if mag_loss_mode == "log_ratio":
        mag_item = (torch.log(pred_norm_stab) - torch.log(tgt_norm_stab)) ** 2
    elif mag_loss_mode == "none":
        mag_item = pred_sq * 0.0
    else:
        raise T057SADConfigError(f"Unsupported mag_loss_mode: {mag_loss_mode!r}")

    # 2) Bounded w(h) scaling on valid target steps with FIXED denominator geom_denom = sum(valid_tgt_f)
    if valid_count > 0:
        geom_denom = valid_tgt_f.sum()
        dir_mean = (w * dir_loss_item * valid_tgt_f).sum() / geom_denom
        mean_cos = (cos_ft * valid_tgt_f).sum() / geom_denom
        mag_mean = (w * mag_item * valid_tgt_f).sum() / geom_denom if mag_loss_mode != "none" else pred.sum() * 0.0
    else:
        dir_mean = pred.sum() * 0.0
        mean_cos = pred.sum() * 0.0
        mag_mean = pred.sum() * 0.0

    total = sl1_mean + float(dir_weight) * dir_mean + float(mag_weight) * mag_mean

    with torch.no_grad():
        quad_occ_all = (
            ((torch.abs(pred - target) < float(huber_beta)).to(dtype=pred.dtype) * mask_f.unsqueeze(-1)).sum()
            / sl1_denom
        )
        mean_step_w = float(w[mask_bool].mean().item()) if active_count > 0 else 1.0
        mean_valid_w = float(w[valid_tgt].mean().item()) if valid_count > 0 else 1.0
        step_bin_stats = _compute_step_bin_metrics(
            pred=pred,
            target=target,
            per_elem_sl1=per_elem_sl1,
            dir_loss_item=dir_loss_item,
            mag_item=mag_item,
            w=w,
            step_h=step_h_t,
            step_mask=mask_bool,
            valid_tgt=valid_tgt,
            huber_beta=float(huber_beta),
        )

    return {
        "total_loss": total,
        "sl1_loss": sl1_mean,
        "dir_loss": dir_mean,
        "mag_loss": mag_mean,
        "mean_cosine": mean_cos,
        "valid_target_count": valid_count,
        "active_step_count": active_count,
        "target_zero_excluded_count": max(0, active_count - valid_count),
        "mean_step_weight": mean_step_w,
        "mean_valid_weight": mean_valid_w,
        "sl1_quad_occupancy_all": float(quad_occ_all.item()),
        "step_bin_stats": step_bin_stats,
        "step_aware_mode": step_aware_mode,
        "h_ref": float(h_ref),
    }


def run_t057_sad_forward_step(
    model: Any,
    batch_items: Sequence[dict[str, Any]],
    *,
    arm_spec: T057SADArmSpec,
    policy: Literal["stage2_tf"] = "stage2_tf",
    history_cap: int = 16,
    device: Any | None = None,
) -> dict[str, Any]:
    """Run causal V3c teacher-forced step loop + compute Arm C Step-Aware Delta loss vs target delta."""
    import torch

    if policy != "stage2_tf":
        raise T057SADConfigError(f"Arm C supports Stage-2 'stage2_tf' only, got {policy!r}")
    col = t053._collate_rollout_batch_v2(batch_items, device=device)

    # Verify transitions[..., 0] (local_step = tgt_prog - cur_prog) agrees with transitions[..., 4] (|h|)
    local_step = col["transitions"][:, :, 0]
    abs_step = col["transitions"][:, :, 4]
    tgt_minus_cur = col["transitions"][:, :, 3] - col["transitions"][:, :, 2]
    mask_b = col["step_mask"].bool()
    if bool(mask_b.any().item()):
        max_abs_diff = float((torch.abs(local_step[mask_b]) - abs_step[mask_b]).abs().max().item())
        max_prog_diff = float((tgt_minus_cur[mask_b] - local_step[mask_b]).abs().max().item())
        if max_abs_diff > 1e-5 or max_prog_diff > 1e-5:
            raise T057SADConfigError(
                f"Transition step coord consistency failed: abs_diff={max_abs_diff}, prog_diff={max_prog_diff}"
            )

    max_k = int(col["max_k"])
    hist_lat = col["prefix_latents"]
    hist_prog = col["prefix_progress"]
    hist_mask = col["prefix_mask"]

    preds_step: list[Any] = []
    tgt_step: list[Any] = []
    for k_idx in range(max_k):
        cur_input = col["true_step_current_latents_proxy"][:, k_idx, :]
        if k_idx > 0:
            prev_gt = col["target_latents_proxy"][:, k_idx - 1, :]
            prev_prog = col["step_progress"][:, k_idx - 1]
            hist_lat, hist_prog, hist_mask = t044._append_capped_history(
                hist_lat, hist_prog, hist_mask, prev_gt, prev_prog, history_cap=int(history_cap)
            )

        if getattr(model, "uses_semantic", False):
            th_in = col["text_hidden_states"]
            tm_in = col["text_valid_mask"]
        else:
            th_in = None
            tm_in = None

        out = model(
            anchor_latent=col["anchor_latent"],
            current_latent=cur_input,
            history_latents=hist_lat if getattr(model, "uses_trajectory", True) else None,
            history_progress=hist_prog if getattr(model, "uses_trajectory", True) else None,
            history_valid_mask=hist_mask if getattr(model, "uses_trajectory", True) else None,
            text_hidden_states=th_in,
            text_valid_mask=tm_in,
            transition=col["transitions"][:, k_idx, :],
            mode="local",
        )
        pred_delta = out["delta_local"]
        preds_step.append(pred_delta)
        tgt_step.append(col["target_latents_proxy"][:, k_idx, :] - cur_input)

    pred_all = torch.stack(preds_step, dim=1)
    tgt_all = torch.stack(tgt_step, dim=1)
    loss_d = compute_t057_sad_loss_components(
        pred_all,
        tgt_all,
        col["step_mask"],
        step_h=local_step,
        step_aware_mode=arm_spec.step_aware_mode,
        h_ref=arm_spec.h_ref,
        huber_beta=arm_spec.huber_beta,
        dir_weight=arm_spec.dir_weight,
        mag_weight=arm_spec.mag_weight,
        mag_loss_mode=arm_spec.mag_loss_mode,
        eps=arm_spec.eps,
        target_zero_threshold=arm_spec.target_zero_threshold,
    )
    return {"col": col, "pred_all": pred_all, "target_all": tgt_all, "losses": loss_d}


def _measure_sad_component_grad_telemetry(
    *,
    losses: Mapping[str, Any],
    arm_spec: T057SADArmSpec,
    active_params: Sequence[Any],
) -> dict[str, Any] | None:
    """Zero-perturbation component autograd telemetry matching T053 V2 protocol."""
    import torch

    param_list = list(active_params)
    if not param_list:
        return None
    dev = losses["total_loss"].device
    sl1_loss = losses["sl1_loss"]
    dir_loss = losses["dir_loss"]
    mag_loss = losses["mag_loss"]

    sl1_norm = (
        t053._grad_l2_norm(
            torch.autograd.grad(sl1_loss, param_list, retain_graph=True, allow_unused=True),
            torch,
            dev,
        )
        if getattr(sl1_loss, "requires_grad", False)
        else 0.0
    )

    dw = float(arm_spec.dir_weight)
    if dw > 0.0 and getattr(dir_loss, "requires_grad", False):
        dir_unw = t053._grad_l2_norm(
            torch.autograd.grad(dir_loss, param_list, retain_graph=True, allow_unused=True),
            torch,
            dev,
        )
    else:
        dir_unw = 0.0
    dir_norm = dw * dir_unw

    mw = float(arm_spec.mag_weight)
    if mw > 0.0 and arm_spec.mag_loss_mode != "none" and getattr(mag_loss, "requires_grad", False):
        mag_unw = t053._grad_l2_norm(
            torch.autograd.grad(mag_loss, param_list, retain_graph=True, allow_unused=True),
            torch,
            dev,
        )
    else:
        mag_unw = 0.0
    mag_norm = mw * mag_unw

    norms = {"sl1": sl1_norm, "dir_weighted": dir_norm, "mag_weighted": mag_norm}
    dominant = max(norms.items(), key=lambda kv: kv[1])[0]
    mag_over_sl1 = (mag_norm / sl1_norm) if sl1_norm > 1e-12 else None
    dir_over_sl1 = (dir_norm / sl1_norm) if sl1_norm > 1e-12 else None
    return {
        "grad_norm_sl1": float(sl1_norm),
        "grad_norm_dir_unweighted": float(dir_unw),
        "grad_norm_dir_weighted": float(dir_norm),
        "grad_norm_mag_unweighted": float(mag_unw),
        "grad_norm_mag_weighted": float(mag_norm),
        "dir_weighted_over_sl1_ratio": float(dir_over_sl1) if dir_over_sl1 is not None else None,
        "mag_weighted_over_sl1_ratio": float(mag_over_sl1) if mag_over_sl1 is not None else None,
        "dominant_component": dominant,
    }


def run_t057_sad_training_step(
    model: Any,
    opt: Any,
    active_params: Sequence[Any],
    batch_items: Sequence[dict[str, Any]],
    *,
    arm_spec: T057SADArmSpec,
    policy: Literal["stage2_tf"] = "stage2_tf",
    history_cap: int = 16,
    clip_grad_norm: float = 1.0,
    measure_component_grads: bool = False,
    device: Any | None = None,
) -> dict[str, Any]:
    """Execute one optimizer update with finiteness guard, clipping, and step-stratified telemetry."""
    import torch

    model.train()
    opt.zero_grad(set_to_none=True)
    fwd = run_t057_sad_forward_step(
        model,
        batch_items,
        arm_spec=arm_spec,
        policy=policy,
        history_cap=history_cap,
        device=device,
    )
    losses = fwd["losses"]
    total = losses["total_loss"]
    if not bool(torch.isfinite(total).all().item()):
        raise t053.T053ConfigError(f"Non-finite total_loss encountered on {arm_spec.arm_key}")

    comp_tel = (
        _measure_sad_component_grad_telemetry(losses=losses, arm_spec=arm_spec, active_params=active_params)
        if measure_component_grads
        else None
    )

    total.backward()
    pre_clip_norm = float(torch.nn.utils.clip_grad_norm_(active_params, max_norm=float(clip_grad_norm)).item())
    if not math.isfinite(pre_clip_norm):
        raise t053.T053ConfigError(f"Non-finite pre_clip_grad_norm encountered on {arm_spec.arm_key}")
    clip_thr = float(clip_grad_norm)
    grad_clipped = bool(pre_clip_norm > clip_thr)
    clip_scale = (clip_thr / pre_clip_norm) if (grad_clipped and pre_clip_norm > 0.0) else 1.0
    opt.step()

    out: dict[str, Any] = {
        "total_loss": float(total.item()),
        "sl1_loss": float(losses["sl1_loss"].item()),
        "dir_loss": float(losses["dir_loss"].item()),
        "mag_loss": float(losses["mag_loss"].item()),
        "mean_cosine": float(losses["mean_cosine"].item()),
        "valid_target_count": int(losses["valid_target_count"]),
        "active_step_count": int(losses["active_step_count"]),
        "target_zero_excluded_count": int(losses["target_zero_excluded_count"]),
        "mean_step_weight": float(losses["mean_step_weight"]),
        "mean_valid_weight": float(losses["mean_valid_weight"]),
        "sl1_quad_occupancy_all": float(losses["sl1_quad_occupancy_all"]),
        "step_bin_stats": losses["step_bin_stats"],
        "pre_clip_grad_norm": pre_clip_norm,
        "grad_clipped": grad_clipped,
        "clip_scale": float(clip_scale),
    }
    if comp_tel is not None:
        out["component_grad_telemetry"] = comp_tel
    return out


def summarize_t057_sad_stage_telemetry(
    step_records: Sequence[Mapping[str, Any]],
    *,
    clip_grad_norm: float = 1.0,
    telemetry_interval: int = 64,
) -> dict[str, Any]:
    """Summarize clipping, component grads, SmoothL1 quadratic occupancy, and step-bin stats."""
    base = t053.summarize_t053_v2_stage_telemetry(step_records, clip_grad_norm=float(clip_grad_norm))
    if not step_records:
        base["sad_telemetry_summary"] = {
            "sl1_quad_occupancy_mean": None,
            "mean_step_weight_avg": None,
            "mean_valid_weight_avg": None,
            "step_bins": {},
            "sampled_trace_count": 0,
        }
        return base

    occ_vals = [float(r["sl1_quad_occupancy_all"]) for r in step_records if "sl1_quad_occupancy_all" in r]
    w_step_vals = [float(r["mean_step_weight"]) for r in step_records if "mean_step_weight" in r]
    w_valid_vals = [float(r["mean_valid_weight"]) for r in step_records if "mean_valid_weight" in r]

    bin_summary: dict[str, Any] = {}
    for bname, _, _ in DEFAULT_H_BINS:
        b_recs = [r["step_bin_stats"][bname] for r in step_records if bname in r.get("step_bin_stats", {})]
        active_total = sum(int(br.get("active_steps", 0)) for br in b_recs)
        valid_total = sum(int(br.get("valid_target_steps", 0)) for br in b_recs)
        sl1_list = [float(br["sl1_mean"]) for br in b_recs if br.get("sl1_mean") is not None]
        occ_list = [float(br["sl1_quad_occupancy"]) for br in b_recs if br.get("sl1_quad_occupancy") is not None]
        dir_list = [float(br["unweighted_dir_loss_mean"]) for br in b_recs if br.get("unweighted_dir_loss_mean") is not None]
        mag_list = [float(br["unweighted_mag_loss_mean"]) for br in b_recs if br.get("unweighted_mag_loss_mean") is not None]
        mw_list = [float(br["mean_w"]) for br in b_recs if br.get("mean_w") is not None]
        bin_summary[bname] = {
            "active_steps_total": active_total,
            "valid_target_steps_total": valid_total,
            "mean_w": (sum(mw_list) / len(mw_list)) if mw_list else None,
            "sl1_mean": (sum(sl1_list) / len(sl1_list)) if sl1_list else None,
            "sl1_quad_occupancy_mean": (sum(occ_list) / len(occ_list)) if occ_list else None,
            "unweighted_dir_loss_mean": (sum(dir_list) / len(dir_list)) if dir_list else None,
            "unweighted_mag_loss_mean": (sum(mag_list) / len(mag_list)) if mag_list else None,
        }

    sampled_trace = [
        {
            "stage2_step": r.get("stage2_step", idx + 1),
            "sl1_quad_occupancy_all": r.get("sl1_quad_occupancy_all"),
            "mean_step_weight": r.get("mean_step_weight"),
            "mean_valid_weight": r.get("mean_valid_weight"),
            "step_bin_stats": r.get("step_bin_stats"),
            "component_grad_telemetry": r.get("component_grad_telemetry"),
        }
        for idx, r in enumerate(step_records)
        if "component_grad_telemetry" in r or ((idx + 1) % max(1, int(telemetry_interval)) == 0)
    ]

    base["sad_telemetry_summary"] = {
        "sl1_quad_occupancy_mean": (sum(occ_vals) / len(occ_vals)) if occ_vals else None,
        "sl1_quad_occupancy_min": min(occ_vals) if occ_vals else None,
        "sl1_quad_occupancy_max": max(occ_vals) if occ_vals else None,
        "mean_step_weight_avg": (sum(w_step_vals) / len(w_step_vals)) if w_step_vals else None,
        "mean_valid_weight_avg": (sum(w_valid_vals) / len(w_valid_vals)) if w_valid_vals else None,
        "step_bins": bin_summary,
        "sampled_trace_count": len(sampled_trace),
        "sampled_trace": sampled_trace,
    }
    return base


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _summarize_step_distribution(hs: Sequence[float], *, h_ref: float, step_aware_mode: str) -> dict[str, Any]:
    s_hs = sorted(float(x) for x in hs)
    ws = [compute_step_aware_weight_scalar(x, h_ref=h_ref, step_aware_mode=step_aware_mode) for x in s_hs]  # type: ignore[arg-type]
    n = len(s_hs)
    return {
        "count": n,
        "min_h": s_hs[0],
        "q05_h": _quantile_sorted(s_hs, 0.05),
        "q10_h": _quantile_sorted(s_hs, 0.10),
        "q25_h": _quantile_sorted(s_hs, 0.25),
        "median_h": _quantile_sorted(s_hs, 0.50),
        "q75_h": _quantile_sorted(s_hs, 0.75),
        "q90_h": _quantile_sorted(s_hs, 0.90),
        "max_h": s_hs[-1],
        "mean_w": sum(ws) / float(n),
        "effective_geom_fraction": sum(ws) / float(n),
        "frac_w_eq_1": sum(1 for x in ws if abs(x - 1.0) <= 1e-12) / float(n),
        "frac_w_lt_0_10": sum(1 for x in ws if x < 0.10) / float(n),
        "frac_w_lt_0_25": sum(1 for x in ws if x < 0.25) / float(n),
    }


def compute_stage2_h_ref_and_weights(
    cfg: T057SADConfig,
    *,
    adapter_dir: Path,
    splits_dir: Path,
    exclusion_manifest_path: Path,
    rem215_manifest_path: Path,
) -> dict[str, Any]:
    """Compute exact Stage-2 TRAIN364 h_ref and w(h) distribution from metadata ONLY (0 payload bytes)."""
    audit = t053.audit_500_1_metadata_only_v2(
        adapter_dir=Path(adapter_dir),
        splits_dir=Path(splits_dir),
        exclusion_manifest_path=Path(exclusion_manifest_path),
        rem215_manifest_path=Path(rem215_manifest_path),
        verify_canonical_shas=True,
    )
    if int(audit.get("payload_bytes_read", -1)) != 0:
        raise T057SADConfigError(f"Expected 0 payload bytes read, got {audit.get('payload_bytes_read')!r}")

    train364_ids = audit["train364_ids"]
    frames_by_id = audit["frames_by_id"]

    pooled_hs: list[float] = []
    by_k: dict[int, list[float]] = {1: [], 2: [], 4: []}
    per_seed: dict[str, Any] = {}
    schedule_hashes: dict[str, str] = {}

    for seed in cfg.seeds:
        sched = t053.build_t053_v2_stage1_stage2_schedule(
            train364_ids,
            frames_by_id,
            seed=int(seed),
            stage1_updates=512,
            stage2_updates=cfg.stage2_updates,
            batch_size=cfg.batch_size,
            history_cap=cfg.history_cap,
        )
        sk = f"seed_{seed}"
        got_sha = str(sched["summary"]["schedule_sha256"])
        exp_sha = cfg.pinned_schedule_sha256s[sk]
        if got_sha != exp_sha:
            raise T057SADConfigError(f"Schedule SHA mismatch for {sk}: {got_sha} != {exp_sha}")
        schedule_hashes[sk] = got_sha

        seed_hs: list[float] = []
        for batch in sched["stage2_batches"]:
            for sp in batch:
                k_val = int(sp["k_steps"])
                for coord in sp["transitions_coords"]:
                    local_step = float(coord[0])
                    cur_prog = float(coord[2])
                    tgt_prog = float(coord[3])
                    abs_step = float(coord[4])
                    if (
                        not math.isfinite(local_step)
                        or local_step <= 0.0
                        or abs(abs(local_step) - abs_step) > 1e-12
                        or abs((tgt_prog - cur_prog) - local_step) > 1e-12
                    ):
                        raise T057SADConfigError(
                            f"Invalid transition step in {sk}: local_step={local_step}, abs={abs_step}, dp={tgt_prog - cur_prog}"
                        )
                    seed_hs.append(local_step)
                    by_k.setdefault(k_val, []).append(local_step)
        pooled_hs.extend(seed_hs)
        per_seed[sk] = {
            "median_h": _quantile_sorted(sorted(seed_hs), 0.50),
            "count": len(seed_hs),
            "schedule_sha256": got_sha,
        }

    pooled_sorted = sorted(pooled_hs)
    measured_h_ref = _quantile_sorted(pooled_sorted, 0.50)
    if not math.isfinite(measured_h_ref) or measured_h_ref <= DEFAULT_H_REF_MIN:
        raise T057SADConfigError(f"Measured pooled h_ref is degenerate: {measured_h_ref!r}")
    if abs(measured_h_ref - cfg.arm.h_ref) > 1e-9:
        raise T057SADConfigError(
            f"Config arm.h_ref ({cfg.arm.h_ref}) disagrees with measured Stage-2 median ({measured_h_ref})"
        )

    probes = {
        label: {
            "h": float(val),
            "quad_cap_w": compute_step_aware_weight_scalar(val, h_ref=measured_h_ref, step_aware_mode="quad_cap"),
            "linear_cap_w": compute_step_aware_weight_scalar(val, h_ref=measured_h_ref, step_aware_mode="linear_cap"),
        }
        for label, val in CANONICAL_STEP_PROBES
    }

    return {
        "schema": T057_SAD_CORE_SCHEMA,
        "payload_bytes_read": int(audit["payload_bytes_read"]),
        "train364_ids_sha256": audit["train364_ids_sha256"],
        "reserve23_sealed": True,
        "heldout50_sealed": True,
        "excluded13_sealed": True,
        "schedule_sha256s": schedule_hashes,
        "measured_h_ref": float(measured_h_ref),
        "exact_rational_h_ref": "3/17",
        "pooled": _summarize_step_distribution(
            pooled_sorted, h_ref=measured_h_ref, step_aware_mode=cfg.arm.step_aware_mode
        ),
        "by_k_steps": {
            str(k): _summarize_step_distribution(vals, h_ref=measured_h_ref, step_aware_mode=cfg.arm.step_aware_mode)
            for k, vals in sorted(by_k.items())
        },
        "per_seed": per_seed,
        "canonical_discretization_probes": probes,
    }


def verify_t057_sad_shared_u512_checkpoints(cfg: T057SADConfig, *, t053_ckpt_root: Path) -> dict[str, Any]:
    """Verify file hashes and JSON manifests of T053 shared u512 starts & A/B u4096 anchors (ZERO torch.load)."""
    root = Path(t053_ckpt_root)
    u512_report: dict[str, Any] = {}
    for seed in cfg.seeds:
        sk = f"seed_{seed}"
        sdir = root / "shared_stage1" / sk / "u512"
        if not sdir.is_dir():
            raise T057SADConfigError(f"Missing shared Stage-1 u512 directory: {sdir.name}")
        pins = cfg.pinned_shared_stage1_u512_sha256s[sk]
        file_map = {
            "model_state_pt": sdir / "model_state.pt",
            "adamw_state_pt": sdir / "adamw_state.pt",
            "rng_and_schedule_state_json": sdir / "rng_and_schedule_state.json",
            "checkpoint_manifest_json": sdir / "checkpoint_manifest.json",
        }
        verified_hashes: dict[str, str] = {}
        for key, fpath in file_map.items():
            if not fpath.is_file():
                raise T057SADConfigError(f"Missing {sk}/u512 file: {fpath.name}")
            digest = t053.sha256_file(fpath)
            if digest != pins[key]:
                raise T057SADConfigError(f"Hash mismatch for {sk}/u512/{fpath.name}: {digest} != {pins[key]}")
            verified_hashes[key] = digest

        man = t044.strict_json_loads(file_map["checkpoint_manifest_json"].read_bytes())
        if (
            str(man.get("arm_key", "")) != "shared_stage1"
            or int(man.get("seed", -1)) != int(seed)
            or int(man.get("step", -1)) != 512
            or str(man.get("schedule_sha256", "")) != cfg.pinned_schedule_sha256s[sk]
        ):
            raise T057SADConfigError(f"Invalid shared Stage-1 u512 manifest semantics on {sk}")
        u512_report[sk] = {"verified": True, "hashes": verified_hashes}

    ref_u4096_report: dict[str, Any] = {}
    for arm_key, seed_map in cfg.pinned_t053_reference_u4096_sha256s.items():
        ref_u4096_report[arm_key] = {}
        for sk, exp_sha in seed_map.items():
            mpath = root / arm_key / sk / "u4096" / "model_state.pt"
            if not mpath.is_file():
                raise T057SADConfigError(f"Missing reference endpoint {arm_key}/{sk}/u4096/model_state.pt")
            digest = t053.sha256_file(mpath)
            if digest != exp_sha:
                raise T057SADConfigError(f"Reference endpoint hash mismatch {arm_key}/{sk}: {digest} != {exp_sha}")
            ref_u4096_report[arm_key][sk] = digest

    return {
        "torch_load_called": False,
        "shared_stage1_u512": u512_report,
        "reference_t053_u4096_models": ref_u4096_report,
    }


class T057CumulativeUpdateLedger:
    """Flock-protected ledger enforcing physical cumulative optimizer updates <= max_updates_total."""

    def __init__(self, ledger_path: Path, *, max_updates_total: int = 10752) -> None:
        self.path = Path(ledger_path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.max_updates_total = int(max_updates_total)

    def _with_lock(self, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                if self.path.is_file():
                    doc = t044.strict_json_loads(self.path.read_bytes())
                else:
                    doc = {
                        "schema": T057_LEDGER_SCHEMA,
                        "max_updates_total": self.max_updates_total,
                        "reserved_updates": 0,
                        "committed_updates": 0,
                        "aborted_pending_updates": 0,
                        "events": [],
                    }
                if int(doc.get("max_updates_total", -1)) != self.max_updates_total:
                    raise T057SADExecutionAuthError(
                        f"CUMULATIVE_LEDGER_CAP_MISMATCH:{doc.get('max_updates_total')}!={self.max_updates_total}"
                    )
                updated = fn(doc)
                t044.atomic_write_json(self.path, updated)
                return updated
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def snapshot(self) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                if not self.path.is_file():
                    return {
                        "schema": T057_LEDGER_SCHEMA,
                        "max_updates_total": self.max_updates_total,
                        "reserved_updates": 0,
                        "committed_updates": 0,
                    }
                return t044.strict_json_loads(self.path.read_bytes())
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def reserve_update(self, *, seed: int, stage2_step: int, global_step: int, attempt_index: int) -> int:
        def _op(doc: dict[str, Any]) -> dict[str, Any]:
            cur_res = int(doc.get("reserved_updates", 0))
            if cur_res >= self.max_updates_total:
                raise T057SADExecutionAuthError(
                    f"CUMULATIVE_UPDATE_CAP_EXCEEDED:reserved={cur_res}>=max={self.max_updates_total}"
                )
            nxt = cur_res + 1
            doc["reserved_updates"] = nxt
            doc["last_reserved"] = {
                "update_seq": nxt,
                "seed": int(seed),
                "stage2_step": int(stage2_step),
                "global_step": int(global_step),
                "attempt_index": int(attempt_index),
                "reserved_at_epoch": time.time(),
            }
            return doc

        return int(self._with_lock(_op)["reserved_updates"])

    def commit_update(self, *, update_seq: int, seed: int, stage2_step: int, global_step: int, attempt_index: int) -> int:
        def _op(doc: dict[str, Any]) -> dict[str, Any]:
            doc["committed_updates"] = int(doc.get("committed_updates", 0)) + 1
            doc["last_committed"] = {
                "update_seq": int(update_seq),
                "seed": int(seed),
                "stage2_step": int(stage2_step),
                "global_step": int(global_step),
                "attempt_index": int(attempt_index),
                "committed_at_epoch": time.time(),
            }
            return doc

        return int(self._with_lock(_op)["committed_updates"])


class T057OneShotNonceLedger:
    """Crash-safe atomic nonce ledger (`RESERVED -> COMPLETED | ABORTED`) under flock for T057-SAD."""

    def __init__(self, ledger_path: Path, *, stage: str = "t057_sad") -> None:
        self.ledger_path = Path(ledger_path)
        self.stage = str(stage)
        self.lock_path = self.ledger_path.with_suffix(self.ledger_path.suffix + ".lock")

    def _entry_key(self, nonce: str) -> str:
        return f"{self.stage}:{nonce}"

    def _with_lock(self, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                if self.ledger_path.is_file():
                    doc = t044.strict_json_loads(self.ledger_path.read_bytes())
                else:
                    doc = {"schema": T057_NONCE_LEDGER_SCHEMA, "stage": self.stage, "entries": {}}
                if doc.get("stage") != self.stage:
                    raise T057SADExecutionAuthError(
                        f"NONCE_LEDGER_STAGE_MISMATCH:{doc.get('stage')!r}!={self.stage!r}"
                    )
                updated = fn(doc)
                t044.atomic_write_json(self.ledger_path, updated)
                return updated
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def reserve(
        self,
        nonce: str,
        *,
        manifest_sha256: str,
        attempt_index: int = 1,
        resume_policy: str = "FRESH_ONLY",
    ) -> dict[str, Any]:
        if not T057_NONCE_RE.match(str(nonce)):
            raise T057SADExecutionAuthError(f"INVALID_NONCE_FORMAT:{nonce!r}")
        key = self._entry_key(str(nonce))

        def _op(doc: dict[str, Any]) -> dict[str, Any]:
            entries = doc.setdefault("entries", {})
            if key in entries:
                raise T057SADExecutionAuthError(f"ONE_SHOT_NONCE_ALREADY_CONSUMED:{key}:{entries[key]['status']}")
            entries[key] = {
                "stage": self.stage,
                "nonce_sha256": hashlib.sha256(str(nonce).encode("utf-8")).hexdigest(),
                "manifest_sha256": str(manifest_sha256),
                "attempt_index": int(attempt_index),
                "resume_policy": str(resume_policy),
                "status": "RESERVED",
                "reserved_at_epoch": time.time(),
            }
            return doc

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
            raise T057SADExecutionAuthError(f"INVALID_FINAL_NONCE_STATUS:{status!r}")
        key = self._entry_key(str(nonce))

        def _op(doc: dict[str, Any]) -> dict[str, Any]:
            entries = doc.setdefault("entries", {})
            if key not in entries:
                raise T057SADExecutionAuthError(f"NONCE_NOT_RESERVED:{key}")
            rec = entries[key]
            if rec.get("status") != "RESERVED":
                return doc
            rec["status"] = str(status)
            rec["reason"] = str(reason)
            rec["finalized_at_epoch"] = time.time()
            if counters is not None:
                rec["counters"] = dict(counters)
            return doc

        return self._with_lock(_op)["entries"][key]


def finalize_t057_nonce_ledger_if_reserved(
    nonce_ledger_path: Path,
    *,
    nonce: str,
    status: Literal["COMPLETED", "ABORTED"],
    reason: str,
    attempt_index: int,
    stage: str = "t057_sad",
) -> dict[str, Any]:
    """External supervisor cleanup converting any RESERVED nonce entry to ABORTED fail-closed."""
    p = Path(nonce_ledger_path)
    if not p.is_file():
        return {"updated": False, "reason": "LEDGER_FILE_NOT_CREATED"}
    ledger = T057OneShotNonceLedger(p, stage=stage)
    key = ledger._entry_key(str(nonce))
    with ledger.lock_path.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            doc = t044.strict_json_loads(p.read_bytes())
            entries = dict(doc.get("entries", {}))
            rec = entries.get(key)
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
                    "finalized_at_epoch": time.time(),
                }
            )
            entries[key] = rec_upd
            doc["entries"] = entries
            t044.atomic_write_json(p, doc)
            return {"updated": True, "previous_status": cur_status, "new_status": str(status)}
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def verify_t057_sad_execution_manifest(
    m_doc: Mapping[str, Any],
    *,
    cfg_raw: Mapping[str, Any],
    config_sha256: str,
    script_dir: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed exact-hash execution authorization gate for T057-SAD (all 12 scripts pinned)."""
    if not isinstance(m_doc, Mapping):
        raise T057SADExecutionAuthError("EXECUTION_MANIFEST_MUST_BE_JSON_OBJECT")
    if str(m_doc.get("schema", "")) != T057_SAD_EXECUTION_MANIFEST_SCHEMA:
        raise T057SADExecutionAuthError(f"INVALID_EXECUTION_MANIFEST_SCHEMA:{m_doc.get('schema')!r}")
    if str(m_doc.get("authorization_policy", "")) != t044.AUTHORIZATION_POLICY:
        raise T057SADExecutionAuthError("INVALID_AUTHORIZATION_POLICY")
    if str(m_doc.get("config_sha256", "")) != str(config_sha256):
        raise T057SADExecutionAuthError("EXECUTION_MANIFEST_CONFIG_SHA_MISMATCH")

    if not bool(m_doc.get("train364_dev50_released", False)):
        raise T057SADExecutionAuthError("TRAIN364_DEV50_NOT_RELEASED")
    if bool(m_doc.get("reserve23_released", True)) or not bool(m_doc.get("reserve23_sealed", False)):
        raise T057SADExecutionAuthError("RESERVE23_MUST_REMAIN_SEALED")
    if bool(m_doc.get("heldout50_released", True)) or not bool(m_doc.get("heldout50_sealed", False)):
        raise T057SADExecutionAuthError("HELDOUT50_MUST_REMAIN_SEALED")
    if not bool(m_doc.get("excluded13_sealed", False)):
        raise T057SADExecutionAuthError("EXCLUDED13_MUST_REMAIN_SEALED")

    nonce = str(m_doc.get("nonce", "")).strip()
    if len(nonce) < 8 or nonce.upper() in _PLACEHOLDER_STRINGS or nonce.startswith("REPLACE_WITH_"):
        raise T057SADExecutionAuthError("EXECUTION_MANIFEST_NONCE_INVALID")
    signoff_id = str(m_doc.get("owner_signoff_id", "")).strip()
    if len(signoff_id) < 4 or signoff_id.upper() in _PLACEHOLDER_STRINGS or signoff_id.startswith("PENDING_"):
        raise T057SADExecutionAuthError("EXECUTION_MANIFEST_OWNER_SIGNOFF_INVALID")

    sdir = Path(script_dir) if script_dir is not None else SCRIPT_DIR
    script_files = {
        "t032_core": "stc_stage_a_t032_v3_ladder_core_v1.py",
        "t044_core": "stc_stage_a_t044_unified_trainer_core_v2_2.py",
        "t044_supervisor": "stc_stage_a_t044_external_thermal_supervisor_v1_2.py",
        "t053_core_v2": "stc_stage_a_t053_full_trainer_core_v2.py",
        "t053_runner_v2": "stc_stage_a_t053_full_trainer_runner_v2.py",
        "t053_dev50_diag": "stc_stage_a_t053_v2_frozen_dev50_diagnostics_v1.py",
        "t056_cpu": "stc_stage_a_t056_cpu_operator_dynamics_v1.py",
        "t056_d1": "stc_stage_a_t056_d1_operator_discrimination_v1.py",
        **T057_OWN_SCRIPT_FILENAMES,
    }
    live_shas = {k: t053.sha256_file(sdir / fname) for k, fname in script_files.items()}
    cfg_pins = cfg_raw.get("pinned_script_sha256s", {})
    man_pins = m_doc.get("pinned_script_sha256s", {})
    if not isinstance(man_pins, Mapping):
        raise T057SADExecutionAuthError("MANIFEST_PINNED_SCRIPT_SHA256S_MISSING")
    for key, live_digest in live_shas.items():
        if str(cfg_pins.get(key, "")) != live_digest:
            raise T057SADExecutionAuthError(f"CONFIG_PINNED_SHA_MISMATCH:{key}")
        if str(man_pins.get(key, "")) != live_digest:
            raise T057SADExecutionAuthError(f"MANIFEST_PINNED_SHA_MISMATCH:{key}")

    if dict(m_doc.get("pinned_schedule_sha256s", {})) != dict(cfg_raw.get("pinned_schedule_sha256s", {})):
        raise T057SADExecutionAuthError("MANIFEST_SCHEDULE_SHA_MISMATCH")

    return {
        "authorized": True,
        "schema": T057_SAD_EXECUTION_MANIFEST_SCHEMA,
        "config_sha256": str(config_sha256),
        "nonce_sha256": hashlib.sha256(nonce.encode("utf-8")).hexdigest(),
        "owner_signoff_id": signoff_id,
        "live_script_sha256s": live_shas,
        "reserve23_sealed": True,
        "heldout50_sealed": True,
        "excluded13_sealed": True,
    }


def compute_t057_sad_resource_budget(
    cfg: T057SADConfig,
    *,
    h_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact matched Stage-2 exposure, local RTX 5080 thermal/VRAM/storage, and eval budgets."""
    n_seeds = len(cfg.seeds)
    s2_updates_total = n_seeds * cfg.stage2_updates  # 3 * 3584 = 10,752
    s2_exposures_total = s2_updates_total * cfg.batch_size  # 344,064
    s2_k_sum_per_seed = sum((1, 1, 2, 4)[i % 4] for i in range(cfg.stage2_updates))
    s2_transitions_per_seed = s2_k_sum_per_seed * cfg.batch_size  # 229,376
    s2_transitions_total = n_seeds * s2_transitions_per_seed  # 688,128

    t053_active_sec_per_update = 1482.3264 / 23040.0
    est_active_sec = s2_updates_total * t053_active_sec_per_update  # ~691.8 s

    # Storage: 1 rolling intermediate ckpt + max 3 final u4096 endpoints = max 4 active dirs (~279.5 MiB)
    # when rolling dir is deleted upon seed completion, plus < 15 MiB telemetry/DEV50/supervisor logs <= 512 MiB total out_dir.
    eval_points_per_seed = (cfg.stage2_updates // cfg.eval_interval_updates) + 1  # u512 baseline (1) + 7 Stage2 = 8
    total_eval_points = n_seeds * eval_points_per_seed  # 24

    return {
        "schema": T057_SAD_CORE_SCHEMA,
        "legal_train_partition": "TRAIN364",
        "reserve23_sealed": True,
        "heldout50_sealed": True,
        "excluded13_sealed": True,
        "precision_policy": cfg.precision_policy,
        "training_accounting": {
            "arm": cfg.arm.arm_key,
            "seeds": list(cfg.seeds),
            "stage1_updates_executed": 0,
            "stage1_init_source": "T053 V2 shared_stage1/{seed}/u512 (immutable SHA-pinned)",
            "stage2_updates_per_seed": cfg.stage2_updates,
            "stage2_updates_total_3seeds": s2_updates_total,
            "max_physical_updates_total_all_attempts": cfg.max_updates_total,
            "t053_stage2_updates_2arms_3seeds": 2 * s2_updates_total,
            "stage2_exposures_total": s2_exposures_total,
            "stage2_supervised_transitions_per_seed": s2_transitions_per_seed,
            "stage2_supervised_transitions_total": s2_transitions_total,
            "baseline_arms_rerun": False,
            "stage2_fraction_of_t053_full_updates": s2_updates_total / 23040.0,
        },
        "eval_and_post_diagnostics_budget": {
            "dev50_eval_points_per_seed": eval_points_per_seed,
            "dev50_eval_schedule_note": "1 explicit shared u512 baseline eval (step_offset=0) + 7 Stage-2 evals (512..3584) per seed; 0 extra train updates.",
            "dev50_total_eval_points_3seeds": total_eval_points,
            "dev50_panels_per_eval_point": ["causal_corrected", "independent_rise_corrected"],
            "dev50_eval_items_per_panel": 196,
            "post_training_execution_order": "DEV50 endpoints -> native N5/N15/N30 CPU rollouts (750) -> D1 CPU protocol (<=264)",
            "post_training_native_n5_n15_n30_cpu_forwards": 750,
            "post_training_native_breakdown": "3 seeds x 5 prompts x (5 + 15 + 30) forwards on Arm C (reuses cached prompts & frozen A/B T056 = 0)",
            "post_training_d1_arm_c_cpu_forwards_max": 264,
            "post_training_d1_breakdown": "120 fixed_B (C0..C3) + 120 native_C (C0..C3) + 12 zero-step + 12 repeats (first 2 lexicographic prompts/seed frozen pre-run; counts all physical calls/retries)",
            "prior_calls": 0,
            "decoder_gpu_calls_now": 0,
            "future_visual_phase_note": "NOT RELEASED NOW: real 20-30 step native AR, N+1 decoded states, fixed K22/noise, matched controls, blinded process rubric",
            "gpu_training_runs": 1,
        },
        "compute_and_vram_envelope": {
            "target_execution_environment": "local_rtx5080_laptop ONLY (no server GPU required; no CPU fallback for live training)",
            "expected_gpu_uuid": cfg.expected_gpu_uuid,
            "local_rtx5080_thermal_limits_c": {
                "start_max_c": int(cfg.hardware_and_thermal_profile["gpu_temp_start_max_c"]),
                "warning_c": int(cfg.hardware_and_thermal_profile["gpu_temp_warning_c"]),
                "watchdog_abort_c": int(cfg.hardware_and_thermal_profile["gpu_temp_watchdog_max_c"]),
                "policy_abort_c": int(cfg.hardware_and_thermal_profile["gpu_temp_policy_abort_c"]),
                "mem_abort_c": int(cfg.hardware_and_thermal_profile["gpu_mem_temp_watchdog_max_c"]),
            },
            "t053_observed_active_sec_per_update": round(t053_active_sec_per_update, 6),
            "estimated_arm_c_active_gpu_sec": round(est_active_sec, 1),
            "estimated_thermal_cooldown_sec_range": [180.0, 360.0],
            "estimated_wall_sec_range": [round(est_active_sec + 180.0, 1), round(est_active_sec + 360.0, 1)],
            "wall_timeout_cap_sec": int(cfg.hardware_and_thermal_profile["wall_timeout_sec"]),
            "min_free_vram_mib": int(cfg.hardware_and_thermal_profile["min_free_vram_mib"]),
            "shared_gpu_vram_headroom_mib": int(cfg.hardware_and_thermal_profile["shared_gpu_vram_headroom_mib"]),
            "t053_observed_peak_delta_vram_mib": 854.0,
            "t053_observed_peak_total_vram_mib": 2789.0,
            "task_peak_vram_budget_mib": int(cfg.hardware_and_thermal_profile["task_peak_vram_budget_mib"]),
            "estimated_peak_total_out_dir_mib": 295.0,
            "total_out_dir_storage_budget_mib": int(cfg.hardware_and_thermal_profile["checkpoint_storage_budget_mib"]),
            "storage_budget_scope": "Recursive out_dir total including checkpoints, resume_state, supervisor telemetry, transient writes, and failure artifacts",
        },
        "hardware_and_thermal_profile": dict(cfg.hardware_and_thermal_profile),
        "stage2_h_ref_summary": dict(h_stats) if h_stats is not None else {"h_ref": cfg.arm.h_ref, "exact": "3/17"},
    }


def build_t057_sad_acceptance_criteria() -> dict[str, Any]:
    """Return DS-revised prospective acceptance criteria T1..T3, G1, and M1..M3 (decision heuristics)."""
    return {
        "schema": T057_SAD_CORE_SCHEMA,
        "frozen_baselines": T053_OBSERVED_DEV50_BASELINES,
        "scientific_status_note": (
            "DS prospective decision heuristics anchored to T053 V2 / D1 baselines (NOT formal hypothesis tests). "
            "Report all 3 seeds individually alongside 3-seed per-video paired summaries (3 seeds are NOT 150 independent videos). "
            "DEV50 proxy evaluation is development evidence, not held-out or visual success."
        ),
        "telemetry_and_operator_criteria": {
            "T1_gradient_balance_and_clipping": {
                "description": "Stage-2 component gradient ratio and clipping remain bounded below Arm B instability across all 3 seeds.",
                "arm_c_target_mag_weighted_over_sl1_mean": "< 2.0 (3-seed mean AND per-seed reporting; vs Arm B 2.616 / 3.271 / 3.682)",
                "arm_c_target_clip_rate": "< 0.005 (vs Arm B 0.56% - 0.81%, Arm A 0.0%)",
                "arm_c_target_finitediff_or_nan": "0 NaN/Inf steps; telemetry logged at 64-update cadence incl. prospective Arm C sl1_quad_occupancy",
            },
            "T2_small_step_rate_restraint": {
                "description": "On post-training D1 protocol (native C contexts after N5/N30 rollout), suppress small-step speed excess without collapsing C0 large-step dynamics or trajectories.",
                "branch_1_within_arm_c": ">= 25/30 native C (C0, C1) seed-prompt pairs satisfy q_S / q_L < 2.0.",
                "branch_2_excess_reduction_separate_contexts": (
                    "Exact excess reduction ER(ctx) = (mean(B/A) - mean(C/A)) / (mean(B/A) - 1) >= 0.50 on paired seed/prompt native h_S, "
                    "evaluated for C0 and C1 SEPARATELY (NEVER pooled across different context types)."
                ),
                "large_step_non_collapse_guard": (
                    "C0 q_L(h=1/5) >= 0.70 * q_L(Arm A) per-seed mean across seeds 17, 42, 101 AND report ALL N5/N15/N30 native "
                    "trajectory path lengths and endpoint norms (not merely > 0)."
                ),
            },
            "T3_sl1_unweighted_and_zero_step_exactness": {
                "description": "Unweighted SmoothL1 invariance + exact zero-step identity Delta_local(h=0)=0 + repeat parity across all 3 seeds.",
                "required": True,
            },
            "G1_directional_diversity_essential_geometry": {
                "description": "Essential directional-diversity guard rejecting degenerate uniform-axis solutions (based on D1 Arm B rank ~1 vs Arm A ~4.3-4.7).",
                "native_c1_hs_eff_rank_per_seed": ">= 2.0 on EACH seed (17, 42, 101) under native C1 h_S",
                "native_c1_hs_resultant_R_per_seed": "<= 0.95 on EACH seed (17, 42, 101) under native C1 h_S",
                "fixed_b_spectra_and_angles_reporting": (
                    "Report paired fixed-B-input cohort spectra, eff_rank, R, step angles cos(r_S, r_L)/angle_deg, and angle change vs Arm B "
                    "(descriptive reporting without claiming exact step invariance)."
                ),
                "rank_gate_veto_rule": "Do NOT promote Arm C if T2 rate reduction passes while G1 directional diversity fails; treat mixed outcomes as informative negative.",
            },
        },
        "metric_criteria_dev50_corrected_panels": {
            "M1_local_accuracy_recovery": {
                "description": "Recover SmoothL1 local step accuracy relative to Arm B (0.355304) toward Arm A (0.334728), retaining explicit Hold comparator.",
                "threshold": "3-seed mean sl1 <= 0.3400 AND upper 95% B2000 paired CI(C - B) < 0.0 (report per-seed + Hold comparison explicitly).",
            },
            "M2_direction_preservation_descriptive": {
                "description": "Descriptive directional cosine preservation and caption discrimination.",
                "threshold": (
                    "3-seed mean C cosine > 0.002188 (Arm A) AND lower 95% paired CI(C - B) >= -0.01 (practical prospective tolerance, NOT justified equivalence) "
                    "AND correct_minus_wrong > 0 per seed with B2000 CI reported (no claim semantic conditioning is proven by inequality alone)."
                ),
            },
            "M3_magnitude_preservation": {
                "description": "Retain major magnitude log-ratio error reduction vs Arm A (1.097041), keeping Arm B scale benefit (0.508321).",
                "threshold": "3-seed mean mag_log_err_1e4 <= 0.75 AND upper 95% B2000 paired CI(C - A) < -0.25.",
            },
        },
        "decision_outcomes": {
            "PROMOTE_ARM_C": "T1, T2, T3, G1, M1, M2, M3 all pass across per-seed & paired gates -> eligible for Article 3 positive synthesis / bounded visual proposal.",
            "MIXED_HOLD": "T1-T3 pass while G1 or one of M1..M3 is mixed/fails -> retain as bounded negative/mixed mechanistic evidence; no ad-hoc HPO.",
            "REJECT_ARM_C": "Failure of T1/T3 OR G1 collapse (eff_rank < 2.0 or R > 0.95) OR simultaneous M1+M3 degradation vs B/A -> freeze negative result for Article 3.",
        },
        "methodological_limitations_and_non_overclaims": [
            "Metadata mean weight 0.692173 reflects schedule sampling density, NOT actual gradient attenuation or valid-target-weighted mean.",
            "SmoothL1 quadratic occupancy is prospective for Arm C only; unavailable in T053 V2 logs.",
            "w(h) acts during training loss computation only; single Arm C intervention cannot isolate step-size dependence from overall weaker geometry regularization, prove causal contribution of individual loss terms, or prove superior decoded video quality.",
            "Post-training A native D1 outputs are a descriptive comparator (not fixed-input A/C pair); B fixed-input D1 contexts remain exact paired input comparator.",
            "No claim of Hold superiority without explicit held-out/visual evidence.",
        ],
    }
