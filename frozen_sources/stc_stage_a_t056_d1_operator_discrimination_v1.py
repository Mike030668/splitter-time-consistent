#!/usr/bin/env python3
"""STC-T056-D1: Frozen Operator Rate and History Discrimination (CPU-only).

Implements the canonical DS specification STC_T056_D1_BINDING_DESIGN_AND_ARCHITECT_TASK_20261214:
- Strictly CPU-only FP32 eval()/no_grad() inference on frozen T053 V3c checkpoints (seeds 17, 42, 101; Arm A, Arm B).
- Evaluates 4 contexts at fixed normalized progress p = 0.4 before cap16 history eviction:
    C0: current z5[2],  history [z5[0], z5[1], z5[2]],        nodes [0.0, 0.2, 0.4]
    C1: current z30[12], history z30[0..12] (13 tokens),      nodes j/30 for j=0..12
    C2: current z30[12], history [z30[0], z30[6], z30[12]],   nodes [0.0, 0.2, 0.4]
    C3: current z30[12], history [z30[0], z5[1], z30[12]],    nodes [0.0, 0.2, 0.4]
- Two matched-representation step sizes: h_L = 1/5 (5-step schedule at k=2->3), h_S = 1/30 (30-step schedule at k=12->13).
- Hard physical forward budget guard: max 264 calls (240 core + 12 zero-step + 12 repeatability).
- Pure FP64 offline reductions, validity/floor guards (1e-6), spectral Gram metrics, coordinate concentration,
  and descriptive routing heuristics (not formal hypothesis testing).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
GDRIVE_ROOT = CONTROL_ROOT / os.environ.get("STC_REPORTS_ROOT", "reports")

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t055_frozen_visual_core_v1 as t055_core  # noqa: E402
import stc_stage_a_t055b_historical_prompts_core_v1 as t055b  # noqa: E402
import stc_stage_a_t056_cpu_operator_dynamics_v1 as t056_cpu  # noqa: E402
import stc_stage_a_t056_cross_seed_cpu_v1 as t056_cross  # noqa: E402


D1_PLAN_SCHEMA = "stc_t056_d1_frozen_plan_v1"
D1_SUMMARY_SCHEMA = "stc_t056_d1_summary_v1"
D1_BUDGET_SCHEMA = "stc_t056_d1_budget_and_environment_v1"
D1_CONTRAST_SCHEMA = "stc_t056_d1_contrasts_v1"

SEEDS: tuple[int, ...] = (17, 42, 101)
ARMS: tuple[str, ...] = (t055b.ARM_A_KEY, t055b.ARM_B_KEY)
CONTEXT_IDS: tuple[str, ...] = ("C0", "C1", "C2", "C3")
STEP_IDS: tuple[str, ...] = ("hL", "hS")

H_LONG: float = 1.0 / 5.0
H_SHORT: float = 1.0 / 30.0
STEP_MAP: dict[str, float] = {"hL": H_LONG, "hS": H_SHORT}

DELTA_NORM_MIN: float = 1e-6
RATE_NORM_MIN: float = 1e-6
PARITY_TOL: float = 1e-5
CONSISTENCY_TOL: float = 1e-5
SPECTRAL_NEG_TOL: float = -1e-12

MAX_CORE_FORWARDS: int = 240
MAX_ZERO_STEP_FIXTURES: int = 12
MAX_REPEAT_FIXTURES: int = 12
MAX_TOTAL_FORWARDS: int = 264  # 240 + 12 + 12

MAX_HISTORY_LEN_FOR_D1: int = 13  # All D1 contexts have length <= 13 < cap16

THRESH_B_RATIO: float = 2.0
THRESH_ANGLE_DEG: float = 15.0
THRESH_AMP_RATIO: float = 1.25
THRESH_LOG_AMP: float = math.log(THRESH_AMP_RATIO)
MIN_CONSISTENT_PROMPTS_PER_SEED: int = 4

EXPECTED_GOVERNANCE_SHAS: dict[str, str] = {
    "STC_T056_D1_BINDING_DESIGN_AND_ARCHITECT_TASK_20261214.md": (
        "68c4bb5294158470648d2745e4ed20039f59cf5ebea959f4153b2d7b2558f291"
    ),
    "STC_OFL_AR_FINITE_DIFFERENCE_DS_REVIEW_20261214.md": (
        "a50aed204edd23b6e07bc000f2d5aa2d5100bce7e140a49b81d8cc16192ca242"
    ),
    "STC_RESEARCH_FIRST_AND_ENGINEERING_AUTONOMY_POLICY_V1.md": (
        "1b8ab7577d6182d974287a12b4edc64e656bf3934e610af4ea1b72772b196552"
    ),
    "t032_v3_ladder_core_v1.py": (
        "85a5b45426ab2cd573d6d72ab1c46709f7b66d23a2add6d36b89b19efcbc2653"
    ),
    "t056_cpu_trajectories_compact.npz": (
        "3e0b48cbda1bd1b959d472a35551e8c41a202e80a3790e5d43c0ead4e1732e89"
    ),
    "t056_cross_seed_17_101_trajectories_compact.npz": (
        "373a3250d437a8741bbc6e1788a9b47a058f533025f3b38d1177f2b31fc15636"
    ),
    "t055b_prior_embeds.npz": (
        "b9dda1ba568a0d0db3fd012ffa48d6c5e70c766b38bd783df3214fcfec2e4e77"
    ),
}

CONTRAST_SPECS: tuple[dict[str, str], ...] = (
    {
        "contrast_id": "C2_to_C3",
        "base_context": "C2",
        "alt_context": "C3",
        "contrast_label": "isolated_middle_history_splice",
        "notes": "Same current state z30[12] and nodes [0.0, 0.2, 0.4]; replaces middle token z30[6] with z5[1].",
    },
    {
        "contrast_id": "C1_to_C2",
        "base_context": "C1",
        "alt_context": "C2",
        "contrast_label": "history_sampling_length_content_package",
        "notes": "Same current state z30[12]; compresses 13-token history z30[0..12] to 3-token subsample [z30[0], z30[6], z30[12]].",
    },
    {
        "contrast_id": "C0_to_C1",
        "base_context": "C0",
        "alt_context": "C1",
        "contrast_label": "joint_current_plus_history",
        "notes": "Confounded current-state plus history shift comparing N5 branch (z5[2], len 3) vs N30 branch (z30[12], len 13).",
    },
)


class D1ExecutionError(RuntimeError):
    """Raised when STC-T056-D1 invariants, budget guards, or contracts fail."""


class GlobalBudgetWrapper:
    """Strict global physical-forward counter enforcing <= MAX_TOTAL_FORWARDS."""

    def __init__(
        self,
        model: torch.nn.Module,
        model_label: str,
        shared_ledger: list[dict[str, Any]],
        max_total: int = MAX_TOTAL_FORWARDS,
    ) -> None:
        self._model = model
        self._label = model_label
        self._ledger = shared_ledger
        self._max_total = int(max_total)
        self.current_tag: str = "untagged"
        self.current_prompt_id: str = ""
        self.current_context_id: str = ""
        self.current_step_id: str = ""

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        if len(self._ledger) >= self._max_total:
            raise D1ExecutionError(
                f"Global physical forward cap exceeded ({self._max_total}); refusing call {self.current_tag}"
            )
        idx = len(self._ledger) + 1
        self._ledger.append(
            {
                "call_index": idx,
                "model_label": self._label,
                "tag": self.current_tag,
                "prompt_id": self.current_prompt_id,
                "context_id": self.current_context_id,
                "step_id": self.current_step_id,
            }
        )
        return self._model(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _model_param_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name in sorted(model.state_dict().keys()):
        t = model.state_dict()[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _safe_float(val: float | None) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return float(val)


def _logical_ref(path: Path) -> str:
    """Return a clean logical artifact reference free of host-specific mount prefixes."""
    resolved = Path(path).resolve()
    try:
        rel = resolved.relative_to(GDRIVE_ROOT.resolve())
        return f"<GDRIVE_DS>/{rel.as_posix()}"
    except ValueError:
        pass
    try:
        rel = resolved.relative_to(CONTROL_ROOT.resolve())
        return f"<CONTROL_TASKS>/{rel.as_posix()}"
    except ValueError:
        pass
    return resolved.name


def default_paths() -> dict[str, Path]:
    return {
        "d1_spec": GDRIVE_ROOT / "03_coordination" / "ds_reviews" / "STC_T056_D1_BINDING_DESIGN_AND_ARCHITECT_TASK_20261214.md",
        "d1_parent_review": GDRIVE_ROOT / "03_coordination" / "ds_reviews" / "STC_OFL_AR_FINITE_DIFFERENCE_DS_REVIEW_20261214.md",
        "autonomy_policy": GDRIVE_ROOT / "00_governance" / "STC_RESEARCH_FIRST_AND_ENGINEERING_AUTONOMY_POLICY_V1.md",
        "t032_core": CONTROL_ROOT / "scripts" / "stc_stage_a_t032_v3_ladder_core_v1.py",
        "seed42_npz": (
            GDRIVE_ROOT
            / "03_coordination"
            / "architect_reports"
            / "STC_STAGE_A_T056_CPU_OPERATOR_DYNAMICS_V1_20261211"
            / "arrays"
            / "t056_cpu_trajectories_compact.npz"
        ),
        "seed17_101_npz": (
            GDRIVE_ROOT
            / "03_coordination"
            / "architect_reports"
            / "STC_STAGE_A_T056_VISUAL_AND_CROSS_SEED_V1_20261211"
            / "arrays"
            / "t056_cross_seed_17_101_trajectories_compact.npz"
        ),
        "t055b_task_dir": CONTROL_ROOT / "tasks" / "T055B_HISTORICAL_PROMPTS",
        "prior_embeds_npz": CONTROL_ROOT / "tasks" / "T055B_HISTORICAL_PROMPTS" / "work" / "t055b_prior_embeds.npz",
        "support_receipt": (
            GDRIVE_ROOT
            / "03_coordination"
            / "architect_reports"
            / "STC_STAGE_A_T056_CPU_OPERATOR_DYNAMICS_V1_20261211"
            / "receipts"
            / "t056_train364_schedule_support.json"
        ),
        "t053_run_out_dir": Path(t055_core.DEFAULT_T053_RUN_OUT_DIR),
        "t053_config_path": Path(t055_core.DEFAULT_T053_CONFIG_PATH),
    }


def verify_governance_and_inputs(paths: Mapping[str, Path]) -> dict[str, dict[str, str]]:
    """Verify exact SHA-256 hashes of binding DS specs, governance, T032 core, and frozen T056 arrays."""
    key_map = [
        ("d1_spec", "STC_T056_D1_BINDING_DESIGN_AND_ARCHITECT_TASK_20261214.md"),
        ("d1_parent_review", "STC_OFL_AR_FINITE_DIFFERENCE_DS_REVIEW_20261214.md"),
        ("autonomy_policy", "STC_RESEARCH_FIRST_AND_ENGINEERING_AUTONOMY_POLICY_V1.md"),
        ("t032_core", "t032_v3_ladder_core_v1.py"),
        ("seed42_npz", "t056_cpu_trajectories_compact.npz"),
        ("seed17_101_npz", "t056_cross_seed_17_101_trajectories_compact.npz"),
        ("prior_embeds_npz", "t055b_prior_embeds.npz"),
    ]
    custody: dict[str, dict[str, str]] = {}
    for pkey, expected_name in key_map:
        path = Path(paths[pkey])
        if not path.is_file():
            raise D1ExecutionError(f"Missing frozen input file: {path.name}")
        actual = _sha256_file(path)
        expected = EXPECTED_GOVERNANCE_SHAS[expected_name]
        if actual != expected:
            raise D1ExecutionError(
                f"SHA-256 mismatch on {expected_name}: got {actual}, expected {expected}"
            )
        custody[expected_name] = {
            "logical_ref": _logical_ref(path),
            "sha256": actual,
            "verified": "true",
        }
    sup_path = Path(paths["support_receipt"])
    if not sup_path.is_file():
        raise D1ExecutionError("Missing frozen t056_train364_schedule_support.json")
    custody["t056_train364_schedule_support.json"] = {
        "logical_ref": _logical_ref(sup_path),
        "sha256": _sha256_file(sup_path),
        "verified": "true",
    }
    return custody


def build_context_tensors(
    traj_n5: np.ndarray,
    traj_n30: np.ndarray,
    *,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Construct C0, C1, C2, C3 context tensors from frozen N5 and N30 trajectories at p = 0.4."""
    if traj_n5.shape != (6, 1280) or traj_n30.shape != (31, 1280):
        raise D1ExecutionError(
            f"Unexpected trajectory shapes: n5={tuple(traj_n5.shape)}, n30={tuple(traj_n30.shape)}"
        )
    if not (np.all(np.isfinite(traj_n5)) and np.all(np.isfinite(traj_n30))):
        raise D1ExecutionError("Non-finite values in frozen reference trajectory")

    z5 = torch.from_numpy(traj_n5.astype(np.float32, copy=True)).to(device=device, dtype=torch.float32)
    z30 = torch.from_numpy(traj_n30.astype(np.float32, copy=True)).to(device=device, dtype=torch.float32)

    if float(torch.max(torch.abs(z5[0] - z30[0])).item()) > 1e-6:
        raise D1ExecutionError("z5[0] and z30[0] anchor states diverge beyond 1e-6")

    def _pack(cur: torch.Tensor, hist_list: list[torch.Tensor], nodes: list[float], expected_next_l: np.ndarray | None, expected_next_s: np.ndarray | None) -> dict[str, Any]:
        h_lat = torch.stack(hist_list, dim=0).unsqueeze(0)
        h_prog = torch.tensor([nodes], dtype=torch.float32, device=device)
        h_mask = torch.ones((1, len(hist_list)), dtype=torch.bool, device=device)
        if h_lat.shape[1] > MAX_HISTORY_LEN_FOR_D1 or h_lat.shape[1] >= 16:
            raise D1ExecutionError(f"History length {h_lat.shape[1]} violates D1 cap16 invariant")
        return {
            "current_latent": cur.unsqueeze(0),
            "history_latents": h_lat,
            "history_progress": h_prog,
            "history_valid_mask": h_mask,
            "history_len": len(hist_list),
            "nodes": [float(x) for x in nodes],
            "expected_next": {
                "hL": None if expected_next_l is None else expected_next_l.astype(np.float32, copy=True),
                "hS": None if expected_next_s is None else expected_next_s.astype(np.float32, copy=True),
            },
        }

    return {
        "C0": _pack(
            z5[2],
            [z5[0], z5[1], z5[2]],
            [0.0, 0.2, 0.4],
            traj_n5[3],
            None,
        ),
        "C1": _pack(
            z30[12],
            [z30[j] for j in range(13)],
            [float(j) / 30.0 for j in range(13)],
            None,
            traj_n30[13],
        ),
        "C2": _pack(
            z30[12],
            [z30[0], z30[6], z30[12]],
            [0.0, 0.2, 0.4],
            None,
            None,
        ),
        "C3": _pack(
            z30[12],
            [z30[0], z5[1], z30[12]],
            [0.0, 0.2, 0.4],
            None,
            None,
        ),
    }


def _to_f64_1d(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(out)):
        raise D1ExecutionError("Non-finite value encountered during FP64 vector reduction")
    return out


def compute_step_vector_metrics(
    delta_local: np.ndarray,
    h_value: float,
    *,
    delta_norm_min: float = DELTA_NORM_MIN,
    rate_norm_min: float = RATE_NORM_MIN,
) -> dict[str, Any]:
    """Compute step amplitude, effective rate, unit direction, and coordinate concentration from raw delta_local."""
    d = _to_f64_1d(delta_local)
    h = float(h_value)
    if h <= 0.0:
        raise ValueError(f"Step size h must be strictly positive, got {h}")
    r = d / h
    a = float(np.linalg.norm(d))
    q = float(np.linalg.norm(r))

    reason = ""
    if a <= delta_norm_min and q <= rate_norm_min:
        reason = "delta_and_rate_below_floor"
    elif a <= delta_norm_min:
        reason = "delta_below_floor"
    elif q <= rate_norm_min:
        reason = "rate_below_floor"

    valid = (a > delta_norm_min) and (q > rate_norm_min)
    if valid:
        u = r / q
        sq = r * r
        total_sq = float(np.sum(sq))
        top1_idx = int(np.argmax(sq))
        top1_sign = 1 if float(r[top1_idx]) >= 0.0 else -1
        c1_energy = float(sq[top1_idx] / total_sq)
        top5 = np.sort(sq)[-5:]
        c5_energy = float(np.sum(top5) / total_sq)
    else:
        u = None
        top1_idx = None
        top1_sign = None
        c1_energy = None
        c5_energy = None

    return {
        "h": h,
        "delta": d,
        "rate": r,
        "delta_norm": a,
        "rate_norm": q,
        "valid": bool(valid),
        "invalid_reason": reason,
        "unit_rate": u,
        "c1_energy": c1_energy,
        "c5_energy": c5_energy,
        "top1_coord_index": top1_idx,
        "top1_coord_sign": top1_sign,
    }


def _safe_cos_and_angle(v1: np.ndarray, n1: float, v2: np.ndarray, n2: float) -> tuple[float, float]:
    c = float(np.clip(float(np.dot(v1, v2)) / (n1 * n2), -1.0, 1.0))
    ang = float(np.degrees(math.acos(c)))
    return c, ang


def compute_rate_pair_metrics(
    step_L: Mapping[str, Any],
    step_S: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute finite-difference scaling exponent gamma, rate divergence D, and step rotation."""
    d_L = _to_f64_1d(step_L["delta"])
    d_S = _to_f64_1d(step_S["delta"])
    r_L = _to_f64_1d(step_L["rate"])
    r_S = _to_f64_1d(step_S["rate"])
    h_L = float(step_L["h"])
    h_S = float(step_S["h"])

    delta_diff_l2 = float(np.linalg.norm(d_S - d_L))
    rate_diff_l2 = float(np.linalg.norm(r_S - r_L))
    both_valid = bool(step_L["valid"]) and bool(step_S["valid"])

    if not both_valid:
        reasons = [x for x in (step_L.get("invalid_reason", ""), step_S.get("invalid_reason", "")) if x]
        return {
            "valid": False,
            "invalid_reason": ";".join(reasons) if reasons else "below_floor",
            "gamma": None,
            "D": None,
            "gamma_residual": None,
            "cos_rS_rL": None,
            "angle_deg": None,
            "rate_diff_l2": rate_diff_l2,
            "delta_diff_l2": delta_diff_l2,
        }

    a_L = float(step_L["delta_norm"])
    a_S = float(step_S["delta_norm"])
    q_L = float(step_L["rate_norm"])
    q_S = float(step_S["rate_norm"])
    log_h_ratio = math.log(h_S / h_L)
    gamma = math.log(a_S / a_L) / log_h_ratio
    D = math.log(q_S / q_L)
    gamma_residual = abs(gamma - (1.0 + D / log_h_ratio))
    cos_val, ang_deg = _safe_cos_and_angle(r_S, q_S, r_L, q_L)

    return {
        "valid": True,
        "invalid_reason": "",
        "gamma": float(gamma),
        "D": float(D),
        "gamma_residual": float(gamma_residual),
        "cos_rS_rL": float(cos_val),
        "angle_deg": float(ang_deg),
        "rate_diff_l2": rate_diff_l2,
        "delta_diff_l2": delta_diff_l2,
    }


def compute_history_contrast_metrics(
    base_L: Mapping[str, Any],
    base_S: Mapping[str, Any],
    alt_L: Mapping[str, Any],
    alt_S: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute fixed-h amplitude shifts H_h, rate-x-history interaction I, angles, and vector interaction."""
    r_bL = _to_f64_1d(base_L["rate"])
    r_bS = _to_f64_1d(base_S["rate"])
    r_aL = _to_f64_1d(alt_L["rate"])
    r_aS = _to_f64_1d(alt_S["rate"])

    diff_vec_L = r_aL - r_bL
    diff_vec_S = r_aS - r_bS
    diff_l2_L = float(np.linalg.norm(diff_vec_L))
    diff_l2_S = float(np.linalg.norm(diff_vec_S))

    vec_I = (r_aS - r_aL) - (r_bS - r_bL)
    vec_I_norm = float(np.linalg.norm(vec_I))
    base_step_diff = r_bS - r_bL
    base_step_diff_norm = float(np.linalg.norm(base_step_diff))

    valid_L = bool(base_L["valid"]) and bool(alt_L["valid"])
    valid_S = bool(base_S["valid"]) and bool(alt_S["valid"])
    valid_all = valid_L and valid_S

    if valid_L:
        q_bL = float(base_L["rate_norm"])
        q_aL = float(alt_L["rate_norm"])
        H_L = math.log(q_aL / q_bL)
        cos_L, ang_L = _safe_cos_and_angle(r_aL, q_aL, r_bL, q_bL)
        rel_l2_L = diff_l2_L / q_bL
    else:
        H_L = None
        cos_L = None
        ang_L = None
        rel_l2_L = None

    if valid_S:
        q_bS = float(base_S["rate_norm"])
        q_aS = float(alt_S["rate_norm"])
        H_S = math.log(q_aS / q_bS)
        cos_S, ang_S = _safe_cos_and_angle(r_aS, q_aS, r_bS, q_bS)
        rel_l2_S = diff_l2_S / q_bS
    else:
        H_S = None
        cos_S = None
        ang_S = None
        rel_l2_S = None

    if valid_all and H_L is not None and H_S is not None:
        base_pair = compute_rate_pair_metrics(base_L, base_S)
        alt_pair = compute_rate_pair_metrics(alt_L, alt_S)
        assert base_pair["valid"] and alt_pair["valid"]
        D_base = float(base_pair["D"])
        D_alt = float(alt_pair["D"])
        I_D = D_alt - D_base
        I_H = H_S - H_L
        I_identity_residual = abs(I_D - I_H)
        mean_base_q = 0.5 * (float(base_L["rate_norm"]) + float(base_S["rate_norm"]))
        vec_I_rel_base_q = vec_I_norm / mean_base_q
        vec_I_rel_base_stepdiff = (
            vec_I_norm / base_step_diff_norm if base_step_diff_norm > RATE_NORM_MIN else None
        )
    else:
        D_base = None
        D_alt = None
        I_D = None
        I_H = None
        I_identity_residual = None
        vec_I_rel_base_q = None
        vec_I_rel_base_stepdiff = None

    return {
        "valid_L": valid_L,
        "valid_S": valid_S,
        "valid_all": valid_all,
        "H_L": _safe_float(H_L),
        "H_S": _safe_float(H_S),
        "history_cos_L": _safe_float(cos_L),
        "history_angle_L_deg": _safe_float(ang_L),
        "history_rel_l2_L": _safe_float(rel_l2_L),
        "history_diff_l2_L": diff_l2_L,
        "history_cos_S": _safe_float(cos_S),
        "history_angle_S_deg": _safe_float(ang_S),
        "history_rel_l2_S": _safe_float(rel_l2_S),
        "history_diff_l2_S": diff_l2_S,
        "D_base": _safe_float(D_base),
        "D_alt": _safe_float(D_alt),
        "I": _safe_float(I_D),
        "I_from_H": _safe_float(I_H),
        "I_identity_residual": _safe_float(I_identity_residual),
        "vec_I_norm": vec_I_norm,
        "vec_I_rel_base_q": _safe_float(vec_I_rel_base_q),
        "vec_I_rel_base_stepdiff": _safe_float(vec_I_rel_base_stepdiff),
    }


def compute_prompt_cohort_gram_metrics(unit_vectors: Sequence[np.ndarray | None]) -> dict[str, Any]:
    """Compute uncentered prompt Gram matrix, effective rank, spectral dominance, and mean resultant R."""
    n_total = len(unit_vectors)
    valid_vecs = [np.asarray(u, dtype=np.float64).reshape(-1) for u in unit_vectors if u is not None]
    n_valid = len(valid_vecs)
    if n_valid < n_total or n_valid == 0:
        return {
            "complete": False,
            "n_prompts_total": n_total,
            "n_prompts_valid": n_valid,
            "mean_off_diag_cos": None,
            "min_off_diag_cos": None,
            "max_off_diag_cos": None,
            "R": None,
            "effective_rank": None,
            "spectral_dominance": None,
            "eigenvalues": [],
            "min_eigenvalue_pre_clamp": None,
            "clamped_neg_zero_count": 0,
            "gram_matrix": [],
        }

    U = np.stack(valid_vecs, axis=0)
    if not np.all(np.isfinite(U)):
        raise D1ExecutionError("Non-finite unit vector in prompt cohort")
    # Renormalize defensively to FP64 unit norm to keep trace exact to FP64 precision.
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    if np.any(norms <= 0.0):
        raise D1ExecutionError("Zero norm unit vector encountered in Gram calculation")
    U = U / norms

    G = U @ U.T
    G_sym = 0.5 * (G + G.T)
    triu_idx = np.triu_indices(n_valid, k=1)
    off_diag = G_sym[triu_idx]
    mean_off = float(np.mean(off_diag)) if off_diag.size > 0 else 1.0
    min_off = float(np.min(off_diag)) if off_diag.size > 0 else 1.0
    max_off = float(np.max(off_diag)) if off_diag.size > 0 else 1.0

    R = float(np.linalg.norm(np.mean(U, axis=0)))
    raw_eigs = np.linalg.eigvalsh(G_sym)[::-1]
    min_pre_clamp = float(np.min(raw_eigs))
    if min_pre_clamp < SPECTRAL_NEG_TOL:
        raise D1ExecutionError(
            f"Gram matrix eigenvalue below {SPECTRAL_NEG_TOL}: {min_pre_clamp}"
        )

    clamped_count = int(np.sum((raw_eigs >= SPECTRAL_NEG_TOL) & (raw_eigs < 0.0)))
    eigs = np.where(raw_eigs < 0.0, 0.0, raw_eigs)
    trace_val = float(np.sum(eigs))
    if trace_val <= 0.0:
        raise D1ExecutionError(f"Non-positive Gram trace: {trace_val}")

    probs = eigs / trace_val
    pos_probs = probs[probs > 0.0]
    entropy_val = -float(np.sum(pos_probs * np.log(pos_probs)))
    eff_rank = float(math.exp(entropy_val))
    spec_dom = float(eigs[0] / trace_val)

    return {
        "complete": True,
        "n_prompts_total": n_total,
        "n_prompts_valid": n_valid,
        "mean_off_diag_cos": mean_off,
        "min_off_diag_cos": min_off,
        "max_off_diag_cos": max_off,
        "R": R,
        "effective_rank": eff_rank,
        "spectral_dominance": spec_dom,
        "eigenvalues": [float(x) for x in eigs],
        "min_eigenvalue_pre_clamp": min_pre_clamp,
        "clamped_neg_zero_count": clamped_count,
        "gram_matrix": [[float(v) for v in row] for row in G_sym],
    }


def _sign_consistent_threshold_check(
    values_by_seed: Mapping[int, Sequence[float | None]],
    threshold: float,
    *,
    min_per_seed: int = MIN_CONSISTENT_PROMPTS_PER_SEED,
) -> dict[str, Any]:
    """Check whether |x| > threshold holds with the SAME sign in >= min_per_seed prompts in EACH seed."""
    per_seed_detail: dict[str, Any] = {}
    pos_all_seeds = True
    neg_all_seeds = True
    full_coverage = True

    for seed in SEEDS:
        vals = list(values_by_seed[seed])
        valid = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        if len(valid) != len(vals):
            full_coverage = False
        pos_cnt = sum(1 for v in valid if v > threshold)
        neg_cnt = sum(1 for v in valid if v < -threshold)
        abs_cnt = sum(1 for v in valid if abs(v) > threshold)
        if pos_cnt < min_per_seed:
            pos_all_seeds = False
        if neg_cnt < min_per_seed:
            neg_all_seeds = False
        per_seed_detail[f"seed_{seed}"] = {
            "n_total": len(vals),
            "n_valid": len(valid),
            "pos_gt_thresh_count": pos_cnt,
            "neg_lt_neg_thresh_count": neg_cnt,
            "abs_gt_thresh_count": abs_cnt,
        }

    triggered = full_coverage and (pos_all_seeds or neg_all_seeds)
    dominant_sign = "+" if (full_coverage and pos_all_seeds) else ("-" if (full_coverage and neg_all_seeds) else "mixed_or_none")
    return {
        "triggered": bool(triggered),
        "dominant_sign": dominant_sign,
        "full_coverage": bool(full_coverage),
        "threshold": float(threshold),
        "min_per_seed": int(min_per_seed),
        "per_seed": per_seed_detail,
    }


def _positive_threshold_check(
    values_by_seed: Mapping[int, Sequence[float | None]],
    threshold: float,
    *,
    min_per_seed: int = MIN_CONSISTENT_PROMPTS_PER_SEED,
    inclusive: bool = False,
) -> dict[str, Any]:
    """Check whether x > threshold (or >=) holds in >= min_per_seed prompts in EACH seed."""
    per_seed_detail: dict[str, Any] = {}
    all_seeds = True
    full_coverage = True
    for seed in SEEDS:
        vals = list(values_by_seed[seed])
        valid = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        if len(valid) != len(vals):
            full_coverage = False
        cnt = sum(1 for v in valid if (v >= threshold if inclusive else v > threshold))
        if cnt < min_per_seed:
            all_seeds = False
        per_seed_detail[f"seed_{seed}"] = {
            "n_total": len(vals),
            "n_valid": len(valid),
            "pass_count": cnt,
        }
    return {
        "triggered": bool(full_coverage and all_seeds),
        "full_coverage": bool(full_coverage),
        "threshold": float(threshold),
        "inclusive": bool(inclusive),
        "min_per_seed": int(min_per_seed),
        "per_seed": per_seed_detail,
    }


def evaluate_routing_heuristics(
    pair_rows: Sequence[Mapping[str, Any]],
    ab_pair_rows: Sequence[Mapping[str, Any]],
    contrast_rows: Sequence[Mapping[str, Any]],
    prompt_ids: Sequence[str],
) -> dict[str, Any]:
    """Compute descriptive consistency routing indicators specified in DS Section 5."""
    n_prompts = len(prompt_ids)

    # 1. Arm B rate excess >= 2.0 in >=4/5 prompts/seed across BOTH C0 and C1 at BOTH hL and hS
    ab_lookup: dict[tuple[int, str, str], Mapping[str, Any]] = {
        (int(r["seed"]), str(r["prompt_id"]), str(r["context_id"])): r for r in ab_pair_rows
    }
    r1_cells: dict[str, Any] = {}
    r1_all = True
    for ctx in ("C0", "C1"):
        for step_id, col in (("hL", "ratio_qL_B_over_A"), ("hS", "ratio_qS_B_over_A")):
            by_seed = {
                seed: [ab_lookup[(seed, pid, ctx)].get(col) for pid in prompt_ids]
                for seed in SEEDS
            }
            res = _positive_threshold_check(by_seed, THRESH_B_RATIO, inclusive=True)
            r1_cells[f"{ctx}_{step_id}"] = res
            if not res["triggered"]:
                r1_all = False

    # 2. Step-size directional rotation: angle(rS, rL) > 15 deg
    pair_lookup: dict[tuple[int, str, str, str], Mapping[str, Any]] = {
        (int(r["seed"]), str(r["arm_key"]), str(r["prompt_id"]), str(r["context_id"])): r for r in pair_rows
    }
    r2_cells: dict[str, Any] = {}
    r2_any = False
    for ak in ARMS:
        ashort = t056_cpu.ARM_SHORT_MAP[ak]
        for ctx in CONTEXT_IDS:
            by_seed = {
                seed: [pair_lookup[(seed, ak, pid, ctx)].get("angle_deg") for pid in prompt_ids]
                for seed in SEEDS
            }
            res = _positive_threshold_check(by_seed, THRESH_ANGLE_DEG, inclusive=False)
            r2_cells[f"{ashort}_{ctx}"] = res
            if res["triggered"]:
                r2_any = True

    # 3 & 4. History sensitivity and rate-x-history interaction
    contrast_lookup: dict[tuple[int, str, str, str], Mapping[str, Any]] = {
        (int(r["seed"]), str(r["arm_key"]), str(r["prompt_id"]), str(r["contrast_id"])): r for r in contrast_rows
    }
    r3_cells: dict[str, Any] = {}
    r4_cells: dict[str, Any] = {}
    r3_any = False
    r4_any = False
    for ak in ARMS:
        ashort = t056_cpu.ARM_SHORT_MAP[ak]
        for cspec in CONTRAST_SPECS:
            cid = cspec["contrast_id"]
            for step_id, h_col, ang_col in (
                ("hL", "H_L", "history_angle_L_deg"),
                ("hS", "H_S", "history_angle_S_deg"),
            ):
                by_seed_h = {
                    seed: [contrast_lookup[(seed, ak, pid, cid)].get(h_col) for pid in prompt_ids]
                    for seed in SEEDS
                }
                by_seed_ang = {
                    seed: [contrast_lookup[(seed, ak, pid, cid)].get(ang_col) for pid in prompt_ids]
                    for seed in SEEDS
                }
                h_res = _sign_consistent_threshold_check(by_seed_h, THRESH_LOG_AMP)
                ang_res = _positive_threshold_check(by_seed_ang, THRESH_ANGLE_DEG, inclusive=False)
                r3_cells[f"{ashort}_{cid}_{step_id}_H"] = h_res
                r3_cells[f"{ashort}_{cid}_{step_id}_angle"] = ang_res
                if h_res["triggered"] or ang_res["triggered"]:
                    r3_any = True

            by_seed_i = {
                seed: [contrast_lookup[(seed, ak, pid, cid)].get("I") for pid in prompt_ids]
                for seed in SEEDS
            }
            i_res = _sign_consistent_threshold_check(by_seed_i, THRESH_LOG_AMP)
            r4_cells[f"{ashort}_{cid}_I"] = i_res
            if i_res["triggered"]:
                r4_any = True

    return {
        "note": "Descriptive cross-seed consistency heuristic (>=4/5 prompts in each seed with sign consistency where signed); NOT statistical hypothesis testing.",
        "expected_prompts_per_seed": n_prompts,
        "R1_arm_b_rate_excess_ge_2x_C0_and_C1_both_h": {
            "triggered": bool(r1_all),
            "cells": r1_cells,
        },
        "R2_step_size_directional_rotation_gt_15deg": {
            "triggered_any_arm_context": bool(r2_any),
            "cells": r2_cells,
        },
        "R3_history_sensitivity_H_or_angle": {
            "triggered_any_arm_contrast": bool(r3_any),
            "cells": r3_cells,
        },
        "R4_rate_by_history_interaction_I": {
            "triggered_any_arm_contrast": bool(r4_any),
            "cells": r4_cells,
        },
    }


def _vector_pair_geometry(v_a: np.ndarray, v_b: np.ndarray) -> dict[str, float]:
    va = _to_f64_1d(v_a)
    vb = _to_f64_1d(v_b)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    diff = float(np.linalg.norm(vb - va))
    rel = diff / na if na > 0.0 else float("nan")
    cos_v, ang = _safe_cos_and_angle(va, na, vb, nb) if (na > 0.0 and nb > 0.0) else (float("nan"), float("nan"))
    return {
        "norm_a": na,
        "norm_b": nb,
        "l2_diff": diff,
        "rel_l2_diff_wrt_a": rel,
        "cos": cos_v,
        "angle_deg": ang,
    }


def _aggregate_numeric(vals: Sequence[float | None]) -> dict[str, Any]:
    clean = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if not clean:
        return {"n": 0, "mean": None, "std": None, "median": None, "min": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "n": len(clean),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def run_d1_experiment(
    *,
    out_dir: Path,
    t055b_task_dir: Path | None = None,
    t053_run_out_dir: Path | None = None,
    t053_config_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the full frozen STC-T056-D1 CPU protocol and write all outputs cleanly."""
    t_start = time.monotonic()
    out_dir = Path(out_dir).resolve()
    arrays_dir = out_dir / "arrays"
    receipts_dir = out_dir / "receipts"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    paths = default_paths()
    if t055b_task_dir is not None:
        paths["t055b_task_dir"] = Path(t055b_task_dir).resolve()
        paths["prior_embeds_npz"] = paths["t055b_task_dir"] / "work" / "t055b_prior_embeds.npz"
    if t053_run_out_dir is not None:
        paths["t053_run_out_dir"] = Path(t053_run_out_dir).resolve()
    if t053_config_path is not None:
        paths["t053_config_path"] = Path(t053_config_path).resolve()

    # 1. Verify governance, DS design, T032 core, and frozen NPZ SHA-256 custody BEFORE any forward
    custody = verify_governance_and_inputs(paths)
    prior_rec, prompt_tensors, _ = t055b.load_and_verify_prior_embeds(paths["t055b_task_dir"])
    prompt_ids = sorted(str(p["prompt_id"]) for p in t055b.HISTORICAL_PROMPTS)
    fixture_prompts = prompt_ids[:2]  # battement_frappe, colossal_dragon

    # Load frozen T056 trajectories
    traj_store: dict[tuple[int, str, str], dict[str, np.ndarray]] = {}
    with np.load(paths["seed42_npz"], allow_pickle=False) as z42, np.load(paths["seed17_101_npz"], allow_pickle=False) as z17:
        for seed in SEEDS:
            for pid in prompt_ids:
                for ak in ARMS:
                    ashort = t056_cpu.ARM_SHORT_MAP[ak]
                    if seed == 42:
                        k5 = f"traj_{pid}_{ashort}_internal_n5"
                        k30 = f"traj_{pid}_{ashort}_internal_n30"
                        arr5 = np.asarray(z42[k5], dtype=np.float32)
                        arr30 = np.asarray(z42[k30], dtype=np.float32)
                    else:
                        k5 = f"traj_s{seed}_{pid}_{ashort}_internal_n5"
                        k30 = f"traj_s{seed}_{pid}_{ashort}_internal_n30"
                        arr5 = np.asarray(z17[k5], dtype=np.float32)
                        arr30 = np.asarray(z17[k30], dtype=np.float32)
                    if arr5.shape != (6, 1280) or arr30.shape != (31, 1280):
                        raise D1ExecutionError(f"Bad shape for s{seed} {pid} {ashort}")
                    traj_store[(seed, pid, ak)] = {"n5": arr5, "n30": arr30}

    # 2. Load frozen T053 seed endpoints strictly on CPU
    dev = torch.device("cpu")
    core_v1, models, ep_receipts = t056_cross.load_t053_seed_arms_cpu(
        seeds=SEEDS,
        run_out_dir=paths["t053_run_out_dir"],
        config_path=paths["t053_config_path"],
    )

    pre_param_digests: dict[str, str] = {}
    for seed in SEEDS:
        for ak in ARMS:
            ashort = t056_cpu.ARM_SHORT_MAP[ak]
            m = models[(seed, ak)]
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            pre_param_digests[f"seed{seed}_{ashort}"] = _model_param_digest(m)

    # Descriptor 5-tuples generated strictly by core_v1.schedule_coords_5tuple
    desc_L_list = [float(x) for x in core_v1.schedule_coords_5tuple(6, 2, 3)]
    desc_S_list = [float(x) for x in core_v1.schedule_coords_5tuple(31, 12, 13)]
    desc_L_tensor = torch.tensor([desc_L_list], dtype=torch.float32, device=dev)
    desc_S_tensor = torch.tensor([desc_S_list], dtype=torch.float32, device=dev)
    desc_Z_tensor = torch.zeros((1, 5), dtype=torch.float32, device=dev)
    tm = torch.ones((1, 77), dtype=torch.bool, device=dev)

    # Pre-call frozen plan receipt
    frozen_plan = {
        "schema": D1_PLAN_SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "execution_device": "cpu",
        "dtype": "torch.float32_forward__numpy_float64_reductions",
        "max_total_forwards": MAX_TOTAL_FORWARDS,
        "expected_core_forwards": MAX_CORE_FORWARDS,
        "expected_zero_step_fixtures": MAX_ZERO_STEP_FIXTURES,
        "expected_repeat_fixtures": MAX_REPEAT_FIXTURES,
        "seeds": list(SEEDS),
        "arms": [t056_cpu.ARM_SHORT_MAP[a] for a in ARMS],
        "prompt_ids_lexicographic": prompt_ids,
        "fixture_prompt_ids": fixture_prompts,
        "contexts": {
            "C0": {"current": "z5[2]", "history": "z5[0,1,2]", "history_len": 3, "nodes": [0.0, 0.2, 0.4]},
            "C1": {"current": "z30[12]", "history": "z30[0..12]", "history_len": 13, "nodes": [round(j / 30.0, 6) for j in range(13)]},
            "C2": {"current": "z30[12]", "history": "z30[0,6,12]", "history_len": 3, "nodes": [0.0, 0.2, 0.4]},
            "C3": {"current": "z30[12]", "history": "z30[0],z5[1],z30[12]", "history_len": 3, "nodes": [0.0, 0.2, 0.4]},
        },
        "descriptors": {
            "hL": {"h": H_LONG, "n_frames": 6, "cur_ord": 2, "tgt_ord": 3, "coords_5tuple": desc_L_list},
            "hS": {"h": H_SHORT, "n_frames": 31, "cur_ord": 12, "tgt_ord": 13, "coords_5tuple": desc_S_list},
        },
        "thresholds": {
            "DELTA_NORM_MIN": DELTA_NORM_MIN,
            "RATE_NORM_MIN": RATE_NORM_MIN,
            "PARITY_TOL": PARITY_TOL,
            "CONSISTENCY_TOL": CONSISTENCY_TOL,
            "SPECTRAL_NEG_TOL": SPECTRAL_NEG_TOL,
        },
        "authorization_predicates": {
            "owner_activation": "active_via_canonical_DS_review_and_Owner_CPU_confirmation_20261214",
            "zone_execution_mode": "local_CPU_only",
            "prohibited_surfaces": ["GPU", "Prior", "Decoder", "Training", "Reserve23", "HELDOUT50", "EXCLUDED13"],
        },
        "custody_sha256": custody,
        "prior_embeds_receipt_negative_prompt_sha256": prior_rec.get("negative_prompt_sha256", ""),
        "endpoint_receipts": {
            f"seed{int(r['seed'])}_{t056_cpu.ARM_SHORT_MAP[r['arm_key']]}": {
                "seed": int(r["seed"]),
                "arm_key": str(r["arm_key"]),
                "step": int(r["step"]),
                "checkpoint_manifest_sha256": r["checkpoint_manifest_sha256"],
                "model_state_sha256": r["model_state_sha256"],
                "t032_param_digest_sha256": r["param_digest_sha256"],
                "d1_param_digest_sha256": pre_param_digests[f"seed{int(r['seed'])}_{t056_cpu.ARM_SHORT_MAP[r['arm_key']]}"],
                "nonfinite_elements": int(r["nonfinite_elements"]),
            }
            for r in ep_receipts
        },
    }
    (receipts_dir / "t056_d1_frozen_plan.json").write_text(
        json.dumps(frozen_plan, indent=2), encoding="utf-8"
    )

    shared_ledger: list[dict[str, Any]] = []
    wrapped = {
        (s, ak): GlobalBudgetWrapper(models[(s, ak)], f"seed{s}_{t056_cpu.ARM_SHORT_MAP[ak]}", shared_ledger)
        for s in SEEDS
        for ak in ARMS
    }

    # Storage
    step_records: dict[tuple[int, str, str, str, str], dict[str, Any]] = {}
    context_input_geom: list[dict[str, Any]] = []
    parity_checks: list[dict[str, Any]] = []
    consistency_checks: list[dict[str, Any]] = []
    zero_step_checks: list[dict[str, Any]] = []
    repeat_checks: list[dict[str, Any]] = []
    step_csv_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    ab_pair_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    gram_cohorts: list[dict[str, Any]] = []

    raw_delta_npz: dict[str, np.ndarray] = {}
    raw_rate_npz: dict[str, np.ndarray] = {}

    # 3. Run 240 core + 12 zero-step + 12 repeat forwards strictly under GlobalBudgetWrapper
    for seed in SEEDS:
        for pid in prompt_ids:
            anchor_lat = prompt_tensors[pid]["unclip_emb"].to(device=dev, dtype=torch.float32)
            th = prompt_tensors[pid]["text_hidden"].to(device=dev, dtype=torch.float32)
            for ak in ARMS:
                ashort = t056_cpu.ARM_SHORT_MAP[ak]
                wmodel = wrapped[(seed, ak)]
                arr5 = traj_store[(seed, pid, ak)]["n5"]
                arr30 = traj_store[(seed, pid, ak)]["n30"]
                ctxs = build_context_tensors(arr5, arr30, device=dev)

                # Input geometry checks (z30[6] vs z5[1], z30[12] vs z5[2], anchor distances)
                splice_geom = _vector_pair_geometry(arr30[6], arr5[1])
                cur_shift_geom = _vector_pair_geometry(arr5[2], arr30[12])
                context_input_geom.append(
                    {
                        "seed": seed,
                        "arm_key": ak,
                        "arm_short": ashort,
                        "prompt_id": pid,
                        "splice_z30_6_to_z5_1": splice_geom,
                        "current_z5_2_to_z30_12": cur_shift_geom,
                    }
                )

                # Zero-step identity fixture for first two prompts (12 total)
                if pid in fixture_prompts:
                    wmodel.current_tag = "fixture_zero_step"
                    wmodel.current_prompt_id = pid
                    wmodel.current_context_id = "anchor0"
                    wmodel.current_step_id = "zero"
                    with torch.no_grad():
                        z_out = wmodel(
                            anchor_latent=anchor_lat,
                            current_latent=anchor_lat,
                            history_latents=anchor_lat.unsqueeze(1),
                            history_progress=torch.zeros((1, 1), dtype=torch.float32, device=dev),
                            history_valid_mask=torch.ones((1, 1), dtype=torch.bool, device=dev),
                            text_hidden_states=th,
                            text_valid_mask=tm,
                            transition=desc_Z_tensor,
                            mode="local",
                        )
                    z_d = z_out["delta_local"]
                    if not bool(torch.all(torch.isfinite(z_d))):
                        raise D1ExecutionError(f"Non-finite zero-step output for seed{seed} {ashort} {pid}")
                    z_err = float(torch.max(torch.abs(z_d)).item())
                    if z_err != 0.0:
                        raise D1ExecutionError(f"Zero-step delta_local != 0.0 for seed{seed} {ashort} {pid}: {z_err}")
                    zero_step_checks.append(
                        {"seed": seed, "arm_short": ashort, "prompt_id": pid, "max_abs_delta_local": z_err, "pass": True}
                    )

                # 8 Core evaluations: C0..C3 x {hL, hS}
                for cid in CONTEXT_IDS:
                    cdict = ctxs[cid]
                    for sid, desc_t in (("hL", desc_L_tensor), ("hS", desc_S_tensor)):
                        wmodel.current_tag = "core"
                        wmodel.current_prompt_id = pid
                        wmodel.current_context_id = cid
                        wmodel.current_step_id = sid
                        with torch.no_grad():
                            out = wmodel(
                                anchor_latent=anchor_lat,
                                current_latent=cdict["current_latent"],
                                history_latents=cdict["history_latents"],
                                history_progress=cdict["history_progress"],
                                history_valid_mask=cdict["history_valid_mask"],
                                text_hidden_states=th,
                                text_valid_mask=tm,
                                transition=desc_t,
                                mode="local",
                            )
                        d_ten = out["delta_local"]
                        p_ten = out["pred_local"]
                        if not (bool(torch.all(torch.isfinite(d_ten))) and bool(torch.all(torch.isfinite(p_ten)))):
                            raise D1ExecutionError(f"Non-finite forward output: seed{seed} {ashort} {pid} {cid} {sid}")

                        cons_err = float(torch.max(torch.abs(p_ten - (cdict["current_latent"] + d_ten))).item())
                        if cons_err > CONSISTENCY_TOL:
                            raise D1ExecutionError(
                                f"pred_local != current + delta_local ({cons_err}) for seed{seed} {ashort} {pid} {cid} {sid}"
                            )
                        consistency_checks.append(
                            {"seed": seed, "arm_short": ashort, "prompt_id": pid, "context_id": cid, "step_id": sid, "max_abs_diff": cons_err}
                        )

                        # Native stored-trajectory parity check for (C0, hL) -> z5[3] and (C1, hS) -> z30[13]
                        exp_next = cdict["expected_next"][sid]
                        if exp_next is not None:
                            pred_np = p_ten.detach().cpu().numpy().reshape(-1)
                            parity_inf = float(np.max(np.abs(pred_np - exp_next)))
                            if parity_inf > PARITY_TOL:
                                raise D1ExecutionError(
                                    f"Stored trajectory parity failed for seed{seed} {ashort} {pid} {cid} {sid}: {parity_inf}"
                                )
                            parity_checks.append(
                                {
                                    "seed": seed,
                                    "arm_short": ashort,
                                    "prompt_id": pid,
                                    "context_id": cid,
                                    "step_id": sid,
                                    "max_abs_diff": parity_inf,
                                    "pass": True,
                                }
                            )

                        d_np = d_ten.detach().cpu().numpy().reshape(-1).astype(np.float32)
                        m = compute_step_vector_metrics(d_np, STEP_MAP[sid])
                        step_records[(seed, ak, pid, cid, sid)] = {
                            **m,
                            "d_ten_cpu": d_ten.detach().cpu().clone(),
                            "p_ten_cpu": p_ten.detach().cpu().clone(),
                        }
                        raw_delta_npz[f"delta_s{seed}_{pid}_{ashort}_{cid}_{sid}"] = d_np
                        raw_rate_npz[f"rate_s{seed}_{pid}_{ashort}_{cid}_{sid}"] = m["rate"].astype(np.float64)

                        step_csv_rows.append(
                            {
                                "seed": seed,
                                "arm_key": ak,
                                "arm_short": ashort,
                                "prompt_id": pid,
                                "context_id": cid,
                                "history_len": cdict["history_len"],
                                "step_id": sid,
                                "h": STEP_MAP[sid],
                                "delta_norm": m["delta_norm"],
                                "rate_norm": m["rate_norm"],
                                "valid": m["valid"],
                                "invalid_reason": m["invalid_reason"],
                                "c1_energy": m["c1_energy"],
                                "c5_energy": m["c5_energy"],
                                "top1_coord_index": m["top1_coord_index"],
                                "top1_coord_sign": m["top1_coord_sign"],
                            }
                        )

                # Deterministic repeatability fixture for first two prompts: re-run (C1, hS) (12 total)
                if pid in fixture_prompts:
                    c1 = ctxs["C1"]
                    wmodel.current_tag = "fixture_repeat_c1_hS"
                    wmodel.current_prompt_id = pid
                    wmodel.current_context_id = "C1"
                    wmodel.current_step_id = "hS"
                    with torch.no_grad():
                        rep_out = wmodel(
                            anchor_latent=anchor_lat,
                            current_latent=c1["current_latent"],
                            history_latents=c1["history_latents"],
                            history_progress=c1["history_progress"],
                            history_valid_mask=c1["history_valid_mask"],
                            text_hidden_states=th,
                            text_valid_mask=tm,
                            transition=desc_S_tensor,
                            mode="local",
                        )
                    orig = step_records[(seed, ak, pid, "C1", "hS")]
                    rep_d_err = float(torch.max(torch.abs(rep_out["delta_local"].cpu() - orig["d_ten_cpu"])).item())
                    rep_p_err = float(torch.max(torch.abs(rep_out["pred_local"].cpu() - orig["p_ten_cpu"])).item())
                    if rep_d_err != 0.0 or rep_p_err != 0.0:
                        raise D1ExecutionError(
                            f"Repeatability diff != 0.0 for seed{seed} {ashort} {pid}: d={rep_d_err}, p={rep_p_err}"
                        )
                    repeat_checks.append(
                        {
                            "seed": seed,
                            "arm_short": ashort,
                            "prompt_id": pid,
                            "context_id": "C1",
                            "step_id": "hS",
                            "delta_max_abs_diff": rep_d_err,
                            "pred_max_abs_diff": rep_p_err,
                            "pass": True,
                        }
                    )

    # Verify post-call parameter digests and exact call counts
    post_param_digests: dict[str, str] = {}
    digest_matches: dict[str, bool] = {}
    for seed in SEEDS:
        for ak in ARMS:
            ashort = t056_cpu.ARM_SHORT_MAP[ak]
            key = f"seed{seed}_{ashort}"
            post_param_digests[key] = _model_param_digest(models[(seed, ak)])
            digest_matches[key] = (post_param_digests[key] == pre_param_digests[key])
            if not digest_matches[key]:
                raise D1ExecutionError(f"Post-call parameter digest changed for {key}")

    tag_counts = Counter(row["tag"] for row in shared_ledger)
    if (
        len(shared_ledger) != MAX_TOTAL_FORWARDS
        or tag_counts["core"] != MAX_CORE_FORWARDS
        or tag_counts["fixture_zero_step"] != MAX_ZERO_STEP_FIXTURES
        or tag_counts["fixture_repeat_c1_hS"] != MAX_REPEAT_FIXTURES
    ):
        raise D1ExecutionError(f"Unexpected call ledger breakdown: total={len(shared_ledger)}, tags={dict(tag_counts)}")

    # 4. Pairwise (hL, hS) metrics within each (seed, arm, prompt, context) [120 rows]
    for seed in SEEDS:
        for ak in ARMS:
            ashort = t056_cpu.ARM_SHORT_MAP[ak]
            for pid in prompt_ids:
                for cid in CONTEXT_IDS:
                    sL = step_records[(seed, ak, pid, cid, "hL")]
                    sS = step_records[(seed, ak, pid, cid, "hS")]
                    pm = compute_rate_pair_metrics(sL, sS)
                    pair_rows.append(
                        {
                            "seed": seed,
                            "arm_key": ak,
                            "arm_short": ashort,
                            "prompt_id": pid,
                            "context_id": cid,
                            "valid": pm["valid"],
                            "invalid_reason": pm["invalid_reason"],
                            "a_L": sL["delta_norm"],
                            "a_S": sS["delta_norm"],
                            "q_L": sL["rate_norm"],
                            "q_S": sS["rate_norm"],
                            "gamma": pm["gamma"],
                            "D": pm["D"],
                            "gamma_residual": pm["gamma_residual"],
                            "cos_rS_rL": pm["cos_rS_rL"],
                            "angle_deg": pm["angle_deg"],
                            "rate_diff_l2": pm["rate_diff_l2"],
                            "delta_diff_l2": pm["delta_diff_l2"],
                            "c1_L": sL["c1_energy"],
                            "c1_S": sS["c1_energy"],
                            "top1_idx_L": sL["top1_coord_index"],
                            "top1_sign_L": sL["top1_coord_sign"],
                            "top1_idx_S": sS["top1_coord_index"],
                            "top1_sign_S": sS["top1_coord_sign"],
                        }
                    )

    # 5. Arm B vs Arm A paired comparison per (seed, prompt, context) [60 rows]
    pair_map = {(r["seed"], r["arm_key"], r["prompt_id"], r["context_id"]): r for r in pair_rows}
    for seed in SEEDS:
        for pid in prompt_ids:
            for cid in CONTEXT_IDS:
                rA = pair_map[(seed, t055b.ARM_A_KEY, pid, cid)]
                rB = pair_map[(seed, t055b.ARM_B_KEY, pid, cid)]
                sAL = step_records[(seed, t055b.ARM_A_KEY, pid, cid, "hL")]
                sBL = step_records[(seed, t055b.ARM_B_KEY, pid, cid, "hL")]
                sAS = step_records[(seed, t055b.ARM_A_KEY, pid, cid, "hS")]
                sBS = step_records[(seed, t055b.ARM_B_KEY, pid, cid, "hS")]

                ratio_qL = (sBL["rate_norm"] / sAL["rate_norm"]) if (sAL["valid"] and sBL["valid"]) else None
                ratio_qS = (sBS["rate_norm"] / sAS["rate_norm"]) if (sAS["valid"] and sBS["valid"]) else None
                cos_AB_L, ang_AB_L = (
                    _safe_cos_and_angle(sAL["rate"], sAL["rate_norm"], sBL["rate"], sBL["rate_norm"])
                    if (sAL["valid"] and sBL["valid"])
                    else (None, None)
                )
                cos_AB_S, ang_AB_S = (
                    _safe_cos_and_angle(sAS["rate"], sAS["rate_norm"], sBS["rate"], sBS["rate_norm"])
                    if (sAS["valid"] and sBS["valid"])
                    else (None, None)
                )
                gamma_diff = (float(rB["gamma"]) - float(rA["gamma"])) if (rA["valid"] and rB["valid"]) else None
                D_diff = (float(rB["D"]) - float(rA["D"])) if (rA["valid"] and rB["valid"]) else None
                ab_pair_rows.append(
                    {
                        "seed": seed,
                        "prompt_id": pid,
                        "context_id": cid,
                        "valid_both": bool(rA["valid"] and rB["valid"]),
                        "q_A_L": rA["q_L"],
                        "q_B_L": rB["q_L"],
                        "ratio_qL_B_over_A": _safe_float(ratio_qL),
                        "q_A_S": rA["q_S"],
                        "q_B_S": rB["q_S"],
                        "ratio_qS_B_over_A": _safe_float(ratio_qS),
                        "gamma_A": rA["gamma"],
                        "gamma_B": rB["gamma"],
                        "gamma_diff_B_minus_A": _safe_float(gamma_diff),
                        "D_A": rA["D"],
                        "D_B": rB["D"],
                        "D_diff_B_minus_A": _safe_float(D_diff),
                        "angle_deg_A": rA["angle_deg"],
                        "angle_deg_B": rB["angle_deg"],
                        "cos_A_vs_B_L": _safe_float(cos_AB_L),
                        "angle_A_vs_B_L_deg": _safe_float(ang_AB_L),
                        "cos_A_vs_B_S": _safe_float(cos_AB_S),
                        "angle_A_vs_B_S_deg": _safe_float(ang_AB_S),
                    }
                )

    # 6. History contrasts and rate-x-history interaction [90 rows]
    for seed in SEEDS:
        for ak in ARMS:
            ashort = t056_cpu.ARM_SHORT_MAP[ak]
            for pid in prompt_ids:
                for cspec in CONTRAST_SPECS:
                    cid = cspec["contrast_id"]
                    bctx = cspec["base_context"]
                    actx = cspec["alt_context"]
                    hm = compute_history_contrast_metrics(
                        step_records[(seed, ak, pid, bctx, "hL")],
                        step_records[(seed, ak, pid, bctx, "hS")],
                        step_records[(seed, ak, pid, actx, "hL")],
                        step_records[(seed, ak, pid, actx, "hS")],
                    )
                    contrast_rows.append(
                        {
                            "seed": seed,
                            "arm_key": ak,
                            "arm_short": ashort,
                            "prompt_id": pid,
                            "contrast_id": cid,
                            "contrast_label": cspec["contrast_label"],
                            "base_context": bctx,
                            "alt_context": actx,
                            **hm,
                        }
                    )

    # 7. Prompt-cohort Gram / spectral / C1 summaries across all 48 cohorts
    for seed in SEEDS:
        for ak in ARMS:
            ashort = t056_cpu.ARM_SHORT_MAP[ak]
            for cid in CONTEXT_IDS:
                for sid in STEP_IDS:
                    u_list = [step_records[(seed, ak, pid, cid, sid)]["unit_rate"] for pid in prompt_ids]
                    gm = compute_prompt_cohort_gram_metrics(u_list)
                    c1_vals = [step_records[(seed, ak, pid, cid, sid)]["c1_energy"] for pid in prompt_ids]
                    idxs = [step_records[(seed, ak, pid, cid, sid)]["top1_coord_index"] for pid in prompt_ids]
                    signs = [step_records[(seed, ak, pid, cid, sid)]["top1_coord_sign"] for pid in prompt_ids]
                    pair_pairs = [
                        (idx, sgn) for idx, sgn in zip(idxs, signs) if idx is not None and sgn is not None
                    ]
                    dom_coord, dom_coord_cnt = (
                        Counter(idxs).most_common(1)[0] if all(i is not None for i in idxs) else (None, 0)
                    )
                    dom_signed, dom_signed_cnt = (
                        Counter(pair_pairs).most_common(1)[0] if len(pair_pairs) == len(prompt_ids) else ((None, None), 0)
                    )
                    gram_cohorts.append(
                        {
                            "seed": seed,
                            "arm_key": ak,
                            "arm_short": ashort,
                            "context_id": cid,
                            "step_id": sid,
                            **gm,
                            "c1_energy_mean": _aggregate_numeric(c1_vals)["mean"],
                            "c1_energy_min": _aggregate_numeric(c1_vals)["min"],
                            "c1_energy_max": _aggregate_numeric(c1_vals)["max"],
                            "unique_top1_coord_count": len(set(i for i in idxs if i is not None)),
                            "dominant_top1_coord_index": dom_coord,
                            "dominant_top1_coord_count": dom_coord_cnt,
                            "dominant_top1_signed": (
                                f"{'+' if dom_signed[1] == 1 else '-'}{dom_signed[0]}"
                                if dom_signed[0] is not None
                                else None
                            ),
                            "dominant_top1_signed_count": dom_signed_cnt,
                        }
                    )

    # 8. Descriptive routing evaluation
    routing = evaluate_routing_heuristics(pair_rows, ab_pair_rows, contrast_rows, prompt_ids)

    # 9. Aggregated descriptive tables (by arm x context across 15 seed-prompts, and by arm x seed x context)
    agg_arm_ctx: dict[str, Any] = {}
    for ak in ARMS:
        ashort = t056_cpu.ARM_SHORT_MAP[ak]
        for cid in CONTEXT_IDS:
            sub = [r for r in pair_rows if r["arm_key"] == ak and r["context_id"] == cid]
            sub_ab = [r for r in ab_pair_rows if r["context_id"] == cid]
            sub_gram_L = [g for g in gram_cohorts if g["arm_key"] == ak and g["context_id"] == cid and g["step_id"] == "hL"]
            sub_gram_S = [g for g in gram_cohorts if g["arm_key"] == ak and g["context_id"] == cid and g["step_id"] == "hS"]
            agg_arm_ctx[f"{ashort}_{cid}"] = {
                "n_seed_prompts": len(sub),
                "n_valid_pairs": sum(1 for r in sub if r["valid"]),
                "q_L": _aggregate_numeric([r["q_L"] for r in sub]),
                "q_S": _aggregate_numeric([r["q_S"] for r in sub]),
                "gamma": _aggregate_numeric([r["gamma"] for r in sub]),
                "D": _aggregate_numeric([r["D"] for r in sub]),
                "angle_deg": _aggregate_numeric([r["angle_deg"] for r in sub]),
                "rate_diff_l2": _aggregate_numeric([r["rate_diff_l2"] for r in sub]),
                "c1_L": _aggregate_numeric([r["c1_L"] for r in sub]),
                "c1_S": _aggregate_numeric([r["c1_S"] for r in sub]),
                "gram_eff_rank_hL": _aggregate_numeric([g["effective_rank"] for g in sub_gram_L]),
                "gram_eff_rank_hS": _aggregate_numeric([g["effective_rank"] for g in sub_gram_S]),
                "gram_mean_cos_hL": _aggregate_numeric([g["mean_off_diag_cos"] for g in sub_gram_L]),
                "gram_mean_cos_hS": _aggregate_numeric([g["mean_off_diag_cos"] for g in sub_gram_S]),
                "gram_R_hL": _aggregate_numeric([g["R"] for g in sub_gram_L]),
                "gram_R_hS": _aggregate_numeric([g["R"] for g in sub_gram_S]),
                "ab_ratio_qL_B_over_A": _aggregate_numeric([r["ratio_qL_B_over_A"] for r in sub_ab]),
                "ab_ratio_qS_B_over_A": _aggregate_numeric([r["ratio_qS_B_over_A"] for r in sub_ab]),
            }

    agg_arm_contrast: dict[str, Any] = {}
    for ak in ARMS:
        ashort = t056_cpu.ARM_SHORT_MAP[ak]
        for cspec in CONTRAST_SPECS:
            cid = cspec["contrast_id"]
            sub = [r for r in contrast_rows if r["arm_key"] == ak and r["contrast_id"] == cid]
            agg_arm_contrast[f"{ashort}_{cid}"] = {
                "contrast_label": cspec["contrast_label"],
                "n_seed_prompts": len(sub),
                "n_valid_all": sum(1 for r in sub if r["valid_all"]),
                "H_L": _aggregate_numeric([r["H_L"] for r in sub]),
                "H_S": _aggregate_numeric([r["H_S"] for r in sub]),
                "history_angle_L_deg": _aggregate_numeric([r["history_angle_L_deg"] for r in sub]),
                "history_angle_S_deg": _aggregate_numeric([r["history_angle_S_deg"] for r in sub]),
                "history_rel_l2_L": _aggregate_numeric([r["history_rel_l2_L"] for r in sub]),
                "history_rel_l2_S": _aggregate_numeric([r["history_rel_l2_S"] for r in sub]),
                "I": _aggregate_numeric([r["I"] for r in sub]),
                "vec_I_norm": _aggregate_numeric([r["vec_I_norm"] for r in sub]),
                "vec_I_rel_base_q": _aggregate_numeric([r["vec_I_rel_base_q"] for r in sub]),
            }

    input_geom_summary = {}
    for ak in ARMS:
        ashort = t056_cpu.ARM_SHORT_MAP[ak]
        sub = [x for x in context_input_geom if x["arm_key"] == ak]
        input_geom_summary[ashort] = {
            "splice_z30_6_to_z5_1_l2": _aggregate_numeric([x["splice_z30_6_to_z5_1"]["l2_diff"] for x in sub]),
            "splice_z30_6_to_z5_1_rel_l2": _aggregate_numeric([x["splice_z30_6_to_z5_1"]["rel_l2_diff_wrt_a"] for x in sub]),
            "splice_z30_6_to_z5_1_angle_deg": _aggregate_numeric([x["splice_z30_6_to_z5_1"]["angle_deg"] for x in sub]),
            "current_z5_2_to_z30_12_l2": _aggregate_numeric([x["current_z5_2_to_z30_12"]["l2_diff"] for x in sub]),
            "current_z5_2_to_z30_12_rel_l2": _aggregate_numeric([x["current_z5_2_to_z30_12"]["rel_l2_diff_wrt_a"] for x in sub]),
            "current_z5_2_to_z30_12_angle_deg": _aggregate_numeric([x["current_z5_2_to_z30_12"]["angle_deg"] for x in sub]),
        }

    # 10. Write NPZ arrays & CSV/JSON deliverables
    raw_npz_path = arrays_dir / "t056_d1_raw_vectors_compact.npz"
    np.savez_compressed(raw_npz_path, **raw_delta_npz, **raw_rate_npz)

    def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            raise D1ExecutionError(f"Empty CSV payload for {path.name}")
        fieldnames = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    step_csv_path = arrays_dir / "t056_d1_step_metrics.csv"
    pair_csv_path = arrays_dir / "t056_d1_rate_pairs.csv"
    ab_csv_path = arrays_dir / "t056_d1_arm_ab_pairs.csv"
    contrast_csv_path = arrays_dir / "t056_d1_history_contrasts.csv"
    gram_csv_path = arrays_dir / "t056_d1_gram_spectral_cohorts.csv"

    _write_csv(step_csv_path, step_csv_rows)
    _write_csv(pair_csv_path, pair_rows)
    _write_csv(ab_csv_path, ab_pair_rows)
    _write_csv(contrast_csv_path, contrast_rows)
    gram_csv_rows = [
        {k: v for k, v in g.items() if k not in ("eigenvalues", "gram_matrix")}
        | {f"eig_{i}": (g["eigenvalues"][i] if i < len(g["eigenvalues"]) else None) for i in range(len(prompt_ids))}
        for g in gram_cohorts
    ]
    _write_csv(gram_csv_path, gram_csv_rows)

    contrasts_json_path = receipts_dir / "t056_d1_contrasts.json"
    contrasts_json_path.write_text(
        json.dumps(
            {
                "schema": D1_CONTRAST_SCHEMA,
                "contrast_specs": list(CONTRAST_SPECS),
                "input_geometry_summary": input_geom_summary,
                "aggregated_arm_contrast": agg_arm_contrast,
                "contrast_rows": contrast_rows,
                "context_input_geometry": context_input_geom,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed_sec = time.monotonic() - t_start
    ru_self = resource.getrusage(resource.RUSAGE_SELF)
    budget_receipt = {
        "schema": D1_BUDGET_SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_physical_forwards": len(shared_ledger),
        "max_total_forwards": MAX_TOTAL_FORWARDS,
        "breakdown_by_tag": dict(tag_counts),
        "gpu_calls": 0,
        "prior_calls": 0,
        "decoder_calls": 0,
        "training_calls": 0,
        "wall_time_sec": round(elapsed_sec, 4),
        "max_rss_kb": int(ru_self.ru_maxrss),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cpu_count": int(os.cpu_count() or 1),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "pre_post_param_digest_match": digest_matches,
        "pre_param_digests": pre_param_digests,
        "post_param_digests": post_param_digests,
    }
    (receipts_dir / "t056_d1_budget_and_environment.json").write_text(
        json.dumps(budget_receipt, indent=2), encoding="utf-8"
    )

    parity_max = max((r["max_abs_diff"] for r in parity_checks), default=0.0)
    consistency_max = max((r["max_abs_diff"] for r in consistency_checks), default=0.0)
    gamma_res_max = max(
        (float(r["gamma_residual"]) for r in pair_rows if r["gamma_residual"] is not None), default=0.0
    )
    i_res_max = max(
        (float(r["I_identity_residual"]) for r in contrast_rows if r["I_identity_residual"] is not None), default=0.0
    )
    min_pre_eig = min(
        (float(g["min_eigenvalue_pre_clamp"]) for g in gram_cohorts if g["min_eigenvalue_pre_clamp"] is not None),
        default=0.0,
    )
    total_clamped_eigs = sum(int(g["clamped_neg_zero_count"]) for g in gram_cohorts)

    summary = {
        "schema": D1_SUMMARY_SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "budget": {
            "total_physical_forwards": len(shared_ledger),
            "core_forwards": tag_counts["core"],
            "zero_step_fixtures": tag_counts["fixture_zero_step"],
            "repeat_fixtures": tag_counts["fixture_repeat_c1_hS"],
            "gpu_calls": 0,
            "prior_calls": 0,
            "decoder_calls": 0,
        },
        "verification": {
            "parity_checks_count": len(parity_checks),
            "parity_max_abs_diff": parity_max,
            "parity_all_pass": len(parity_checks) == 60 and parity_max <= PARITY_TOL,
            "pred_consistency_count": len(consistency_checks),
            "pred_consistency_max_abs_diff": consistency_max,
            "zero_step_count": len(zero_step_checks),
            "zero_step_max_abs_diff": max((r["max_abs_delta_local"] for r in zero_step_checks), default=0.0),
            "repeat_count": len(repeat_checks),
            "repeat_max_abs_diff": max(
                (max(r["delta_max_abs_diff"], r["pred_max_abs_diff"]) for r in repeat_checks), default=0.0
            ),
            "all_pre_post_digests_match": all(digest_matches.values()),
            "gamma_identity_max_residual": gamma_res_max,
            "interaction_identity_max_residual": i_res_max,
            "gram_min_eigenvalue_pre_clamp": min_pre_eig,
            "gram_total_clamped_neg_zero_count": total_clamped_eigs,
            "raw_npz_array_count": len(raw_delta_npz) + len(raw_rate_npz),
            "raw_npz_sha256": _sha256_file(raw_npz_path),
        },
        "aggregated_arm_context": agg_arm_ctx,
        "aggregated_arm_contrast": agg_arm_contrast,
        "input_geometry_summary": input_geom_summary,
        "routing_heuristics": routing,
        "gram_cohorts": gram_cohorts,
        "parity_checks": parity_checks,
        "zero_step_checks": zero_step_checks,
        "repeat_checks": repeat_checks,
    }
    (receipts_dir / "t056_d1_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run STC-T056-D1 frozen CPU operator rate & history diagnostics.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=CONTROL_ROOT / "tasks" / "T056_D1",
        help="Output directory for arrays and receipts.",
    )
    parser.add_argument("--t055b-task-dir", type=Path, default=None)
    parser.add_argument("--t053-run-out-dir", type=Path, default=None)
    parser.add_argument("--t053-config-path", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = run_d1_experiment(
        out_dir=args.out_dir,
        t055b_task_dir=args.t055b_task_dir,
        t053_run_out_dir=args.t053_run_out_dir,
        t053_config_path=args.t053_config_path,
    )
    v = summary["verification"]
    b = summary["budget"]
    print(
        f"[STC-T056-D1] DONE | forwards={b['total_physical_forwards']} "
        f"(core={b['core_forwards']}, zero={b['zero_step_fixtures']}, repeat={b['repeat_fixtures']}) | "
        f"parity={v['parity_checks_count']}/60 max={v['parity_max_abs_diff']:.3e} | "
        f"digests_ok={v['all_pre_post_digests_match']} | "
        f"raw_arrays={v['raw_npz_array_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
