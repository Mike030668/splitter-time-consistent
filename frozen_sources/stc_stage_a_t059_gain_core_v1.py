#!/usr/bin/env python3
"""STC-T059-GAIN Core — Bounded Frozen Arm A Gain Intervention (alpha=2 vs existing alpha=1, N30).

Strict scientific & custody invariants:
- Frozen T053 V2 Arm A (sl1_local) seed=42 u4096 checkpoint ONLY (zero retraining, zero Arm B/C).
- Prompts: dog_grass and phoenix_monet (reusing frozen t055b_prior_embeds.npz, 0 Prior calls).
- Horizon: N30 over native progress p in [0, 1] (dt=1/30, 31 native states ord=0..30, 0 extrapolation).
- Causal feedback preserved: z_k = z_{k-1} + alpha * delta_k with UNCHANGED transition descriptor coord_5,
  appending actual gained state z_k to capped causal history (history_cap=16).
- Zero output clipping and zero normalization.
- Phase 1 CPU diagnostics ceiling: 64 forwards (60 core + 2 zero-step + 2 repeat probes).
- Phase 2 visual ceiling: <= 60 new unique images (62 reused verified PNGs from T055-B/T056/T058-VIS).
- Fail-closed manifest verification (`torch` NOT imported during check-config).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

T059_GAIN_CORE_SCHEMA = "stage-a-t059-gain-core-v1"
T059_GAIN_MANIFEST_SCHEMA = "stage-a-t059-gain-execution-manifest-v1"
T059_GAIN_PLAN_SCHEMA = "stage-a-t059-gain-plan-v1"

PROMPTS: tuple[str, ...] = ("dog_grass", "phoenix_monet")
TARGET_ARM_KEY = "arm_a_sl1_local"
TARGET_SEED = 42
TARGET_HORIZON = "n30"
TARGET_N_STEPS = 30
TARGET_HISTORY_CAP = 16
GAIN_ALPHA = 2.0
BASELINE_ALPHA = 1.0

CPU_CORE_FORWARDS = 60
CPU_ZERO_STEP_PROBES = 2
CPU_REPEAT_PROBES = 2
CPU_MAX_FORWARDS_CEILING = 64

VISUAL_NEW_UNIQUE_IMAGES_CAP = 60
VISUAL_REUSED_VERIFIED_PNGS = 62  # 2 anchors + 60 existing alpha=1.0 N30 frames from T055-B/T056/T058-VIS
VISUAL_OPTION1_PHYSICAL_CALLS = 62  # 60 new unique images + 2 hash-only repeat probes
VISUAL_OPTION2_PHYSICAL_CALLS = 60  # strict 60 physical calls (0 repeat probes)
VISUAL_MAX_LAUNCHES = 2
VISUAL_WALL_TIMEOUT_SEC_PER_LAUNCH = 5400.0
VISUAL_STORAGE_BUDGET_MIB = 512.0

EXPECTED_ARM_A_S42_U4096_SHA256 = "d483fe17ff9188b49cbe0a9685de139d6e9b6ce40aa8ba33c87312278243c35e"
EXPECTED_PRIOR_NPZ_SHA256 = "b9dda1ba568a0d0db3fd012ffa48d6c5e70c766b38bd783df3214fcfec2e4e77"
EXPECTED_T056_CPU_NPZ_SHA256 = "3e0b48cbda1bd1b959d472a35551e8c41a202e80a3790e5d43c0ead4e1732e89"

MANDATORY_PINNED_SCRIPTS: tuple[str, ...] = (
    "stc_stage_a_t059_gain_core_v1.py",
    "stc_stage_a_t059_gain_runner_v1.py",
)

SCRIPT_DIR = Path(__file__).resolve().parent


class T059GainError(RuntimeError):
    """Fail-closed error for STC-T059-GAIN."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def rollout_arm_a_gain_n30(
    *,
    model: Any,
    core_v1: Any,
    append_history_fn: Any,
    anchor_lat: Any,
    text_h: Any,
    text_m: Any,
    alpha: float = GAIN_ALPHA,
    n_steps: int = TARGET_N_STEPS,
    history_cap: int = TARGET_HISTORY_CAP,
) -> dict[str, Any]:
    """Closed-loop causal rollout with gain multiplier alpha applied inside state feedback.

    - Transition descriptor `coord_5 = core_v1.schedule_coords_5tuple(n_steps + 1, k - 1, k)` is UNCHANGED.
    - State update: `next_state = cur_state + alpha * delta_local` (ZERO clipping, ZERO normalization).
    - Causal feedback: `next_state` is appended to capped history so future steps observe the gained trajectory.
    """
    import torch

    dev = anchor_lat.device
    n_frames = int(n_steps) + 1
    alpha_f = float(alpha)

    cur_state = anchor_lat.clone()
    all_states = [anchor_lat.detach().cpu().clone()]
    raw_deltas = []
    gained_deltas = []
    coords_used = []
    hist_lat = anchor_lat.unsqueeze(1)
    hist_prog = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    hist_mask = torch.ones((1, 1), dtype=torch.bool, device=dev)
    nonfinite_fp32 = 0
    nonfinite_fp16 = 0

    with torch.no_grad():
        for k in range(1, int(n_steps) + 1):
            coord_5 = list(core_v1.schedule_coords_5tuple(n_frames, k - 1, k))
            coords_used.append([float(x) for x in coord_5])
            coord_t = torch.tensor([coord_5], dtype=torch.float32, device=dev)

            out = model(
                anchor_latent=anchor_lat,
                current_latent=cur_state,
                history_latents=hist_lat,
                history_progress=hist_prog,
                history_valid_mask=hist_mask,
                text_hidden_states=text_h,
                text_valid_mask=text_m,
                transition=coord_t,
                mode="local",
            )
            raw_d = out["delta_local"]
            gained_d = raw_d * alpha_f
            next_state = (cur_state + gained_d).detach()

            st_np = next_state.detach().cpu().numpy().astype(np.float32)
            if not bool(np.all(np.isfinite(st_np))):
                nonfinite_fp32 += 1
            with np.errstate(over="ignore", invalid="ignore"):
                if not bool(np.all(np.isfinite(st_np.astype(np.float16)))):
                    nonfinite_fp16 += 1

            p_next = torch.tensor([float(k) / float(n_steps)], dtype=torch.float32, device=dev)
            hist_lat, hist_prog, hist_mask = append_history_fn(
                hist_lat, hist_prog, hist_mask, next_state, p_next, history_cap=int(history_cap)
            )
            cur_state = next_state
            all_states.append(cur_state.detach().cpu().clone())
            raw_deltas.append(raw_d.detach().cpu().clone())
            gained_deltas.append(gained_d.detach().cpu().clone())

    traj = torch.cat(all_states, dim=0).numpy().astype(np.float32)  # [N+1, D]
    return {
        "alpha": alpha_f,
        "n_steps": int(n_steps),
        "trajectory": traj,
        "raw_deltas": torch.cat(raw_deltas, dim=0).numpy().astype(np.float32),
        "gained_deltas": torch.cat(gained_deltas, dim=0).numpy().astype(np.float32),
        "coords_used": coords_used,
        "nonfinite_fp32_steps": nonfinite_fp32,
        "nonfinite_fp16_steps": nonfinite_fp16,
    }


def _step_gram_stats_fp64(deltas: np.ndarray) -> dict[str, float]:
    x = np.asarray(deltas, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    u = x / safe
    m = u.shape[0]
    gram = (u @ u.T) / float(m)
    eigs = np.linalg.eigvalsh(gram)
    pos = eigs[eigs > 1e-15]
    p = pos / float(np.sum(pos)) if pos.size > 0 else np.array([1.0], dtype=np.float64)
    eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    resultant_r = float(np.linalg.norm(np.mean(u, axis=0)))
    return {
        "gram_min_eig_unclamped": float(np.min(eigs)),
        "effective_rank": eff_rank,
        "resultant_R": resultant_r,
    }


def evaluate_t059_gain_cpu_criteria(
    *,
    trajs_alpha2: Mapping[str, np.ndarray],
    trajs_alpha1: Mapping[str, np.ndarray],
    zero_step_max_abs: float,
    repeat_max_abs: float,
) -> dict[str, Any]:
    """Evaluate pre-registered Phase 1 CPU Go/No-Go criteria gating Phase 2 Visual Execution."""
    per_prompt: dict[str, dict[str, Any]] = {}
    all_finite_fp32 = True
    all_finite_fp16 = True
    max_state_norm = 0.0
    min_eff_rank = float("inf")
    max_resultant_r = 0.0
    max_amp_ratio = 0.0

    for pid in PROMPTS:
        z2 = np.asarray(trajs_alpha2[pid], dtype=np.float64)
        z1 = np.asarray(trajs_alpha1[pid], dtype=np.float64)
        fin32 = bool(np.all(np.isfinite(z2)))
        with np.errstate(over="ignore", invalid="ignore"):
            fin16 = bool(np.all(np.isfinite(z2.astype(np.float16))))
        all_finite_fp32 = all_finite_fp32 and fin32
        all_finite_fp16 = all_finite_fp16 and fin16

        norms = np.linalg.norm(z2, axis=-1)
        p_max_norm = float(np.max(norms)) if fin32 else float("inf")
        max_state_norm = max(max_state_norm, p_max_norm)

        net2 = float(np.linalg.norm(z2[-1] - z2[0])) if fin32 else float("inf")
        net1 = float(np.linalg.norm(z1[-1] - z1[0]))
        amp_ratio = net2 / max(net1, 1e-12) if fin32 else 0.0
        max_amp_ratio = max(max_amp_ratio, amp_ratio)

        incs = np.diff(z2, axis=0)
        gstats = _step_gram_stats_fp64(incs) if fin32 else {"gram_min_eig_unclamped": float("nan"), "effective_rank": 0.0, "resultant_R": 1.0}
        min_eff_rank = min(min_eff_rank, gstats["effective_rank"])
        max_resultant_r = max(max_resultant_r, gstats["resultant_R"])

        per_prompt[pid] = {
            "finite_fp32": fin32,
            "finite_fp16": fin16,
            "max_state_l2_norm": round(p_max_norm, 4) if math.isfinite(p_max_norm) else None,
            "net_l2_alpha1": round(net1, 4),
            "net_l2_alpha2": round(net2, 4) if math.isfinite(net2) else None,
            "amplification_ratio": round(amp_ratio, 4) if math.isfinite(amp_ratio) else None,
            **{k: round(v, 6) if math.isfinite(v) else None for k, v in gstats.items()},
        }

    # Cross-prompt final cosine between dog_grass and phoenix_monet under alpha=2
    f_dog = np.asarray(trajs_alpha2["dog_grass"][-1], dtype=np.float64)
    f_phx = np.asarray(trajs_alpha2["phoenix_monet"][-1], dtype=np.float64)
    if all_finite_fp32:
        nd = float(np.linalg.norm(f_dog))
        np_ = float(np.linalg.norm(f_phx))
        cross_cos = float(np.dot(f_dog, f_phx) / max(nd * np_, 1e-12))
    else:
        cross_cos = 1.0

    gates = {
        "G_FINITE": bool(all_finite_fp32 and all_finite_fp16),
        "G_ZERO_REPEAT": bool(zero_step_max_abs == 0.0 and repeat_max_abs == 0.0),
        "G_CROSS_PROMPT_SEPARATION": bool(cross_cos < 0.70),
        "G_DIRECTIONAL_DIVERSITY": bool(min_eff_rank >= 2.0 and max_resultant_r <= 0.90),
        "G_NORM_BOUNDED": bool(max_state_norm < 120.0),
        "G_NONTRIVIAL_AMPLIFICATION": bool(max_amp_ratio >= 1.35),
    }
    phase2_visual_go = all(gates.values())
    return {
        "schema": "stage-a-t059-gain-cpu-criteria-v1",
        "gates": gates,
        "phase2_visual_go": phase2_visual_go,
        "cross_prompt_final_cos_alpha2": round(cross_cos, 6),
        "max_state_l2_norm_alpha2": round(max_state_norm, 4) if math.isfinite(max_state_norm) else None,
        "min_step_effective_rank": round(min_eff_rank, 6),
        "max_step_resultant_R": round(max_resultant_r, 6),
        "max_amplification_ratio": round(max_amp_ratio, 4),
        "zero_step_max_abs": float(zero_step_max_abs),
        "repeat_max_abs": float(repeat_max_abs),
        "per_prompt": per_prompt,
    }


def build_t059_gain_plan_spec() -> dict[str, Any]:
    return {
        "schema": T059_GAIN_PLAN_SCHEMA,
        "generated_at_utc": utc_now_iso(),
        "intervention": {
            "arm_key": TARGET_ARM_KEY,
            "seed": TARGET_SEED,
            "checkpoint_step": 4096,
            "checkpoint_sha256": EXPECTED_ARM_A_S42_U4096_SHA256,
            "prompts": list(PROMPTS),
            "horizon": TARGET_HORIZON,
            "n_steps": TARGET_N_STEPS,
            "gain_alpha": GAIN_ALPHA,
            "baseline_alpha": BASELINE_ALPHA,
            "causal_feedback_preserved": True,
            "transition_descriptor_unchanged": True,
            "output_clipping_or_normalization": "FORBIDDEN_NONE",
        },
        "phase1_cpu_budget": {
            "core_forwards": CPU_CORE_FORWARDS,
            "zero_step_probes": CPU_ZERO_STEP_PROBES,
            "repeat_probes": CPU_REPEAT_PROBES,
            "max_cpu_forwards_ceiling": CPU_MAX_FORWARDS_CEILING,
            "gpu_calls": 0,
            "prior_calls": 0,
            "training_updates": 0,
        },
        "phase2_visual_budget": {
            "new_unique_images_cap": VISUAL_NEW_UNIQUE_IMAGES_CAP,
            "reused_verified_pngs": VISUAL_REUSED_VERIFIED_PNGS,
            "option_1_recommended_with_repeat_probes": {
                "new_unique_images": 60,
                "hash_only_repeat_probes": 2,
                "physical_k22_calls": VISUAL_OPTION1_PHYSICAL_CALLS,
                "launches": 2,
                "batch_split": [31, 31],
            },
            "option_2_strict_60_physical_cap": {
                "new_unique_images": 60,
                "hash_only_repeat_probes": 0,
                "physical_k22_calls": VISUAL_OPTION2_PHYSICAL_CALLS,
                "launches": 2,
                "batch_split": [30, 30],
            },
            "max_launches": VISUAL_MAX_LAUNCHES,
            "wall_timeout_sec_per_launch": VISUAL_WALL_TIMEOUT_SEC_PER_LAUNCH,
            "storage_budget_mib": VISUAL_STORAGE_BUDGET_MIB,
            "decoder_settings": "K22 768x768 FP16, 50 DDPM steps, guidance=4.0, seed=8599, exact matched noise/neg embeds, zero clipping",
            "blind_evaluation": "6 blinded sequences (3 per prompt: static_anchor, alpha=1, alpha=2), 7-axis rubric, N/A on interaction_plausibility, no aggregate score",
        },
        "cpu_go_no_go_thresholds": {
            "G_FINITE": "100% finite FP32 and FP16 across all 60 alpha=2 steps",
            "G_ZERO_REPEAT": "zero_step_max_abs == 0.0 and repeat_max_abs == 0.0",
            "G_CROSS_PROMPT_SEPARATION": "cos(z_dog(1.0), z_phoenix(1.0)) < 0.70",
            "G_DIRECTIONAL_DIVERSITY": "min step effective_rank >= 2.0 and max resultant R <= 0.90",
            "G_NORM_BOUNDED": "max ||z_k||_2 < 120.0",
            "G_NONTRIVIAL_AMPLIFICATION": "net_l2(alpha=2) / net_l2(alpha=1) >= 1.35 on >= 1 prompt",
        },
    }


def verify_t059_gain_manifest(
    *,
    manifest_path: Path,
    verify_script_hashes: bool = True,
    require_phase: str = "cpu",
) -> dict[str, Any]:
    """Fail-closed manifest check (never imports torch)."""
    manifest_path = Path(manifest_path).resolve()
    out: dict[str, Any] = {
        "schema": T059_GAIN_CORE_SCHEMA,
        "command": "check-config",
        "checked_at_utc": utc_now_iso(),
        "torch_imported": "torch" in sys.modules,
        "authorized": False,
        "error": None,
    }
    if not manifest_path.is_file():
        out["error"] = "MISSING_EXECUTION_MANIFEST"
        return out
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    out["manifest_sha256"] = sha256_file(manifest_path)

    if mf.get("schema") != T059_GAIN_MANIFEST_SCHEMA:
        out["error"] = f"INVALID_SCHEMA:{mf.get('schema')}"
        return out
    if str(mf.get("arm_key")) != TARGET_ARM_KEY or int(mf.get("seed", -1)) != TARGET_SEED:
        out["error"] = "INVALID_ARM_OR_SEED"
        return out
    if float(mf.get("gain_alpha", -1.0)) != GAIN_ALPHA or int(mf.get("n_steps", -1)) != TARGET_N_STEPS:
        out["error"] = "INVALID_GAIN_OR_N_STEPS"
        return out
    if not bool(mf.get("causal_feedback_preserved", False)) or not bool(mf.get("transition_descriptor_unchanged", False)):
        out["error"] = "CAUSAL_OR_DESCRIPTOR_CONTRACT_VIOLATION"
        return out
    if bool(mf.get("allow_output_clipping_or_normalization", True)):
        out["error"] = "OUTPUT_CLIPPING_FORBIDDEN"
        return out
    if int(mf.get("max_cpu_forwards_ceiling", 999)) > CPU_MAX_FORWARDS_CEILING:
        out["error"] = "CPU_CAP_EXCEEDED"
        return out
    if int(mf.get("max_new_unique_images_ceiling", 999)) > VISUAL_NEW_UNIQUE_IMAGES_CAP:
        out["error"] = "NEW_IMAGES_CAP_EXCEEDED"
        return out
    for k in ("heldout50_sealed", "reserve23_sealed", "excluded13_sealed"):
        if not bool(mf.get(k, False)):
            out["error"] = f"PROTECTED_SPLIT_UNSEALED:{k}"
            return out
    if int(mf.get("prior_calls_cap", -1)) != 0 or int(mf.get("training_updates_cap", -1)) != 0:
        out["error"] = "PRIOR_OR_TRAINING_CAP_NONZERO"
        return out
    if str(mf.get("arm_a_s42_u4096_checkpoint_sha256", "")) != EXPECTED_ARM_A_S42_U4096_SHA256:
        out["error"] = "CHECKPOINT_SHA_MISMATCH"
        return out
    if str(mf.get("t055b_prior_embeds_npz_sha256", "")) != EXPECTED_PRIOR_NPZ_SHA256:
        out["error"] = "PRIOR_NPZ_SHA_MISMATCH"
        return out
    if str(mf.get("t056_cpu_trajectories_compact_npz_sha256", "")) != EXPECTED_T056_CPU_NPZ_SHA256:
        out["error"] = "T056_NPZ_SHA_MISMATCH"
        return out

    if verify_script_hashes:
        pinned = mf.get("pinned_script_sha256s", {})
        for sname in MANDATORY_PINNED_SCRIPTS:
            if sname not in pinned or not str(pinned[sname]).strip():
                out["error"] = f"MISSING_SCRIPT_PIN:{sname}"
                return out
            sp = SCRIPT_DIR / sname
            if not sp.is_file() or sha256_file(sp) != str(pinned[sname]):
                out["error"] = f"SCRIPT_SHA_MISMATCH:{sname}"
                return out

    flag_key = "cpu_execution_released" if require_phase == "cpu" else "visual_execution_released"
    if not bool(mf.get(flag_key, False)):
        out["error"] = f"EXECUTION_NOT_RELEASED:{flag_key}"
        return out
    signoff = str(mf.get("owner_signoff_id", "")).strip()
    if not signoff or signoff.upper().startswith("PENDING"):
        out["error"] = "OWNER_SIGNOFF_PENDING_OR_EMPTY"
        return out

    out["authorized"] = True
    out["owner_signoff_id"] = signoff
    return out
