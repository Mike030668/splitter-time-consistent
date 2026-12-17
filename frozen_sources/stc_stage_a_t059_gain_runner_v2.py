#!/usr/bin/env python3
"""STC-T059-GAIN V2 Real Integrated CPU & Visual Runner (Option 1: <= 64 CPU Forwards, <= 62 Physical K22 Calls).

Preserves V1 scripts untouched. Implements:
- Fail-closed V2 manifest verification (`torch` NOT imported on `check-config`), binding Option 1 (`64` CPU / `60` new images / `62` physical K22 calls), exact checkpoint/input/script SHA-256 pins, and protected-split seals.
- Real Phase 1 CPU executor (`run-cpu`) with atomic fcntl-locked `T059CpuForwardLedger` (`<= 64` physical forwards including retries/failures), exact stored `alpha=1.0` reuse (`full_real_alpha1_replay_performed = False`), anchor/descriptor/first-step-raw-delta parity check without extra forwards, hardened 6-gate evaluator rejecting near-zero denominators/directions as undefined, descriptive L2/common-energy/max-cosine reporting, and Phase 1 -> Phase 2 hash-bound render plan + packed NPZ export.
- Real Phase 2 Visual executor (`run-visual`) fail-closed against Phase 1 receipt hash & `phase2_visual_go == True`, re-verifying all `62/62` reused PNGs (`2` T055-B + `5` T056 + `55` T058-VIS) at launch, reusing proven T055/T058 K22 `768x768` FP16 loader (CUDA-only live, injectable `pipeline_factory` for mocked tests), atomic `CumulativeCallLedger` (`<= 62` physical calls), zero latent clipping/normalization, verified `6` GIFs (`3100 ms`, `0` MP4s), `4` unblinded sheets, `8` strictly blinded sheets, and 7-axis blind rubric template.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import random
import signal
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_stage_a_t058_vis_core_v1 import (  # noqa: E402
    DECODER_GUIDANCE_SCALE,
    DECODER_HEIGHT,
    DECODER_NUM_INFERENCE_STEPS,
    DECODER_SEED_MAIN,
    DECODER_WIDTH,
    GIF_FRAME_DURATION_MS,
    LATENT_HEIGHT,
    LATENT_WIDTH,
    MOVQ_SCALE_FACTOR,
    verify_png_valid_768,
)
from stc_stage_a_t058_vis_runner_v2 import (  # noqa: E402
    CumulativeCallLedger,
    _atomic_save_png,
    save_verified_indexed_gif,
)
from stc_stage_a_t059_gain_core_v1 import (  # noqa: E402
    CPU_MAX_FORWARDS_CEILING,
    EXPECTED_ARM_A_S42_U4096_SHA256,
    EXPECTED_PRIOR_NPZ_SHA256,
    EXPECTED_T056_CPU_NPZ_SHA256,
    GAIN_ALPHA,
    PROMPTS,
    TARGET_ARM_KEY,
    TARGET_HISTORY_CAP,
    TARGET_HORIZON,
    TARGET_N_STEPS,
    TARGET_SEED,
    T059GainError,
    VISUAL_MAX_LAUNCHES,
    VISUAL_NEW_UNIQUE_IMAGES_CAP,
    VISUAL_OPTION1_PHYSICAL_CALLS,
    VISUAL_REUSED_VERIFIED_PNGS,
    VISUAL_STORAGE_BUDGET_MIB,
    VISUAL_WALL_TIMEOUT_SEC_PER_LAUNCH,
    atomic_write_json,
    rollout_arm_a_gain_n30,
    sha256_file,
    utc_now_iso,
)

T059_GAIN_RUNNER_V2_SCHEMA = "stage-a-t059-gain-runner-v2"
T059_GAIN_MANIFEST_V2_SCHEMA = "stage-a-t059-gain-execution-manifest-v2"
T059_GAIN_CPU_LEDGER_SCHEMA = "stage-a-t059-gain-cpu-forward-ledger-v2"
BINDING_SELECTED_OPTION = "option_1_64_cpu_62_k22"
ZERO_DENOM_TOL = 1e-12

MANDATORY_PINNED_SCRIPTS_V2: tuple[str, ...] = (
    "stc_stage_a_t059_gain_core_v1.py",
    "stc_stage_a_t059_gain_runner_v2.py",
    "stc_stage_a_t059_gain_external_supervisor_v2.py",
    "stc_stage_a_t058_vis_core_v1.py",
    "stc_stage_a_t058_vis_runner_v2.py",
    "stc_stage_a_t058_vis_external_supervisor_v2.py",
    "stc_stage_a_t032_v3_ladder_core_v1.py",
    "stc_stage_a_t044_unified_trainer_core_v2_2.py",
    "stc_stage_a_t055_frozen_visual_runner_v1.py",
)

BLIND_KEY_T059_GAIN: tuple[dict[str, Any], ...] = (
    {"blind_code": "G1_SEQ_01", "prompt_id": "dog_grass", "arm_tag": "arm_a_alpha2", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
    {"blind_code": "G1_SEQ_02", "prompt_id": "dog_grass", "arm_tag": "static_anchor", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
    {"blind_code": "G1_SEQ_03", "prompt_id": "dog_grass", "arm_tag": "arm_a_alpha1", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
    {"blind_code": "G2_SEQ_01", "prompt_id": "phoenix_monet", "arm_tag": "static_anchor", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
    {"blind_code": "G2_SEQ_02", "prompt_id": "phoenix_monet", "arm_tag": "arm_a_alpha1", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
    {"blind_code": "G2_SEQ_03", "prompt_id": "phoenix_monet", "arm_tag": "arm_a_alpha2", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
)


class T059CpuForwardLedger:
    """Atomic fcntl-locked cumulative physical CPU forward ledger (<= 64 forwards including retries/failures)."""

    def __init__(self, path: Path, *, max_forwards: int = CPU_MAX_FORWARDS_CEILING) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.max_forwards = int(max_forwards)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read_unlocked(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "schema": T059_GAIN_CPU_LEDGER_SCHEMA,
                "max_forwards_ceiling": self.max_forwards,
                "physical_forwards_used": 0,
                "events": [],
            }
        return json.loads(self.path.read_text(encoding="utf-8"))

    def read_snapshot(self) -> dict[str, Any]:
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                return self._read_unlocked()
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def reserve_forwards(self, count: int, *, tag: str, nonce: str) -> dict[str, Any]:
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_unlocked()
                used = int(data.get("physical_forwards_used", 0))
                cap = int(data.get("max_forwards_ceiling", self.max_forwards))
                if used + int(count) > cap:
                    raise T059GainError(f"CPU_FORWARD_CAP_EXCEEDED:{used}+{count}>{cap}")
                data["physical_forwards_used"] = used + int(count)
                data.setdefault("events", []).append(
                    {"tag": tag, "count": int(count), "nonce": nonce, "ts_utc": utc_now_iso()}
                )
                atomic_write_json(self.path, data)
                return data
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def verify_62_reused_pngs(
    *,
    t058_manifest_csv: Path,
    t055b_frames_dir: Path,
    t056_frames_dir: Path,
    t058_frames_dir: Path,
) -> dict[str, Any]:
    """Verify all 62 reused Arm A alpha=1.0 N30 + anchor PNGs on disk (exact 768x768 RGB & SHA-256)."""
    t058_manifest_csv = Path(t058_manifest_csv).resolve()
    if not t058_manifest_csv.is_file():
        raise T059GainError(f"MISSING_T058_MANIFEST_CSV:{t058_manifest_csv.name}")
    with t058_manifest_csv.open("r", encoding="utf-8") as cf:
        rows = [r for r in csv.DictReader(cf) if r["arm"] == "arm_a" and r["horizon"] == "n30"]
    if len(rows) != VISUAL_REUSED_VERIFIED_PNGS:
        raise T059GainError(f"EXPECTED_62_REUSED_ROWS:got={len(rows)}")

    t55 = Path(t055b_frames_dir).resolve()
    t56 = Path(t056_frames_dir).resolve()
    t58 = Path(t058_frames_dir).resolve()
    verified_map: dict[str, dict[str, Any]] = {}
    by_source: dict[str, int] = {}

    for r in rows:
        slot_id = str(r["logical_slot_id"])
        cat = str(r["source_category"])
        rel = str(r["canonical_relpath"])
        exp_sha = str(r["png_sha256"])
        if cat == "REUSED_T055B_EXACT_FP16":
            sub = rel.split("/frames/", 1)[1] if "/frames/" in rel else rel
            p = t55 / sub
        elif cat == "REUSED_T056_EXACT_FP16":
            sub = rel.split("/frames/", 1)[1] if "/frames/" in rel else rel
            p = t56 / sub
        elif cat == "NEW_T058_V2":
            sub = rel[len("frames/") :] if rel.startswith("frames/") else rel
            p = t58 / sub
        else:
            raise T059GainError(f"UNKNOWN_REUSED_SOURCE_CATEGORY:{cat}")

        if not verify_png_valid_768(p):
            raise T059GainError(f"REUSED_PNG_INVALID_OR_MISSING:{slot_id}")
        got_sha = sha256_file(p)
        if got_sha != exp_sha:
            raise T059GainError(f"REUSED_PNG_SHA_MISMATCH:{slot_id}")
        by_source[cat] = by_source.get(cat, 0) + 1
        verified_map[slot_id] = {
            "logical_slot_id": slot_id,
            "prompt_id": str(r["prompt_id"]),
            "ord": int(r["ord"]),
            "source_category": cat,
            "canonical_relpath": rel,
            "png_sha256": got_sha,
            "resolved_path": str(p),
        }

    return {
        "schema": "stage-a-t059-gain-reused-62-png-custody-v2",
        "verified_at_utc": utc_now_iso(),
        "verified_count": len(verified_map),
        "expected_count": VISUAL_REUSED_VERIFIED_PNGS,
        "by_source_category": by_source,
        "slots": verified_map,
    }


def verify_t059_gain_v2_manifest(
    *,
    manifest_path: Path,
    verify_script_hashes: bool = True,
    require_phase: str = "cpu",
) -> dict[str, Any]:
    """Fail-closed V2 manifest check (never imports torch)."""
    manifest_path = Path(manifest_path).resolve()
    out: dict[str, Any] = {
        "schema": T059_GAIN_RUNNER_V2_SCHEMA,
        "command": "check-config",
        "checked_at_utc": utc_now_iso(),
        "torch_imported": "torch" in sys.modules,
        "k22_loaded": False,
        "authorized": False,
        "error": None,
    }
    if not manifest_path.is_file():
        out["error"] = "MISSING_EXECUTION_MANIFEST"
        return out
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    out["manifest_sha256"] = sha256_file(manifest_path)

    if mf.get("schema") != T059_GAIN_MANIFEST_V2_SCHEMA:
        out["error"] = f"INVALID_SCHEMA:{mf.get('schema')}"
        return out
    if str(mf.get("selected_option", "")) != BINDING_SELECTED_OPTION:
        out["error"] = f"INVALID_OPTION:{mf.get('selected_option')}"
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
    if int(mf.get("max_cpu_forwards_ceiling", 999)) != CPU_MAX_FORWARDS_CEILING:
        out["error"] = "INVALID_CPU_CAP"
        return out
    if int(mf.get("max_new_unique_images_ceiling", 999)) != VISUAL_NEW_UNIQUE_IMAGES_CAP:
        out["error"] = "INVALID_NEW_IMAGES_CAP"
        return out
    if int(mf.get("max_physical_k22_calls_ceiling", 999)) != VISUAL_OPTION1_PHYSICAL_CALLS:
        out["error"] = "INVALID_PHYSICAL_K22_CAP"
        return out
    if int(mf.get("max_launches", 99)) > VISUAL_MAX_LAUNCHES:
        out["error"] = "MAX_LAUNCHES_EXCEEDS_CAP"
        return out
    if float(mf.get("wall_timeout_sec_per_launch", 99999.0)) > VISUAL_WALL_TIMEOUT_SEC_PER_LAUNCH:
        out["error"] = "WALL_TIMEOUT_EXCEEDS_CAP"
        return out
    if float(mf.get("storage_budget_mib", 99999.0)) > VISUAL_STORAGE_BUDGET_MIB:
        out["error"] = "STORAGE_BUDGET_EXCEEDS_CAP"
        return out
    for lk in ("heldout50_sealed", "reserve23_sealed", "excluded13_sealed"):
        if not bool(mf.get(lk, False)):
            out["error"] = f"PROTECTED_SPLIT_UNSEALED:{lk}"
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
        pinned = mf.get("pinned_script_sha256s")
        if not isinstance(pinned, Mapping):
            out["error"] = "MISSING_PINNED_SCRIPTS"
            return out
        for sname in MANDATORY_PINNED_SCRIPTS_V2:
            if sname not in pinned or not str(pinned[sname]).strip():
                out["error"] = f"MISSING_MANDATORY_SCRIPT_PIN:{sname}"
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
    out["selected_option"] = BINDING_SELECTED_OPTION
    return out


def evaluate_t059_gain_v2_cpu_criteria(
    *,
    trajs_alpha2: Mapping[str, np.ndarray],
    trajs_alpha1: Mapping[str, np.ndarray],
    zero_step_max_abs: float,
    repeat_max_abs: float,
) -> dict[str, Any]:
    """Hardened 6-gate CPU evaluator rejecting malformed/nonfinite/near-zero-denominator inputs as undefined."""
    per_prompt: dict[str, dict[str, Any]] = {}
    all_finite_fp32 = True
    all_finite_fp16 = True
    all_shapes_ok = True
    all_directions_defined = True
    all_denominators_defined = True
    max_state_norm = 0.0
    min_eff_rank = float("inf")
    max_resultant_r = 0.0
    max_amp_ratio = 0.0

    for pid in PROMPTS:
        if pid not in trajs_alpha2 or pid not in trajs_alpha1:
            all_shapes_ok = False
            per_prompt[pid] = {"error": "MISSING_PROMPT_ARRAY"}
            continue
        z2 = np.asarray(trajs_alpha2[pid], dtype=np.float64)
        z1 = np.asarray(trajs_alpha1[pid], dtype=np.float64)
        if z2.shape != (31, 1280) or z1.shape != (31, 1280):
            all_shapes_ok = False
            per_prompt[pid] = {"error": f"INVALID_SHAPE:{z2.shape}:{z1.shape}"}
            continue
        fin32 = bool(np.all(np.isfinite(z2)) and np.all(np.isfinite(z1)))
        with np.errstate(over="ignore", invalid="ignore"):
            fin16 = bool(np.all(np.isfinite(z2.astype(np.float16))))
        all_finite_fp32 = all_finite_fp32 and fin32
        all_finite_fp16 = all_finite_fp16 and fin16
        if not fin32:
            per_prompt[pid] = {"finite_fp32": False, "finite_fp16": fin16}
            continue

        norms = np.linalg.norm(z2, axis=-1)
        p_max_norm = float(np.max(norms))
        max_state_norm = max(max_state_norm, p_max_norm)

        net2 = float(np.linalg.norm(z2[-1] - z2[0]))
        net1 = float(np.linalg.norm(z1[-1] - z1[0]))
        if net1 <= ZERO_DENOM_TOL:
            all_denominators_defined = False
            amp_ratio = None
        else:
            amp_ratio = net2 / net1
            max_amp_ratio = max(max_amp_ratio, amp_ratio)

        incs = np.diff(z2, axis=0)  # [30, 1280]
        inc_norms = np.linalg.norm(incs, axis=-1)
        valid_inc_count = int(np.sum(inc_norms > ZERO_DENOM_TOL))
        if valid_inc_count != TARGET_N_STEPS:
            all_directions_defined = False
            eff_rank = None
            resultant_r = None
            min_eig = None
        else:
            u = incs / inc_norms[:, None]
            gram = (u @ u.T) / float(TARGET_N_STEPS)
            eigs = np.linalg.eigvalsh(gram)
            min_eig = float(np.min(eigs))
            pos = eigs[eigs > 1e-15]
            p = pos / float(np.sum(pos))
            eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
            resultant_r = float(np.linalg.norm(np.mean(u, axis=0)))
            min_eff_rank = min(min_eff_rank, eff_rank)
            max_resultant_r = max(max_resultant_r, resultant_r)

        per_prompt[pid] = {
            "finite_fp32": fin32,
            "finite_fp16": fin16,
            "valid_increments_count": valid_inc_count,
            "expected_increments_count": TARGET_N_STEPS,
            "max_state_l2_norm": round(p_max_norm, 4),
            "final_state_l2_norm": round(float(norms[-1]), 4),
            "net_l2_alpha1": round(net1, 4),
            "net_l2_alpha2": round(net2, 4),
            "amplification_ratio": round(amp_ratio, 4) if amp_ratio is not None else None,
            "step_gram_min_eig_unclamped": round(min_eig, 10) if min_eig is not None else None,
            "step_effective_rank": round(eff_rank, 6) if eff_rank is not None else None,
            "step_resultant_R": round(resultant_r, 6) if resultant_r is not None else None,
        }

    # Cross-prompt trajectory metrics (cosine, L2, common net displacement energy)
    cross_cos_final = None
    max_cross_cos_traj = None
    mean_pairwise_l2_final = None
    common_net_energy_frac = None
    if all_shapes_ok and all_finite_fp32:
        zd = np.asarray(trajs_alpha2["dog_grass"], dtype=np.float64)
        zp = np.asarray(trajs_alpha2["phoenix_monet"], dtype=np.float64)
        nd = np.linalg.norm(zd, axis=-1)
        np_ = np.linalg.norm(zp, axis=-1)
        if bool(np.all(nd > ZERO_DENOM_TOL)) and bool(np.all(np_ > ZERO_DENOM_TOL)):
            cos_curve = np.sum(zd * zp, axis=-1) / (nd * np_)
            cross_cos_final = float(cos_curve[-1])
            max_cross_cos_traj = float(np.max(cos_curve))
        else:
            all_denominators_defined = False
        mean_pairwise_l2_final = float(np.linalg.norm(zd[-1] - zp[-1]))
        d_mat = np.stack([zd[-1] - zd[0], zp[-1] - zp[0]], axis=0)
        mean_d = np.mean(d_mat, axis=0)
        tot_e = float(np.mean(np.sum(d_mat * d_mat, axis=-1)))
        if tot_e > ZERO_DENOM_TOL:
            common_net_energy_frac = float(np.sum(mean_d * mean_d) / tot_e)
        else:
            all_denominators_defined = False

    gates = {
        "G_FINITE": bool(all_shapes_ok and all_finite_fp32 and all_finite_fp16),
        "G_ZERO_REPEAT": bool(zero_step_max_abs == 0.0 and repeat_max_abs == 0.0),
        "G_CROSS_PROMPT_SEPARATION": bool(cross_cos_final is not None and cross_cos_final < 0.70),
        "G_DIRECTIONAL_DIVERSITY": bool(all_directions_defined and min_eff_rank >= 2.0 and max_resultant_r <= 0.90),
        "G_NORM_BOUNDED": bool(all_shapes_ok and all_finite_fp32 and max_state_norm < 120.0),
        "G_NONTRIVIAL_AMPLIFICATION": bool(all_denominators_defined and max_amp_ratio >= 1.35),
    }
    return {
        "schema": "stage-a-t059-gain-v2-cpu-criteria",
        "gates": gates,
        "phase2_visual_go": all(gates.values()),
        "pragmatic_screening_note": "Pragmatic screening thresholds, not mathematical stability criteria; Arm B 187..220 refers to net displacement, not state norm; step rank across time is distinct from cross-prompt rank.",
        "step_rank_across_time_distinct_from_cross_prompt_rank": True,
        "cross_prompt_final_cos_alpha2": round(cross_cos_final, 6) if cross_cos_final is not None else None,
        "max_cross_prompt_cos_over_trajectory": round(max_cross_cos_traj, 6) if max_cross_cos_traj is not None else None,
        "mean_pairwise_l2_final": round(mean_pairwise_l2_final, 4) if mean_pairwise_l2_final is not None else None,
        "common_net_energy_frac": round(common_net_energy_frac, 6) if common_net_energy_frac is not None else None,
        "max_state_l2_norm_alpha2": round(max_state_norm, 4) if all_finite_fp32 else None,
        "min_step_effective_rank": round(min_eff_rank, 6) if math.isfinite(min_eff_rank) else None,
        "max_step_resultant_R": round(max_resultant_r, 6) if all_directions_defined else None,
        "max_amplification_ratio": round(max_amp_ratio, 4) if all_denominators_defined else None,
        "zero_step_max_abs": float(zero_step_max_abs),
        "repeat_max_abs": float(repeat_max_abs),
        "per_prompt": per_prompt,
    }


def run_t059_gain_cpu_phase1(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    checkpoint_path: Path,
    prior_embeds_npz: Path,
    t056_trajectories_npz: Path,
    t058_packed_latents_npz: Path,
    verify_script_hashes: bool = True,
    model_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Execute Phase 1 CPU diagnostics (<= 64 physical forwards) and export Phase 2 plan if PASS."""
    task_dir = Path(task_dir).resolve()
    receipts_dir = task_dir / "receipts"
    work_dir = task_dir / "work"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    chk = verify_t059_gain_v2_manifest(
        manifest_path=manifest_path,
        verify_script_hashes=verify_script_hashes,
        require_phase="cpu",
    )
    if not chk["authorized"]:
        raise T059GainError(f"UNAUTHORIZED_CPU_PHASE:{chk.get('error')}")

    is_synthetic = model_factory is not None
    if not is_synthetic:
        if sha256_file(checkpoint_path) != EXPECTED_ARM_A_S42_U4096_SHA256:
            raise T059GainError("RUNTIME_CHECKPOINT_SHA_MISMATCH")
        if sha256_file(prior_embeds_npz) != EXPECTED_PRIOR_NPZ_SHA256:
            raise T059GainError("RUNTIME_PRIOR_NPZ_SHA_MISMATCH")
        if sha256_file(t056_trajectories_npz) != EXPECTED_T056_CPU_NPZ_SHA256:
            raise T059GainError("RUNTIME_T056_NPZ_SHA_MISMATCH")

    import torch
    import stc_stage_a_t032_v3_ladder_core_v1 as t032
    import stc_stage_a_t044_unified_trainer_core_v2_2 as t044

    if is_synthetic:
        model = model_factory()
    else:
        model = t032.build_v3_ladder_model("v3c", d_model=256)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    model.eval()

    fwd_ledger = T059CpuForwardLedger(receipts_dir / "t059_gain_cpu_forward_ledger.json", max_forwards=CPU_MAX_FORWARDS_CEILING)

    z_prior = np.load(prior_embeds_npz, allow_pickle=False)
    z_t56 = np.load(t056_trajectories_npz, allow_pickle=False)

    trajs_a2: dict[str, np.ndarray] = {}
    trajs_a1: dict[str, np.ndarray] = {}
    anchor_parity: dict[str, float] = {}
    first_step_raw_delta_parity: dict[str, float] = {}
    zero_step_errs: list[float] = []
    repeat_errs: list[float] = []

    for pid in PROMPTS:
        anc_np = np.asarray(z_prior[f"unclip_emb_{pid}"], dtype=np.float32).reshape(1, 1280)
        th_np = np.asarray(z_prior[f"text_hidden_{pid}"], dtype=np.float32).reshape(1, 77, 1280)
        a1_np = np.asarray(z_t56[f"traj_{pid}_arm_a_internal_n30"], dtype=np.float32)
        trajs_a1[pid] = a1_np
        anchor_parity[pid] = float(np.max(np.abs(anc_np[0] - a1_np[0])))
        if anchor_parity[pid] > 1e-5:
            raise T059GainError(f"ANCHOR_MISMATCH_VS_T056:{pid}:{anchor_parity[pid]}")

        anc_t = torch.from_numpy(anc_np)
        th_t = torch.from_numpy(th_np)
        tm_t = torch.ones((1, 77), dtype=torch.bool)

        # 1. Zero-step exactness probe (1 physical forward)
        fwd_ledger.reserve_forwards(1, tag=f"zero_step_{pid}", nonce=nonce)
        with torch.no_grad():
            z_out = model(
                anchor_latent=anc_t,
                current_latent=anc_t,
                history_latents=anc_t.unsqueeze(1),
                history_progress=torch.zeros((1, 1), dtype=torch.float32),
                history_valid_mask=torch.ones((1, 1), dtype=torch.bool),
                text_hidden_states=th_t,
                text_valid_mask=tm_t,
                transition=torch.zeros((1, 5), dtype=torch.float32),
                mode="local",
            )["delta_local"]
        zero_step_errs.append(float(torch.max(torch.abs(GAIN_ALPHA * z_out)).item()))

        # 2. 30-step causal gain rollout (30 physical forwards)
        fwd_ledger.reserve_forwards(TARGET_N_STEPS, tag=f"rollout_alpha2_{pid}", nonce=nonce)
        res = rollout_arm_a_gain_n30(
            model=model,
            core_v1=t032,
            append_history_fn=t044._append_capped_history,
            anchor_lat=anc_t,
            text_h=th_t,
            text_m=tm_t,
            alpha=GAIN_ALPHA,
            n_steps=TARGET_N_STEPS,
            history_cap=TARGET_HISTORY_CAP,
        )
        trajs_a2[pid] = res["trajectory"]
        # First-step raw delta parity vs stored alpha=1 step 1 (0 extra forwards!)
        stored_step1_delta = a1_np[1] - a1_np[0]
        first_step_raw_delta_parity[pid] = float(np.max(np.abs(res["raw_deltas"][0] - stored_step1_delta)))

        # 3. Bitwise repeatability probe on step 1 (1 physical forward)
        fwd_ledger.reserve_forwards(1, tag=f"repeat_step1_{pid}", nonce=nonce)
        c1 = list(t032.schedule_coords_5tuple(TARGET_N_STEPS + 1, 0, 1))
        with torch.no_grad():
            r_out = model(
                anchor_latent=anc_t,
                current_latent=anc_t,
                history_latents=anc_t.unsqueeze(1),
                history_progress=torch.zeros((1, 1), dtype=torch.float32),
                history_valid_mask=torch.ones((1, 1), dtype=torch.bool),
                text_hidden_states=th_t,
                text_valid_mask=tm_t,
                transition=torch.tensor([c1], dtype=torch.float32),
                mode="local",
            )["delta_local"].numpy()
        repeat_errs.append(float(np.max(np.abs(r_out[0] - res["raw_deltas"][0]))))

    criteria = evaluate_t059_gain_v2_cpu_criteria(
        trajs_alpha2=trajs_a2,
        trajs_alpha1=trajs_a1,
        zero_step_max_abs=max(zero_step_errs),
        repeat_max_abs=max(repeat_errs),
    )
    led_snap = fwd_ledger.read_snapshot()

    # Save trajectories NPZ
    traj_npz = work_dir / "t059_gain_alpha2_trajectories.npz"
    np.savez(traj_npz, **{f"traj_{pid}_arm_a_alpha2_n30": trajs_a2[pid] for pid in PROMPTS})

    phase1_res = {
        "schema": "stage-a-t059-gain-phase1-cpu-results-v2",
        "generated_at_utc": utc_now_iso(),
        "nonce": nonce,
        "manifest_sha256": chk["manifest_sha256"],
        "full_real_alpha1_replay_performed": False,
        "physical_cpu_forwards_used": int(led_snap["physical_forwards_used"]),
        "max_cpu_forwards_ceiling": CPU_MAX_FORWARDS_CEILING,
        "anchor_parity_max_abs": anchor_parity,
        "first_step_raw_delta_parity_vs_stored_alpha1": first_step_raw_delta_parity,
        "trajectories_npz_sha256": sha256_file(traj_npz),
        "criteria": criteria,
        "phase2_visual_go": bool(criteria["phase2_visual_go"]),
    }
    phase1_path = receipts_dir / "t059_gain_cpu_results_v2.json"
    atomic_write_json(phase1_path, phase1_res)
    phase1_sha = sha256_file(phase1_path)

    # Build Phase 2 render plan & packed latents ONLY if Phase 1 PASS
    if criteria["phase2_visual_go"]:
        z_t58 = np.load(t058_packed_latents_npz, allow_pickle=False)
        packed: dict[str, np.ndarray] = {
            "negative_image_embeds": np.asarray(z_t58["negative_image_embeds"], dtype=np.float16),
        }
        render_jobs: list[dict[str, Any]] = []
        for pid in PROMPTS:
            init_key = f"init_latent__{pid}__s{DECODER_SEED_MAIN}"
            packed[init_key] = np.asarray(z_t58[init_key], dtype=np.float16)
            for k in range(1, TARGET_N_STEPS + 1):
                jid = f"{pid}__arm_a_alpha2__n30__ord{k:02d}"
                ekey = f"emb__{jid}"
                packed[ekey] = trajs_a2[pid][k].reshape(1, 1280).astype(np.float32)
                render_jobs.append(
                    {
                        "job_id": jid,
                        "prompt_id": pid,
                        "horizon": "n30",
                        "ord": k,
                        "seed": DECODER_SEED_MAIN,
                        "embed_npz_key": ekey,
                        "init_latent_npz_key": init_key,
                        "output_png_relpath": f"frames/{pid}/{pid}_s{DECODER_SEED_MAIN}_arm_a_alpha2_s42_n30_ord{k:02d}.png",
                        "hash_only": False,
                        "is_repeat_of": None,
                    }
                )
        # 2 hash-only repeatability probes (Option 1 = 60 new + 2 repeat = 62 physical K22 calls)
        render_jobs.append(
            {
                "job_id": "rep_probe_dog_grass_alpha2_n30_ord30",
                "prompt_id": "dog_grass",
                "horizon": "n30",
                "ord": 30,
                "seed": DECODER_SEED_MAIN,
                "embed_npz_key": "emb__dog_grass__arm_a_alpha2__n30__ord30",
                "init_latent_npz_key": f"init_latent__dog_grass__s{DECODER_SEED_MAIN}",
                "output_png_relpath": f"frames/dog_grass/dog_grass_s{DECODER_SEED_MAIN}_arm_a_alpha2_s42_n30_ord30.png",
                "hash_only": True,
                "is_repeat_of": "dog_grass__arm_a_alpha2__n30__ord30",
            }
        )
        render_jobs.append(
            {
                "job_id": "rep_probe_phoenix_monet_alpha2_n30_ord30",
                "prompt_id": "phoenix_monet",
                "horizon": "n30",
                "ord": 30,
                "seed": DECODER_SEED_MAIN,
                "embed_npz_key": "emb__phoenix_monet__arm_a_alpha2__n30__ord30",
                "init_latent_npz_key": f"init_latent__phoenix_monet__s{DECODER_SEED_MAIN}",
                "output_png_relpath": f"frames/phoenix_monet/phoenix_monet_s{DECODER_SEED_MAIN}_arm_a_alpha2_s42_n30_ord30.png",
                "hash_only": True,
                "is_repeat_of": "phoenix_monet__arm_a_alpha2__n30__ord30",
            }
        )
        packed_path = work_dir / "t059_gain_latents_768.npz"
        np.savez(packed_path, **packed)
        plan = {
            "schema": "stage-a-t059-gain-render-plan-v2",
            "generated_at_utc": utc_now_iso(),
            "selected_option": BINDING_SELECTED_OPTION,
            "phase1_results_sha256": phase1_sha,
            "packed_latents_npz_sha256": sha256_file(packed_path),
            "accounting": {
                "new_unique_images": VISUAL_NEW_UNIQUE_IMAGES_CAP,
                "repeat_probes": 2,
                "planned_physical_k22_calls": VISUAL_OPTION1_PHYSICAL_CALLS,
                "reused_verified_pngs": VISUAL_REUSED_VERIFIED_PNGS,
            },
            "blind_key_entries": list(BLIND_KEY_T059_GAIN),
            "render_jobs": render_jobs,
        }
        plan_path = receipts_dir / "t059_gain_render_plan_v2.json"
        atomic_write_json(plan_path, plan)
        phase1_res["phase2_render_plan_sha256"] = sha256_file(plan_path)
        phase1_res["packed_latents_npz_sha256"] = plan["packed_latents_npz_sha256"]

    return phase1_res


def run_t059_gain_visual_phase2(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    t058_manifest_csv: Path,
    t055b_frames_dir: Path,
    t056_frames_dir: Path,
    t058_frames_dir: Path,
    owner_decoder_authorized: bool = False,
    hardware_profile: str = "local_rtx5080_laptop",
    device: str = "cuda:0",
    max_calls_this_launch: int | None = 31,
    verify_script_hashes: bool = True,
    pipeline_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Execute Phase 2 visual batch (<= 62 physical K22 calls), fail-closed on Phase 1 hash & PASS."""
    task_dir = Path(task_dir).resolve()
    receipts_dir = task_dir / "receipts"
    work_dir = task_dir / "work"
    gifs_dir = task_dir / "gifs"
    sheets_dir = task_dir / "sheets"
    blind_dir = task_dir / "blinded_sheets"
    is_synthetic = pipeline_factory is not None

    chk = verify_t059_gain_v2_manifest(
        manifest_path=manifest_path,
        verify_script_hashes=verify_script_hashes,
        require_phase="visual",
    )
    if (not chk["authorized"]) or (not is_synthetic and not owner_decoder_authorized):
        raise T059GainError(f"UNAUTHORIZED_VISUAL_PHASE:{chk.get('error') or 'MISSING_FLAG'}")

    # Fail-closed Phase 1 gate & hash binding
    phase1_path = receipts_dir / "t059_gain_cpu_results_v2.json"
    plan_path = receipts_dir / "t059_gain_render_plan_v2.json"
    npz_path = work_dir / "t059_gain_latents_768.npz"
    if not phase1_path.is_file() or not plan_path.is_file() or not npz_path.is_file():
        raise T059GainError("PHASE1_ARTIFACTS_MISSING_BLOCKING_PHASE2")
    p1 = json.loads(phase1_path.read_text(encoding="utf-8"))
    if not bool(p1.get("phase2_visual_go", False)):
        raise T059GainError("PHASE1_CPU_CRITERIA_FAILED_BLOCKING_PHASE2")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if str(plan.get("phase1_results_sha256", "")) != sha256_file(phase1_path):
        raise T059GainError("PHASE1_RESULTS_SHA_MISMATCH_IN_RENDER_PLAN")
    if str(plan.get("packed_latents_npz_sha256", "")) != sha256_file(npz_path):
        raise T059GainError("PACKED_NPZ_SHA_MISMATCH_IN_RENDER_PLAN")

    # Verify all 62 reused PNGs at launch
    reused_info = verify_62_reused_pngs(
        t058_manifest_csv=t058_manifest_csv,
        t055b_frames_dir=t055b_frames_dir,
        t056_frames_dir=t056_frames_dir,
        t058_frames_dir=t058_frames_dir,
    )
    reused_slots = reused_info["slots"]

    import torch
    from stc_stage_a_t055_frozen_visual_runner_v1 import (
        T055LaunchLedger,
        _cuda_allocated_mib,
        _cuda_peak_allocated_mib,
        _load_real_k22_decoder_only,
        _make_contact_sheet,
        flush_gpu_memory,
    )
    import stc_track_b_t051_core_v1 as t051_core

    if not is_synthetic:
        if not str(device).startswith("cuda") or not torch.cuda.is_available():
            raise T059GainError("CUDA_UNAVAILABLE_NO_SILENT_CPU_FALLBACK")
        dev = torch.device(device)
    else:
        dev = torch.device("cpu")

    call_ledger = CumulativeCallLedger(receipts_dir / "t059_gain_call_ledger_v2.json", max_calls=VISUAL_OPTION1_PHYSICAL_CALLS)
    stale_uncertain = call_ledger.mark_stale_in_progress_uncertain(nonce=nonce)
    launch_ledger = T055LaunchLedger(receipts_dir / "t059_gain_launch_ledger_v2.json", max_launches=VISUAL_MAX_LAUNCHES)
    launch_ledger.reserve(nonce, hardware_profile=hardware_profile, manifest_sha256=str(chk["manifest_sha256"]))

    stop_state = {"requested": False, "reason": None}
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)

    def _on_sig(signum: int, _frame: Any) -> None:
        stop_state["requested"] = True
        stop_state["reason"] = f"SIGNAL_{signum}"

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    calls_this_launch = 0
    batch_limit = int(max_calls_this_launch) if max_calls_this_launch is not None else VISUAL_OPTION1_PHYSICAL_CALLS
    status_final = "COMPLETED"
    repeat_checks: list[dict[str, Any]] = []
    gpu_phases = {"prior_calls_in_run_visual": 0, "decoder_loaded_allocated_mib": 0.0, "peak_allocated_mib": 0.0, "post_unload_allocated_mib": 0.0}

    try:
        lsnap = call_ledger.read_snapshot()
        rec_jobs = lsnap.get("jobs", {})
        pending = [
            j for j in plan["render_jobs"]
            if str(rec_jobs.get(str(j["job_id"]), {}).get("status", ""))
            not in ("COMPLETED", "HASH_ONLY_VERIFIED", "BLOCKED_NONFINITE", "DECODER_FAILED", "UNCERTAIN_INTERRUPTED")
        ]

        with np.load(npz_path, allow_pickle=False) as npz:
            neg_emb_dev = torch.from_numpy(np.asarray(npz["negative_image_embeds"], dtype=np.float16)).to(device=dev, dtype=torch.float16)
            if pending and batch_limit > 0:
                if dev.type == "cuda":
                    with torch.cuda.device(dev):
                        torch.cuda.reset_peak_memory_stats(dev)
                hooks = pipeline_factory() if is_synthetic else None
                decoder = hooks["load_decoder"]() if hooks is not None else _load_real_k22_decoder_only(hf_cache_dir=t051_core.default_hf_transformers_cache_dir(), device=dev)
                if dev.type == "cuda":
                    gpu_phases["decoder_loaded_allocated_mib"] = _cuda_allocated_mib(dev)
                try:
                    for job in pending:
                        if stop_state["requested"]:
                            status_final = f"INTERRUPTED_{stop_state['reason']}"
                            break
                        if calls_this_launch >= batch_limit:
                            status_final = "PARTIAL_BATCH_LIMIT"
                            break
                        jid = str(job["job_id"])
                        e_fp32 = np.asarray(npz[str(job["embed_npz_key"])], dtype=np.float32)
                        with np.errstate(over="ignore", invalid="ignore"):
                            e_fp16 = e_fp32.astype(np.float16)
                        if not (bool(np.all(np.isfinite(e_fp32))) and bool(np.all(np.isfinite(e_fp16)))):
                            call_ledger.finalize_call(job_id=jid, status="BLOCKED_NONFINITE", error_message="Non-finite embedding")
                            continue

                        call_ledger.reserve_call(job_id=jid, nonce=nonce, is_repeat=bool(job.get("hash_only")))
                        calls_this_launch += 1

                        d_seed = int(job["seed"])
                        random.seed(d_seed)
                        np.random.seed(d_seed)
                        torch.manual_seed(d_seed)
                        if dev.type == "cuda":
                            torch.cuda.manual_seed_all(d_seed)
                        d_gen = torch.Generator(device=dev.type).manual_seed(d_seed)
                        emb_t = torch.from_numpy(e_fp32).to(device=dev, dtype=torch.float16)
                        init_t = torch.from_numpy(np.asarray(npz[str(job["init_latent_npz_key"])], dtype=np.float16)).to(device=dev, dtype=torch.float16)

                        try:
                            with torch.no_grad():
                                out_img = decoder(
                                    image_embeds=emb_t,
                                    negative_image_embeds=neg_emb_dev,
                                    height=DECODER_HEIGHT,
                                    width=DECODER_WIDTH,
                                    num_inference_steps=DECODER_NUM_INFERENCE_STEPS,
                                    guidance_scale=DECODER_GUIDANCE_SCALE,
                                    generator=d_gen,
                                    latents=init_t,
                                ).images[0].convert("RGB")
                        except Exception as exc:
                            call_ledger.finalize_call(job_id=jid, status="DECODER_FAILED", error_message=str(exc))
                            continue

                        if job.get("hash_only"):
                            ref_path = task_dir / str(job["output_png_relpath"])
                            with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tf:
                                out_img.save(tf.name, format="PNG")
                                rep_sha = sha256_file(Path(tf.name))
                            ref_sha = sha256_file(ref_path) if ref_path.is_file() else ""
                            max_diff = None
                            if ref_path.is_file():
                                with Image.open(ref_path) as rim:
                                    max_diff = int(np.max(np.abs(np.asarray(rim.convert("RGB"), dtype=np.int16) - np.asarray(out_img, dtype=np.int16))))
                            rres = {"job_id": jid, "is_repeat_of": job["is_repeat_of"], "repeat_sha256": rep_sha, "ref_sha256": ref_sha, "sha256_equal": bool(rep_sha == ref_sha and bool(ref_sha)), "max_pixel_abs_diff": max_diff}
                            repeat_checks.append(rres)
                            call_ledger.finalize_call(job_id=jid, status="HASH_ONLY_VERIFIED", png_sha256=rep_sha, extra={"repeat_result": rres})
                        else:
                            psha = _atomic_save_png(out_img, task_dir / str(job["output_png_relpath"]))
                            call_ledger.finalize_call(job_id=jid, status="COMPLETED", png_sha256=psha)
                finally:
                    if dev.type == "cuda":
                        gpu_phases["peak_allocated_mib"] = _cuda_peak_allocated_mib(dev)
                    del decoder
                    if dev.type == "cuda":
                        flush_gpu_memory(dev)
                        gpu_phases["post_unload_allocated_mib"] = _cuda_allocated_mib(dev)

        final_led = call_ledger.read_snapshot()
        all_done = all(
            str(final_led.get("jobs", {}).get(str(j["job_id"]), {}).get("status", ""))
            in ("COMPLETED", "HASH_ONLY_VERIFIED", "BLOCKED_NONFINITE", "DECODER_FAILED", "UNCERTAIN_INTERRUPTED")
            for j in plan["render_jobs"]
        )
        gif_verifications: list[dict[str, Any]] = []
        sheet_exports: list[dict[str, Any]] = []
        blind_exports: list[dict[str, Any]] = []

        if all_done:
            jobs_by_id = {str(j["job_id"]): j for j in plan["render_jobs"] if not j.get("hash_only")}

            def _load_alpha1(pid: str, k: int) -> Image.Image:
                p = Path(reused_slots[f"{pid}__arm_a__n30__ord{k:02d}"]["resolved_path"])
                with Image.open(p) as im:
                    return im.convert("RGB").copy()

            def _load_alpha2(pid: str, k: int) -> Image.Image:
                if k == 0:
                    return _load_alpha1(pid, 0)
                p = task_dir / str(jobs_by_id[f"{pid}__arm_a_alpha2__n30__ord{k:02d}"]["output_png_relpath"])
                if p.is_file():
                    with Image.open(p) as im:
                        return im.convert("RGB").copy()
                return Image.new("RGB", (DECODER_WIDTH, DECODER_HEIGHT), (20, 20, 20))

            seq_imgs: dict[tuple[str, str], list[Image.Image]] = {}
            for pid in PROMPTS:
                anc = _load_alpha1(pid, 0)
                imgs_static = [anc] * 31
                imgs_a1 = [_load_alpha1(pid, k) for k in range(31)]
                imgs_a2 = [_load_alpha2(pid, k) for k in range(31)]
                seq_imgs[(pid, "static_anchor")] = imgs_static
                seq_imgs[(pid, "arm_a_alpha1")] = imgs_a1
                seq_imgs[(pid, "arm_a_alpha2")] = imgs_a2

                for tag, imgs in (("static_anchor", imgs_static), ("arm_a_alpha1", imgs_a1), ("arm_a_alpha2", imgs_a2)):
                    gif_verifications.append(
                        save_verified_indexed_gif(
                            imgs,
                            gifs_dir / f"{pid}_s{DECODER_SEED_MAIN}_{tag}_n30.gif",
                            duration_ms=GIF_FRAME_DURATION_MS["n30"],
                            expected_frame_count=31,
                        )
                    )
                # Chronological alpha=2 N30 sheet + equal-progress comparison sheet
                n30_rows = []
                for r_idx in range(6):
                    chunk: list[Any] = list(imgs_a2[r_idx * 6 : (r_idx + 1) * 6])
                    while len(chunk) < 6:
                        chunk.append(None)
                    n30_rows.append((f"ord {r_idx*6}..{min(30, r_idx*6+5)}", chunk))
                s_chr = sheets_dir / f"{pid}_arm_a_alpha2_n30_chronological.png"
                _make_contact_sheet(
                    title=f"STC-T059-GAIN {pid} | Arm A alpha=2.0 N30 Chronological (31 native states, p in [0,1])",
                    row_specs=n30_rows,
                    col_headers=[f"+{c}" for c in range(6)],
                    out_path=s_chr,
                    tile_sz=160,
                )
                sheet_exports.append({"sheet": s_chr.name, "sha256": sha256_file(s_chr)})

                s_eq = sheets_dir / f"{pid}_gain_equal_progress_comparison.png"
                _make_contact_sheet(
                    title=f"STC-T059-GAIN {pid} | Equal-Progress Comparison (Static vs alpha=1 vs alpha=2, p=0..1)",
                    row_specs=[
                        ("Static Anchor", [imgs_static[k] for k in (0, 6, 12, 18, 24, 30)]),
                        ("Arm A alpha=1", [imgs_a1[k] for k in (0, 6, 12, 18, 24, 30)]),
                        ("Arm A alpha=2", [imgs_a2[k] for k in (0, 6, 12, 18, 24, 30)]),
                    ],
                    col_headers=[f"p={k/5:.1f}" for k in range(6)],
                    out_path=s_eq,
                    tile_sz=192,
                )
                sheet_exports.append({"sheet": s_eq.name, "sha256": sha256_file(s_eq)})

            # 8 strictly blinded sheets (6 chronological + 2 equal-progress)
            eq_blind: dict[str, list[tuple[str, list[Image.Image]]]] = {"dog_grass": [], "phoenix_monet": []}
            for entry in BLIND_KEY_T059_GAIN:
                bc = str(entry["blind_code"])
                pid = str(entry["prompt_id"])
                imgs = seq_imgs[(pid, str(entry["arm_tag"]))]
                brows = []
                for r_idx in range(6):
                    chunk = list(imgs[r_idx * 6 : (r_idx + 1) * 6])
                    while len(chunk) < 6:
                        chunk.append(None)
                    brows.append((f"ord {r_idx*6}..{min(30, r_idx*6+5)}", chunk))
                bout = blind_dir / f"{bc}_chronological.png"
                _make_contact_sheet(
                    title=f"T059-GAIN Blind Sequence {bc} | {pid} | N30 (31 native frames, p in [0,1])",
                    row_specs=brows,
                    col_headers=[f"+{c}" for c in range(6)],
                    out_path=bout,
                    tile_sz=160,
                )
                blind_exports.append({"sheet": bout.name, "sha256": sha256_file(bout)})
                eq_blind[pid].append((bc, [imgs[k] for k in (0, 6, 12, 18, 24, 30)]))

            for prefix, pid in (("G1", "dog_grass"), ("G2", "phoenix_monet")):
                beq = blind_dir / f"{prefix}_equal_progress_blinded.png"
                _make_contact_sheet(
                    title=f"T059-GAIN Blind Equal-Progress {prefix} | {pid} (p=0.0..1.0)",
                    row_specs=eq_blind[pid],
                    col_headers=[f"p={k/5:.1f}" for k in range(6)],
                    out_path=beq,
                    tile_sz=192,
                )
                blind_exports.append({"sheet": beq.name, "sha256": sha256_file(beq)})

            atomic_write_json(
                receipts_dir / "t059_gain_gif_verification_receipt_v2.json",
                {"schema": "stage-a-t059-gain-gif-verification-v2", "gifs": gif_verifications, "mp4_count": len(list(task_dir.rglob("*.mp4")))},
            )
            atomic_write_json(
                receipts_dir / "t059_gain_blind_rubric_template_v2.json",
                {
                    "schema": "stage-a-t059-gain-blind-rubric-template-v2",
                    "no_aggregate_score": True,
                    "single_rater_no_consensus_claim": True,
                    "na_policy": "N/A permitted for interaction_plausibility when absent; report scored denominators.",
                    "blinded_sequences": [{k: v for k, v in e.items() if k != "arm_tag"} for e in BLIND_KEY_T059_GAIN],
                },
            )

        summary = {
            "schema": T059_GAIN_RUNNER_V2_SCHEMA,
            "generated_at_utc": utc_now_iso(),
            "nonce": nonce,
            "status": status_final,
            "selected_option": BINDING_SELECTED_OPTION,
            "calls_this_launch": calls_this_launch,
            "cumulative_physical_calls_used": int(final_led.get("physical_calls_used", 0)),
            "max_physical_calls_ceiling": VISUAL_OPTION1_PHYSICAL_CALLS,
            "reused_pngs_verified": reused_info["verified_count"],
            "stale_uncertain_jobs_marked": stale_uncertain,
            "all_jobs_finalized": all_done,
            "repeatability_checks": repeat_checks,
            "gif_count_verified": len(gif_verifications),
            "sheet_count_exported": len(sheet_exports),
            "blind_sheet_count_exported": len(blind_exports),
            "mp4_count": len(list(task_dir.rglob("*.mp4"))),
            "gpu_phases": gpu_phases,
        }
        spath = receipts_dir / "t059_gain_visual_summary_v2.json"
        atomic_write_json(spath, summary)
        launch_ledger.finalize(
            nonce,
            status="COMPLETED" if status_final in ("COMPLETED", "PARTIAL_BATCH_LIMIT") else "ABORTED",
            decoded_calls=calls_this_launch,
            summary_sha256=sha256_file(spath),
        )
        return summary
    except Exception:
        launch_ledger.finalize(nonce, status="ABORTED", decoded_calls=calls_this_launch)
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="STC-T059-GAIN V2 Integrated Runner (Option 1: <=64 CPU / <=62 K22)")
    sub = ap.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check-config")
    p_chk.add_argument("--execution-manifest", required=True)
    p_chk.add_argument("--phase", choices=("cpu", "visual"), default="cpu")
    p_chk.add_argument("--out", default=None)

    p_cpu = sub.add_parser("run-cpu")
    p_cpu.add_argument("--task-dir", required=True)
    p_cpu.add_argument("--execution-manifest", required=True)
    p_cpu.add_argument("--nonce", required=True)
    p_cpu.add_argument("--checkpoint", required=True)
    p_cpu.add_argument("--prior-embeds-npz", required=True)
    p_cpu.add_argument("--t056-trajectories-npz", required=True)
    p_cpu.add_argument("--t058-packed-latents-npz", required=True)

    p_vis = sub.add_parser("run-visual")
    p_vis.add_argument("--task-dir", required=True)
    p_vis.add_argument("--execution-manifest", required=True)
    p_vis.add_argument("--nonce", required=True)
    p_vis.add_argument("--t058-manifest-csv", required=True)
    p_vis.add_argument("--t055b-frames-dir", required=True)
    p_vis.add_argument("--t056-frames-dir", required=True)
    p_vis.add_argument("--t058-frames-dir", required=True)
    p_vis.add_argument("--owner-decoder-authorized", action="store_true")
    p_vis.add_argument("--max-calls-this-launch", type=int, default=31)

    args = ap.parse_args(argv)
    if args.command == "check-config":
        rec = verify_t059_gain_v2_manifest(manifest_path=Path(args.execution_manifest), require_phase=args.phase)
        if args.out:
            atomic_write_json(Path(args.out), rec)
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["authorized"] else 3

    if args.command == "run-cpu":
        try:
            res = run_t059_gain_cpu_phase1(
                task_dir=Path(args.task_dir),
                manifest_path=Path(args.execution_manifest),
                nonce=str(args.nonce),
                checkpoint_path=Path(args.checkpoint),
                prior_embeds_npz=Path(args.prior_embeds_npz),
                t056_trajectories_npz=Path(args.t056_trajectories_npz),
                t058_packed_latents_npz=Path(args.t058_packed_latents_npz),
            )
            print(json.dumps(res, indent=2, sort_keys=True))
            return 0
        except T059GainError as exc:
            print(json.dumps({"authorized": False, "error": str(exc)}, indent=2))
            return 3

    if args.command == "run-visual":
        try:
            res = run_t059_gain_visual_phase2(
                task_dir=Path(args.task_dir),
                manifest_path=Path(args.execution_manifest),
                nonce=str(args.nonce),
                t058_manifest_csv=Path(args.t058_manifest_csv),
                t055b_frames_dir=Path(args.t055b_frames_dir),
                t056_frames_dir=Path(args.t056_frames_dir),
                t058_frames_dir=Path(args.t058_frames_dir),
                owner_decoder_authorized=bool(args.owner_decoder_authorized),
                max_calls_this_launch=args.max_calls_this_launch,
            )
            print(json.dumps(res, indent=2, sort_keys=True))
            return 0
        except T059GainError as exc:
            print(json.dumps({"authorized": False, "error": str(exc)}, indent=2))
            return 3

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
