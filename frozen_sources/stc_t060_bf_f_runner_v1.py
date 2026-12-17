#!/usr/bin/env python3
"""STC-T060-BF-F Runner — Full Native N30 Battement Frappe Validation (alpha=1 vs alpha=2).

Binding scientific & custody invariants:
- Single prompt: battement_frappe (seed 8599), frozen Arm A s42 u4096 (SHA d483fe17...).
- Phase 1 CPU: <= 32 physical forwards (30 alpha=2 + 1 zero-delta + 1 exact repeat), exact stored alpha=1 reuse.
- Five applicable original GAIN CPU screens (G_FINITE, G_ZERO_REPEAT, G_NORM_BOUNDED < 120.0,
  G_DIRECTIONAL_DIVERSITY rank >= 2.0 & R <= 0.90, G_NONTRIVIAL_AMPLIFICATION >= 1.35);
  G_CROSS_PROMPT_SEPARATION explicitly recorded as NOT_APPLICABLE (never fabricated as PASS).
- Phase 2 Visual (conditional on 5/5 CPU PASS): <= 57 physical K22 calls (25 new alpha=1 + 30 new alpha=2
  + 2 exact repeat probes; 6 verified reused PNGs at ord 0, 6, 12, 18, 24, 30; 0 new Arm B renders).
- Exact T058-VIS 0-4 7-axis rubric persisted verbatim in t060_bf_f_blind_rubric_template_v1.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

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
    EXPECTED_ARM_A_S42_U4096_SHA256,
    EXPECTED_PRIOR_NPZ_SHA256,
    EXPECTED_T056_CPU_NPZ_SHA256,
    GAIN_ALPHA,
    TARGET_HISTORY_CAP,
    TARGET_N_STEPS,
    T059GainError,
    atomic_write_json,
    rollout_arm_a_gain_n30,
    sha256_file,
    utc_now_iso,
)
from stc_stage_a_t059_gain_runner_v2 import T059CpuForwardLedger  # noqa: E402

T060_BF_F_RUNNER_SCHEMA = "stc-t060-bf-f-runner-v1"
T060_BF_F_MANIFEST_SCHEMA = "stc-t060-bf-f-execution-manifest-v1"
PROMPT_ID_BF = "battement_frappe"
EXPECTED_INIT_LATENTS_NPZ_SHA256 = "41be1af1aa43247c0077b2d845338bfe33463dfad47ec37e29ce301da3da2fa7"

BF_F_CPU_MAX_FORWARDS = 32
BF_F_VISUAL_MAX_PHYSICAL_CALLS = 57
BF_F_VISUAL_NEW_UNIQUE_IMAGES = 55  # 25 new alpha=1 + 30 new alpha=2
BF_F_VISUAL_REUSED_PNGS = 6  # ord 0, 6, 12, 18, 24, 30
BF_F_VISUAL_REPEAT_PROBES = 2  # alpha=1 ord 15, alpha=2 ord 15
BF_F_VISUAL_MAX_LAUNCHES = 2
BF_F_STORAGE_BUDGET_MIB = 512.0
REUSED_ORDS_ALPHA1: tuple[int, ...] = (0, 6, 12, 18, 24, 30)
ZERO_DENOM_TOL = 1e-12

# Original binding DS GAIN CPU thresholds
THRESH_NORM_LT = 120.0
THRESH_RANK_GE = 2.0
THRESH_RESULTANT_R_LE = 0.90
THRESH_AMPLIFICATION_GE = 1.35
THRESH_ZERO_REPEAT_LE = 1e-6

MANDATORY_PINNED_SCRIPTS_BF_F: tuple[str, ...] = (
    "stc_t060_bf_f_runner_v1.py",
    "stc_t060_bf_f_supervisor_v1.py",
    "stc_stage_a_t059_gain_core_v1.py",
    "stc_stage_a_t059_gain_runner_v2.py",
    "stc_stage_a_t058_vis_core_v1.py",
    "stc_stage_a_t058_vis_runner_v2.py",
    "stc_stage_a_t058_vis_external_supervisor_v2.py",
    "stc_stage_a_t032_v3_ladder_core_v1.py",
    "stc_stage_a_t044_unified_trainer_core_v2_2.py",
    "stc_stage_a_t055_frozen_visual_runner_v1.py",
)

# Exact T058-VIS 0-4 7-axis scoring rubric (verbatim)
T058_SCORING_AXES_VERBATIM: tuple[dict[str, Any], ...] = (
    {
        "axis_id": "motion_activity",
        "description": "Genuine visual motion/change across native states (0=static/frozen, 4=clear continuous activity).",
        "scale": [0, 4],
    },
    {
        "axis_id": "action_coherence",
        "description": "Temporal coherence of subject action/pose progression across frames (0=incoherent/random, 4=coherent).",
        "scale": [0, 4],
    },
    {
        "axis_id": "event_continuity",
        "description": "Smooth chronological event progression without teleportation or reset loops (0=broken, 4=continuous).",
        "scale": [0, 4],
    },
    {
        "axis_id": "interaction_plausibility",
        "description": "Physical/semantic plausibility of subject-environment interaction (0=implausible/nonsense, 4=plausible).",
        "scale": [0, 4],
    },
    {
        "axis_id": "relevant_property_retention",
        "description": "Retention of prompt-relevant attributes/style/composition, distinct from mere static identity (0=lost, 4=retained).",
        "scale": [0, 4],
    },
    {
        "axis_id": "artifacts_severity",
        "description": "Visual artifact severity (0=severe collapse/tiling/color blowup/spurious text, 4=clean/artifact-free).",
        "scale": [0, 4],
    },
    {
        "axis_id": "frame_to_frame_discontinuities",
        "description": "Absence of abrupt frame-to-frame visual jumps/flicker between adjacent native states (0=severe jumps, 4=smooth).",
        "scale": [0, 4],
    },
)

BLIND_KEY_BF_F: tuple[dict[str, Any], ...] = (
    {"blind_code": "BF_SEQ_01", "prompt_id": PROMPT_ID_BF, "arm_tag": "arm_a_alpha2", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
    {"blind_code": "BF_SEQ_02", "prompt_id": PROMPT_ID_BF, "arm_tag": "static_anchor", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
    {"blind_code": "BF_SEQ_03", "prompt_id": PROMPT_ID_BF, "arm_tag": "arm_a_alpha1", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
)


class T060BfFError(T059GainError):
    """Fail-closed domain error for STC-T060-BF-F."""


def verify_t060_bf_f_manifest(
    *,
    manifest_path: Path,
    require_phase: str = "cpu",
    verify_script_hashes: bool = True,
) -> dict[str, Any]:
    """Fail-closed BF-F manifest verification (never imports torch)."""
    manifest_path = Path(manifest_path).resolve()
    out: dict[str, Any] = {
        "schema": T060_BF_F_RUNNER_SCHEMA,
        "command": "check-config",
        "require_phase": require_phase,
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

    if mf.get("schema") != T060_BF_F_MANIFEST_SCHEMA:
        out["error"] = f"INVALID_SCHEMA:{mf.get('schema')}"
        return out
    if str(mf.get("prompt_id", "")) != PROMPT_ID_BF:
        out["error"] = f"INVALID_PROMPT_ID:{mf.get('prompt_id')}"
        return out
    if int(mf.get("cpu_max_forwards_ceiling", 999)) != BF_F_CPU_MAX_FORWARDS:
        out["error"] = "INVALID_CPU_FORWARD_CAP"
        return out
    if int(mf.get("visual_max_physical_k22_calls", 999)) != BF_F_VISUAL_MAX_PHYSICAL_CALLS:
        out["error"] = "INVALID_K22_CALL_CAP"
        return out
    if int(mf.get("visual_new_unique_images_cap", 999)) != BF_F_VISUAL_NEW_UNIQUE_IMAGES:
        out["error"] = "INVALID_NEW_UNIQUE_IMAGES_CAP"
        return out
    if int(mf.get("visual_reused_verified_pngs", 999)) != BF_F_VISUAL_REUSED_PNGS:
        out["error"] = "INVALID_REUSED_PNG_COUNT"
        return out
    if int(mf.get("arm_b_new_k22_calls_cap", -1)) != 0:
        out["error"] = "ARM_B_NEW_RENDERS_FORBIDDEN"
        return out
    if str(mf.get("g_cross_prompt_separation_policy", "")) != "NOT_APPLICABLE":
        out["error"] = "INVALID_CROSS_PROMPT_POLICY"
        return out

    for seal in ("heldout50_sealed", "reserve23_sealed", "excluded13_sealed", "s3p_dev8_test8_sealed", "p01_excluded", "qa_gate_b_remains_closed"):
        if not bool(mf.get(seal, False)):
            out["error"] = f"GOVERNANCE_SEAL_VIOLATION:{seal}"
            return out

    if str(mf.get("arm_a_s42_u4096_checkpoint_sha256", "")) != EXPECTED_ARM_A_S42_U4096_SHA256:
        out["error"] = "CHECKPOINT_SHA_MISMATCH"
        return out
    if str(mf.get("prior_npz_sha256", "")) != EXPECTED_PRIOR_NPZ_SHA256:
        out["error"] = "PRIOR_NPZ_SHA_MISMATCH"
        return out
    if str(mf.get("t056_cpu_npz_sha256", "")) != EXPECTED_T056_CPU_NPZ_SHA256:
        out["error"] = "T056_CPU_NPZ_SHA_MISMATCH"
        return out
    if str(mf.get("init_latents_npz_sha256", "")) != EXPECTED_INIT_LATENTS_NPZ_SHA256:
        out["error"] = "INIT_LATENTS_NPZ_SHA_MISMATCH"
        return out

    if verify_script_hashes:
        pinned = mf.get("pinned_script_sha256s")
        if not isinstance(pinned, Mapping):
            out["error"] = "MISSING_PINNED_SCRIPTS"
            return out
        for sname in MANDATORY_PINNED_SCRIPTS_BF_F:
            sp = SCRIPT_DIR / sname
            if sname not in pinned or not sp.is_file() or sha256_file(sp) != str(pinned[sname]):
                out["error"] = f"SCRIPT_SHA_MISMATCH:{sname}"
                return out

    if require_phase in ("cpu", "both") and not bool(mf.get("cpu_execution_released", False)):
        out["error"] = "CPU_EXECUTION_NOT_RELEASED"
        return out
    if require_phase in ("visual", "both") and not bool(mf.get("visual_execution_released", False)):
        out["error"] = "VISUAL_EXECUTION_NOT_RELEASED"
        return out

    signoff = str(mf.get("owner_signoff_id", "")).strip()
    if not signoff or signoff.upper().startswith("PENDING"):
        out["error"] = "OWNER_SIGNOFF_PENDING_OR_EMPTY"
        return out

    out["authorized"] = True
    out["owner_signoff_id"] = signoff
    return out


def _step_gram_rank_and_r(deltas: np.ndarray) -> tuple[float | None, float | None, int]:
    x = np.asarray(deltas, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1)
    valid = norms > ZERO_DENOM_TOL
    n_valid = int(np.sum(valid))
    if n_valid < 2:
        return None, None, n_valid
    u = x[valid] / norms[valid, None]
    gram = (u @ u.T) / float(n_valid)
    eigs = np.linalg.eigvalsh(gram)
    pos = eigs[eigs > 1e-15]
    if pos.size == 0:
        return None, None, n_valid
    p = pos / float(np.sum(pos))
    eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    res_r = float(np.linalg.norm(np.mean(u, axis=0)))
    return eff_rank, res_r, n_valid


def verify_6_reused_bf_pngs(
    *,
    manifest_path: Path,
    t055b_frames_dir: Path,
    t056_frames_dir: Path,
    verify_expected_hashes: bool = True,
) -> dict[str, Any]:
    """Verify all 6 reused battement_frappe 768x768 RGB PNGs on disk (ord 0, 6, 12, 18, 24, 30)."""
    mf = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    expected = mf.get("reused_6_png_sha256s", {})
    mapping: dict[int, Path] = {
        0: Path(t055b_frames_dir) / "battement_frappe_s8599_anchor_z0_p00.png",
        6: Path(t056_frames_dir) / "battement_frappe_s8599_arm_a_s42_n30_p02.png",
        12: Path(t056_frames_dir) / "battement_frappe_s8599_arm_a_s42_n30_p04.png",
        18: Path(t056_frames_dir) / "battement_frappe_s8599_arm_a_s42_n30_p06.png",
        24: Path(t056_frames_dir) / "battement_frappe_s8599_arm_a_s42_n30_p08.png",
        30: Path(t056_frames_dir) / "battement_frappe_s8599_arm_a_s42_n30_p10.png",
    }
    verified: dict[int, dict[str, Any]] = {}
    for ord_i, p in sorted(mapping.items()):
        if not p.is_file():
            raise T060BfFError(f"MISSING_REUSED_PNG:ord={ord_i}:{p.name}")
        verify_png_valid_768(p)
        actual_sha = sha256_file(p)
        key = f"ord_{ord_i:02d}"
        if verify_expected_hashes and key in expected:
            exp_sha = str(expected[key]["sha256"])
            if actual_sha != exp_sha:
                raise T060BfFError(f"REUSED_PNG_SHA_MISMATCH:ord={ord_i}:{actual_sha}!={exp_sha}")
        verified[ord_i] = {"path": str(p), "filename": p.name, "sha256": actual_sha}
    return {"verified_count": len(verified), "slots": verified}


def run_bf_f_cpu_phase(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    checkpoint_path: Path,
    prior_npz_path: Path,
    t056_cpu_npz_path: Path,
    verify_script_hashes: bool = True,
    rollout_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Phase 1 CPU diagnostics for battement_frappe N30 (<= 32 forwards, 5 applicable gates + 1 NOT_APPLICABLE)."""
    task_dir = Path(task_dir).resolve()
    chk = verify_t060_bf_f_manifest(
        manifest_path=manifest_path,
        require_phase="cpu",
        verify_script_hashes=verify_script_hashes,
    )
    if not chk["authorized"]:
        raise T060BfFError(f"UNAUTHORIZED_BF_F_CPU:{chk.get('error')}")

    ledger = T059CpuForwardLedger(
        task_dir / "receipts/t060_bf_f_cpu_forward_ledger_v1.json",
        max_forwards=BF_F_CPU_MAX_FORWARDS,
    )

    if rollout_fn is None:
        if sha256_file(checkpoint_path) != EXPECTED_ARM_A_S42_U4096_SHA256:
            raise T060BfFError("RUNTIME_CHECKPOINT_SHA_MISMATCH")
        if sha256_file(prior_npz_path) != EXPECTED_PRIOR_NPZ_SHA256:
            raise T060BfFError("RUNTIME_PRIOR_NPZ_SHA_MISMATCH")
        if sha256_file(t056_cpu_npz_path) != EXPECTED_T056_CPU_NPZ_SHA256:
            raise T060BfFError("RUNTIME_T056_CPU_NPZ_SHA_MISMATCH")

        prior_npz = np.load(prior_npz_path, allow_pickle=False)
        t056_npz = np.load(t056_cpu_npz_path, allow_pickle=False)
        traj_a1 = np.asarray(t056_npz["traj_battement_frappe_arm_a_internal_n30"], dtype=np.float32)
        z0 = np.asarray(prior_npz["unclip_emb_battement_frappe"], dtype=np.float32).reshape(-1)
        th = np.asarray(prior_npz["text_hidden_battement_frappe"], dtype=np.float32)
        if th.ndim == 3:
            th = th[0]
        assert traj_a1.shape == (TARGET_N_STEPS + 1, 1280)

        import torch
        import stc_stage_a_t032_v3_ladder_core_v1 as t032
        import stc_stage_a_t044_unified_trainer_core_v2_2 as t044

        torch.set_num_threads(min(8, max(1, (torch.get_num_threads() or 4))))
        model = t032.build_v3_ladder_model("v3c", d_model=256)
        st = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(st, strict=True)
        model.eval()

        anc_t = torch.from_numpy(z0.reshape(1, 1280)).to(dtype=torch.float32)
        th_t = torch.from_numpy(th.reshape(1, 77, 1280)).to(dtype=torch.float32)
        tm_t = torch.ones((1, 77), dtype=torch.bool)

        # Reserve 30 forwards for alpha=2.0 causal feedback rollout
        ledger.reserve_forwards(TARGET_N_STEPS, tag="bf_f_alpha2_n30", nonce=nonce)
        res_a2 = rollout_arm_a_gain_n30(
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
        traj_a2 = np.asarray(res_a2["trajectory"], dtype=np.float32)
        raw_d0 = np.asarray(res_a2["raw_deltas"][0], dtype=np.float32)

        # Reserve 1 forward for genuine zero-horizon control (p_src == p_dst)
        ledger.reserve_forwards(1, tag="bf_f_zero_delta_ctrl", nonce=nonce)
        c0 = list(t032.schedule_coords_5tuple(TARGET_N_STEPS + 1, 0, 0))
        with torch.no_grad():
            z_out = model(
                anchor_latent=anc_t,
                current_latent=anc_t,
                history_latents=anc_t.unsqueeze(1),
                history_progress=torch.zeros((1, 1), dtype=torch.float32),
                history_valid_mask=torch.ones((1, 1), dtype=torch.bool),
                text_hidden_states=th_t,
                text_valid_mask=tm_t,
                transition=torch.tensor([c0], dtype=torch.float32),
                mode="local",
            )["delta_local"]
        zero_delta_norm = float(torch.max(torch.abs(GAIN_ALPHA * z_out)).item())

        # Reserve 1 forward for exact repeat determinism probe on step 0 -> 1
        ledger.reserve_forwards(1, tag="bf_f_exact_repeat_probe", nonce=nonce)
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
        repeat_max_abs_diff = float(np.max(np.abs(r_out[0] - raw_d0)))
    else:
        # Mockable path for unit tests (still enforces exact 32-forward ledger!)
        ledger.reserve_forwards(TARGET_N_STEPS, tag="bf_f_alpha2_n30", nonce=nonce)
        ledger.reserve_forwards(1, tag="bf_f_zero_delta_ctrl", nonce=nonce)
        ledger.reserve_forwards(1, tag="bf_f_exact_repeat_probe", nonce=nonce)
        mres = rollout_fn(nonce=nonce)
        traj_a1 = np.asarray(mres["traj_alpha1"], dtype=np.float32)
        traj_a2 = np.asarray(mres["traj_alpha2"], dtype=np.float32)
        raw_d0 = np.asarray(mres["raw_delta_0"], dtype=np.float32)
        zero_delta_norm = float(mres["zero_delta_norm"])
        repeat_max_abs_diff = float(mres["repeat_max_abs_diff"])

    # Compute exact first-step raw delta parity vs stored alpha=1 without extra forward
    stored_d0 = traj_a1[1].astype(np.float64) - traj_a1[0].astype(np.float64)
    first_step_raw_delta_l2 = float(np.linalg.norm(raw_d0.astype(np.float64) - stored_d0))

    # Metrics for alpha=1 and alpha=2
    a1_deltas = np.diff(traj_a1.astype(np.float64), axis=0)
    a2_deltas = np.diff(traj_a2.astype(np.float64), axis=0)
    a1_net_disp = float(np.linalg.norm(traj_a1[-1].astype(np.float64) - traj_a1[0].astype(np.float64)))
    a2_net_disp = float(np.linalg.norm(traj_a2[-1].astype(np.float64) - traj_a2[0].astype(np.float64)))
    amp_ratio = (a2_net_disp / a1_net_disp) if a1_net_disp > ZERO_DENOM_TOL else None
    a1_max_norm = float(np.max(np.linalg.norm(traj_a1.astype(np.float64), axis=-1)))
    a2_max_norm = float(np.max(np.linalg.norm(traj_a2.astype(np.float64), axis=-1)))
    a1_rank, a1_r, a1_nv = _step_gram_rank_and_r(a1_deltas)
    a2_rank, a2_r, a2_nv = _step_gram_rank_and_r(a2_deltas)
    all_finite = bool(np.all(np.isfinite(traj_a1)) and np.all(np.isfinite(traj_a2)) and np.all(np.isfinite(raw_d0)))

    # 5 Applicable Original GAIN CPU Gates + 1 Explicit NOT_APPLICABLE
    g_finite = all_finite
    g_zero_repeat = (zero_delta_norm <= THRESH_ZERO_REPEAT_LE) and (repeat_max_abs_diff <= THRESH_ZERO_REPEAT_LE)
    g_norm_bounded = a2_max_norm < THRESH_NORM_LT
    g_dir_div = (a2_rank is not None and a2_r is not None and a2_rank >= THRESH_RANK_GE and a2_r <= THRESH_RESULTANT_R_LE)
    g_amp = (amp_ratio is not None and amp_ratio >= THRESH_AMPLIFICATION_GE)

    gates = {
        "G_FINITE": {"status": "PASS" if g_finite else "FAIL", "passed": g_finite},
        "G_ZERO_REPEAT": {
            "status": "PASS" if g_zero_repeat else "FAIL",
            "passed": g_zero_repeat,
            "zero_delta_norm": round(zero_delta_norm, 9),
            "repeat_max_abs_diff": round(repeat_max_abs_diff, 9),
            "threshold_le": THRESH_ZERO_REPEAT_LE,
        },
        "G_NORM_BOUNDED": {
            "status": "PASS" if g_norm_bounded else "FAIL",
            "passed": g_norm_bounded,
            "alpha2_max_state_norm": round(a2_max_norm, 6),
            "threshold_lt": THRESH_NORM_LT,
        },
        "G_DIRECTIONAL_DIVERSITY": {
            "status": "PASS" if g_dir_div else "FAIL",
            "passed": g_dir_div,
            "alpha2_step_gram_rank": round(a2_rank, 6) if a2_rank is not None else None,
            "alpha2_step_resultant_r": round(a2_r, 6) if a2_r is not None else None,
            "threshold_rank_ge": THRESH_RANK_GE,
            "threshold_r_le": THRESH_RESULTANT_R_LE,
        },
        "G_NONTRIVIAL_AMPLIFICATION": {
            "status": "PASS" if g_amp else "FAIL",
            "passed": g_amp,
            "net_disp_ratio_alpha2_over_alpha1": round(amp_ratio, 6) if amp_ratio is not None else None,
            "threshold_ge": THRESH_AMPLIFICATION_GE,
        },
        "G_CROSS_PROMPT_SEPARATION": {
            "status": "NOT_APPLICABLE",
            "passed": None,
            "reason": "single_prompt_battement_frappe_only",
        },
    }
    applicable_pass_count = sum(1 for k, v in gates.items() if k != "G_CROSS_PROMPT_SEPARATION" and v["passed"] is True)
    phase2_go = applicable_pass_count == 5

    # Save packed latents NPZ
    arrays_dir = task_dir / "arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    packed_npz_path = arrays_dir / "t060_bf_f_latents_packed_v1.npz"
    np.savez(
        packed_npz_path,
        traj_battement_frappe_alpha1=traj_a1,
        traj_battement_frappe_alpha2=traj_a2,
    )
    packed_npz_sha = sha256_file(packed_npz_path)

    # Build hash-bound 57-call visual render plan (25 new alpha=1 + 30 new alpha=2 + 2 repeat probes)
    render_slots: list[dict[str, Any]] = []
    for ord_i in range(1, TARGET_N_STEPS + 1):
        if ord_i in REUSED_ORDS_ALPHA1:
            continue
        render_slots.append({"slot_id": f"bf_a1_ord{ord_i:02d}", "arm": "arm_a_alpha1", "ord": ord_i, "is_repeat_probe": False})
    for ord_i in range(1, TARGET_N_STEPS + 1):
        render_slots.append({"slot_id": f"bf_a2_ord{ord_i:02d}", "arm": "arm_a_alpha2", "ord": ord_i, "is_repeat_probe": False})
    render_slots.append({"slot_id": "bf_a1_ord15_repeat", "arm": "arm_a_alpha1", "ord": 15, "is_repeat_probe": True, "repeat_of": "bf_a1_ord15"})
    render_slots.append({"slot_id": "bf_a2_ord15_repeat", "arm": "arm_a_alpha2", "ord": 15, "is_repeat_probe": True, "repeat_of": "bf_a2_ord15"})
    assert len(render_slots) == BF_F_VISUAL_MAX_PHYSICAL_CALLS

    plan_path = task_dir / "receipts/t060_bf_f_visual_render_plan_v1.json"
    plan = {
        "schema": "stc-t060-bf-f-visual-render-plan-v1",
        "generated_at_utc": utc_now_iso(),
        "prompt_id": PROMPT_ID_BF,
        "packed_latents_npz_sha256": packed_npz_sha,
        "total_physical_k22_calls": len(render_slots),
        "new_unique_images": BF_F_VISUAL_NEW_UNIQUE_IMAGES,
        "repeat_probes": BF_F_VISUAL_REPEAT_PROBES,
        "reused_verified_pngs": BF_F_VISUAL_REUSED_PNGS,
        "slots": render_slots,
    }
    atomic_write_json(plan_path, plan)

    diag = {
        "schema": T060_BF_F_RUNNER_SCHEMA,
        "phase": "cpu",
        "generated_at_utc": utc_now_iso(),
        "nonce": nonce,
        "prompt_id": PROMPT_ID_BF,
        "full_real_alpha1_replay_performed": False,
        "physical_forwards_used": int(ledger.read_snapshot()["physical_forwards_used"]),
        "max_forwards_ceiling": BF_F_CPU_MAX_FORWARDS,
        "first_step_raw_delta_l2_vs_stored_alpha1": round(first_step_raw_delta_l2, 8),
        "metrics": {
            "alpha1_net_disp_l2": round(a1_net_disp, 6),
            "alpha2_net_disp_l2": round(a2_net_disp, 6),
            "alpha1_max_state_norm": round(a1_max_norm, 6),
            "alpha2_max_state_norm": round(a2_max_norm, 6),
            "alpha1_step_gram_rank": round(a1_rank, 6) if a1_rank is not None else None,
            "alpha1_step_resultant_r": round(a1_r, 6) if a1_r is not None else None,
            "alpha2_step_gram_rank": round(a2_rank, 6) if a2_rank is not None else None,
            "alpha2_step_resultant_r": round(a2_r, 6) if a2_r is not None else None,
            "net_disp_ratio_alpha2_over_alpha1": round(amp_ratio, 6) if amp_ratio is not None else None,
        },
        "gates": gates,
        "applicable_gates_passed": applicable_pass_count,
        "applicable_gates_total": 5,
        "phase2_visual_go": phase2_go,
        "packed_latents_npz_sha256": packed_npz_sha,
        "render_plan_sha256": sha256_file(plan_path),
    }
    atomic_write_json(task_dir / "receipts/t060_bf_f_cpu_diagnostics_v1.json", diag)
    return diag


def _make_contact_sheet(paths: Sequence[Path], labels: Sequence[str], out_path: Path, cols: int = 6, tile: int = 256) -> None:
    n = len(paths)
    rows = max(1, math.ceil(n / cols))
    hdr = 22
    canvas = Image.new("RGB", (cols * tile, rows * (tile + hdr)), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for idx, (p, lbl) in enumerate(zip(paths, labels)):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile, r * (tile + hdr)
        with Image.open(p) as im:
            im_r = im.convert("RGB").resize((tile, tile), Image.Resampling.BILINEAR)
        canvas.paste(im_r, (x0, y0 + hdr))
        draw.text((x0 + 6, y0 + 4), str(lbl), fill=(235, 235, 240))
    _atomic_save_png(canvas, out_path)


def run_bf_f_visual_phase(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    t055b_frames_dir: Path,
    t056_frames_dir: Path,
    prior_npz_path: Path | None = None,
    init_latents_npz_path: Path | None = None,
    max_calls_this_launch: int = 29,
    verify_script_hashes: bool = True,
    verify_reused_hashes: bool = True,
    pipeline_factory: Callable[[], Callable[[np.ndarray, int], Image.Image]] | None = None,
) -> dict[str, Any]:
    """Phase 2 Visual decoding for battement_frappe N30 (<= 57 K22 calls, 2 launches 29+28, exact T058 0-4 rubric)."""
    task_dir = Path(task_dir).resolve()
    chk = verify_t060_bf_f_manifest(
        manifest_path=manifest_path,
        require_phase="visual",
        verify_script_hashes=verify_script_hashes,
    )
    if not chk["authorized"]:
        raise T060BfFError(f"UNAUTHORIZED_BF_F_VISUAL:{chk.get('error')}")

    diag_path = task_dir / "receipts/t060_bf_f_cpu_diagnostics_v1.json"
    plan_path = task_dir / "receipts/t060_bf_f_visual_render_plan_v1.json"
    packed_path = task_dir / "arrays/t060_bf_f_latents_packed_v1.npz"
    if not (diag_path.is_file() and plan_path.is_file() and packed_path.is_file()):
        raise T060BfFError("MISSING_PHASE1_CPU_ARTIFACTS")

    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    if not bool(diag.get("phase2_visual_go", False)):
        raise T060BfFError("PHASE1_CPU_GATE_FAILED_VISUAL_BLOCKED")
    if sha256_file(plan_path) != str(diag.get("render_plan_sha256", "")):
        raise T060BfFError("RENDER_PLAN_SHA_MISMATCH")
    if sha256_file(packed_path) != str(diag.get("packed_latents_npz_sha256", "")):
        raise T060BfFError("PACKED_LATENTS_SHA_MISMATCH")

    reused_info = verify_6_reused_bf_pngs(
        manifest_path=manifest_path,
        t055b_frames_dir=t055b_frames_dir,
        t056_frames_dir=t056_frames_dir,
        verify_expected_hashes=verify_reused_hashes,
    )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    packed = np.load(packed_path, allow_pickle=False)
    traj_a1 = np.asarray(packed["traj_battement_frappe_alpha1"], dtype=np.float32)
    traj_a2 = np.asarray(packed["traj_battement_frappe_alpha2"], dtype=np.float32)

    frames_dir = task_dir / "frames/battement_frappe"
    repeats_dir = task_dir / "repeats"
    frames_dir.mkdir(parents=True, exist_ok=True)
    repeats_dir.mkdir(parents=True, exist_ok=True)

    ledger = CumulativeCallLedger(
        task_dir / "receipts/t060_bf_f_k22_call_ledger_v1.json",
        max_calls=BF_F_VISUAL_MAX_PHYSICAL_CALLS,
    )
    ledger.mark_stale_in_progress_uncertain(nonce=nonce)

    if pipeline_factory is not None:
        decode_fn = pipeline_factory()
    else:
        import torch
        from stc_stage_a_t055_frozen_visual_runner_v1 import _load_real_k22_decoder_only
        import stc_track_b_t051_core_v1 as t051_core

        if not torch.cuda.is_available():
            raise T060BfFError("CUDA_UNAVAILABLE_FOR_K22_DECODE")
        if prior_npz_path is None or init_latents_npz_path is None:
            raise T060BfFError("MISSING_PRIOR_OR_INIT_LATENTS_NPZ")
        dev = torch.device("cuda:0")
        pnpz = np.load(prior_npz_path, allow_pickle=False)
        lnpz = np.load(init_latents_npz_path, allow_pickle=False)
        neg_emb = torch.from_numpy(np.asarray(pnpz["negative_image_embeds"], dtype=np.float16)).to(dev)
        init_lat = torch.from_numpy(np.asarray(lnpz["init_battement_frappe_s8599"], dtype=np.float16)).to(dev)
        pipe = _load_real_k22_decoder_only(
            hf_cache_dir=t051_core.default_hf_transformers_cache_dir(),
            device=dev,
        )

        def _live_decode(emb_1280: np.ndarray, _ord: int) -> Image.Image:
            emb_t = torch.from_numpy(np.asarray(emb_1280, dtype=np.float16).reshape(1, 1280)).to(dev)
            gen = torch.Generator(device="cuda").manual_seed(int(DECODER_SEED_MAIN))
            with torch.no_grad():
                out = pipe(
                    image_embeds=emb_t,
                    negative_image_embeds=neg_emb,
                    latents=init_lat.clone(),
                    height=DECODER_HEIGHT,
                    width=DECODER_WIDTH,
                    num_inference_steps=DECODER_NUM_INFERENCE_STEPS,
                    guidance_scale=DECODER_GUIDANCE_SCALE,
                    generator=gen,
                )
            return out.images[0].convert("RGB")

        decode_fn = _live_decode

    # Execute pending slots up to max_calls_this_launch
    calls_this_launch = 0
    for slot in plan["slots"]:
        sid = str(slot["slot_id"])
        is_rep = bool(slot["is_repeat_probe"])
        out_png = (repeats_dir / f"{sid}.png") if is_rep else (frames_dir / f"{sid}.png")
        if out_png.is_file():
            continue
        if calls_this_launch >= int(max_calls_this_launch):
            break
        ledger.reserve_call(job_id=sid, nonce=nonce, is_repeat=is_rep)
        emb = traj_a1[int(slot["ord"])] if slot["arm"] == "arm_a_alpha1" else traj_a2[int(slot["ord"])]
        img = decode_fn(emb, int(slot["ord"]))
        _atomic_save_png(img, out_png)
        verify_png_valid_768(out_png)
        ledger.finalize_call(job_id=sid, status="COMPLETED", png_sha256=sha256_file(out_png))
        calls_this_launch += 1

    # Check if all 57 slots are complete
    pending = [
        s["slot_id"]
        for s in plan["slots"]
        if not ((repeats_dir / f"{s['slot_id']}.png") if s["is_repeat_probe"] else (frames_dir / f"{s['slot_id']}.png")).is_file()
    ]
    completed_all = len(pending) == 0

    gifs_info: dict[str, Any] = {}
    repeat_checks: list[dict[str, Any]] = []
    sheets_written: list[str] = []
    rubric_path = task_dir / "receipts/t060_bf_f_blind_rubric_template_v1.json"

    if completed_all:
        # Repeat probe exactness checks
        for s in plan["slots"]:
            if not s["is_repeat_probe"]:
                continue
            p_orig = frames_dir / f"{s['repeat_of']}.png"
            p_rep = repeats_dir / f"{s['slot_id']}.png"
            arr_o = np.asarray(Image.open(p_orig).convert("RGB"), dtype=np.int16)
            arr_r = np.asarray(Image.open(p_rep).convert("RGB"), dtype=np.int16)
            repeat_checks.append(
                {
                    "slot_id": s["slot_id"],
                    "repeat_of": s["repeat_of"],
                    "max_abs_pixel_diff": int(np.max(np.abs(arr_o - arr_r))),
                }
            )

        # Resolve full 31-frame sequences for static_anchor, arm_a_alpha1, arm_a_alpha2
        p_anc = Path(reused_info["slots"][0]["path"])
        seq_static = [p_anc] * (TARGET_N_STEPS + 1)
        seq_a1 = [
            Path(reused_info["slots"][o]["path"]) if o in REUSED_ORDS_ALPHA1 else (frames_dir / f"bf_a1_ord{o:02d}.png")
            for o in range(TARGET_N_STEPS + 1)
        ]
        seq_a2 = [p_anc] + [frames_dir / f"bf_a2_ord{o:02d}.png" for o in range(1, TARGET_N_STEPS + 1)]
        arm_seqs = {"static_anchor": seq_static, "arm_a_alpha1": seq_a1, "arm_a_alpha2": seq_a2}

        gifs_dir = task_dir / "gifs"
        sheets_dir = task_dir / "sheets"
        blind_dir = task_dir / "blinded"
        gifs_dir.mkdir(parents=True, exist_ok=True)
        sheets_dir.mkdir(parents=True, exist_ok=True)
        blind_dir.mkdir(parents=True, exist_ok=True)

        def _load_pil_seq(paths: Sequence[Path]) -> list[Image.Image]:
            imgs: list[Image.Image] = []
            for p in paths:
                with Image.open(p) as im:
                    imgs.append(im.convert("RGB").copy())
            return imgs

        # 3 native 31-frame verified GIFs (3100 ms, 0 MP4s)
        for arm_tag, paths in arm_seqs.items():
            gpath = gifs_dir / f"bf_f_{arm_tag}_n30.gif"
            gmeta = save_verified_indexed_gif(
                _load_pil_seq(paths),
                gpath,
                duration_ms=int(GIF_FRAME_DURATION_MS["n30"]),
                expected_frame_count=TARGET_N_STEPS + 1,
            )
            gifs_info[arm_tag] = gmeta

        # Unblinded sheets (6 key milestones ord 0, 6, 12, 18, 24, 30)
        key_ords = list(REUSED_ORDS_ALPHA1)
        _make_contact_sheet(
            [seq_a1[o] for o in key_ords] + [seq_a2[o] for o in key_ords],
            [f"a1_o{o:02d}" for o in key_ords] + [f"a2_o{o:02d}" for o in key_ords],
            sheets_dir / "bf_f_unblinded_alpha1_vs_alpha2_milestones.png",
            cols=6,
        )
        sheets_written.append("bf_f_unblinded_alpha1_vs_alpha2_milestones.png")

        # Strictly blinded sheets & GIF copies for BF_SEQ_01..03
        for item in BLIND_KEY_BF_F:
            bcode = item["blind_code"]
            seq = arm_seqs[item["arm_tag"]]
            _make_contact_sheet(
                [seq[o] for o in key_ords],
                [f"{bcode}_f{o:02d}" for o in key_ords],
                blind_dir / f"{bcode}_sheet.png",
                cols=6,
            )
            save_verified_indexed_gif(
                _load_pil_seq(seq),
                blind_dir / f"{bcode}.gif",
                duration_ms=int(GIF_FRAME_DURATION_MS["n30"]),
                expected_frame_count=TARGET_N_STEPS + 1,
            )
            sheets_written.append(f"blinded/{bcode}_sheet.png")

        # Strictly separate optional Arm B sparse matched-progress diagnostic sheet (0 new K22 calls)
        arm_b_paths = [p_anc] + [
            Path(t056_frames_dir) / f"battement_frappe_s8599_arm_b_s42_n30_p{p:02d}.png"
            for p in (2, 4, 6, 8, 10)
        ]
        if all(p.is_file() for p in arm_b_paths):
            _make_contact_sheet(
                arm_b_paths,
                [f"armB_sparse_o{o:02d}" for o in key_ords],
                sheets_dir / "bf_f_separate_arm_b_sparse_diagnostic.png",
                cols=6,
            )
            sheets_written.append("bf_f_separate_arm_b_sparse_diagnostic.png")

        # Persist exact T058-VIS 0-4 7-axis blind rubric template
        rubric = {
            "schema": "stc-t060-bf-f-blind-rubric-template-v1",
            "generated_at_utc": utc_now_iso(),
            "prompt_id": PROMPT_ID_BF,
            "rubric_parity_source": "stage-a-t058-vis-blind-rubric-template-v2",
            "no_aggregate_score": True,
            "single_rater_no_consensus_claim": True,
            "retain_all_failures_and_blocked_in_denominator": True,
            "na_policy": "N/A permitted for interaction_plausibility when a prompt/sequence presents no interaction opportunity; report scored denominator per axis.",
            "separate_temporal_playback_evaluation_required": True,
            "blinded_sequences": [
                {
                    "blind_code": item["blind_code"],
                    "prompt_id": item["prompt_id"],
                    "horizon": item["horizon"],
                    "fps": item["fps"],
                    "native_frame_count": item["native_frame_count"],
                    "interpolated_frames": 0,
                }
                for item in BLIND_KEY_BF_F
            ],
            "scoring_axes": list(T058_SCORING_AXES_VERBATIM),
        }
        atomic_write_json(rubric_path, rubric)
        atomic_write_json(task_dir / "receipts/t060_bf_f_blind_key_sealed_v1.json", {"blind_key": list(BLIND_KEY_BF_F)})

    snap = ledger.read_snapshot()
    summary = {
        "schema": T060_BF_F_RUNNER_SCHEMA,
        "phase": "visual",
        "generated_at_utc": utc_now_iso(),
        "nonce": nonce,
        "calls_this_launch": calls_this_launch,
        "cumulative_physical_k22_calls": int(snap["physical_calls_used"]),
        "max_physical_k22_calls": BF_F_VISUAL_MAX_PHYSICAL_CALLS,
        "reused_pngs_verified": reused_info["verified_count"],
        "pending_slots": len(pending),
        "completed_all": completed_all,
        "arm_b_new_k22_calls": 0,
        "mp4_files_generated": 0,
        "gifs": gifs_info,
        "repeat_checks": repeat_checks,
        "sheets_written": sheets_written,
        "rubric_template_written": rubric_path.is_file(),
    }
    atomic_write_json(task_dir / "receipts/t060_bf_f_visual_summary_v1.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="STC-T060-BF-F Runner (Battement Frappe N30)")
    sub = ap.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check-config")
    p_chk.add_argument("--execution-manifest", required=True)
    p_chk.add_argument("--require-phase", choices=("cpu", "visual", "both"), default="both")
    p_chk.add_argument("--out", default=None)

    p_cpu = sub.add_parser("run-cpu")
    p_cpu.add_argument("--task-dir", required=True)
    p_cpu.add_argument("--execution-manifest", required=True)
    p_cpu.add_argument("--nonce", required=True)
    p_cpu.add_argument("--checkpoint", required=True)
    p_cpu.add_argument("--prior-npz", required=True)
    p_cpu.add_argument("--t056-cpu-npz", required=True)

    p_vis = sub.add_parser("run-visual")
    p_vis.add_argument("--task-dir", required=True)
    p_vis.add_argument("--execution-manifest", required=True)
    p_vis.add_argument("--nonce", required=True)
    p_vis.add_argument("--t055b-frames-dir", required=True)
    p_vis.add_argument("--t056-frames-dir", required=True)
    p_vis.add_argument("--prior-npz", required=True)
    p_vis.add_argument("--init-latents-npz", required=True)
    p_vis.add_argument("--max-calls-this-launch", type=int, default=29)

    args = ap.parse_args(argv)
    if args.command == "check-config":
        rec = verify_t060_bf_f_manifest(manifest_path=Path(args.execution_manifest), require_phase=str(args.require_phase))
        if args.out:
            atomic_write_json(Path(args.out), rec)
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["authorized"] else 3

    if args.command == "run-cpu":
        try:
            rec = run_bf_f_cpu_phase(
                task_dir=Path(args.task_dir),
                manifest_path=Path(args.execution_manifest),
                nonce=str(args.nonce),
                checkpoint_path=Path(args.checkpoint),
                prior_npz_path=Path(args.prior_npz),
                t056_cpu_npz_path=Path(args.t056_cpu_npz),
            )
            print(json.dumps(rec, indent=2, sort_keys=True))
            return 0
        except T060BfFError as exc:
            print(json.dumps({"authorized": False, "error": str(exc)}, indent=2))
            return 3

    if args.command == "run-visual":
        try:
            rec = run_bf_f_visual_phase(
                task_dir=Path(args.task_dir),
                manifest_path=Path(args.execution_manifest),
                nonce=str(args.nonce),
                t055b_frames_dir=Path(args.t055b_frames_dir),
                t056_frames_dir=Path(args.t056_frames_dir),
                prior_npz_path=Path(args.prior_npz),
                init_latents_npz_path=Path(args.init_latents_npz),
                max_calls_this_launch=int(args.max_calls_this_launch),
            )
            print(json.dumps(rec, indent=2, sort_keys=True))
            return 0
        except T060BfFError as exc:
            print(json.dumps({"authorized": False, "error": str(exc)}, indent=2))
            return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
