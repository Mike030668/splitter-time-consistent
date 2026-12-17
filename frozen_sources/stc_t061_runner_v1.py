#!/usr/bin/env python3
"""STC-T061 Runner — Generative Motion Transfer Validation (Frozen A42 / FT42 / Scratch42 / Static Hold).

Binding hard ceilings:
- 0 training updates, 0 vision calls, 0 protected split reads.
- <= 2 physical K22 Prior calls (1 per scenario, reusing frozen negative_image_embeds) + <= 2 text bundles.
- <= 192 physical CPU operator forwards (2 scenarios x 3 neural arms x [30 causal N30 alpha=1.0 + 1 zero + 1 repeat]).
- <= 109 physical K22 decoder calls (2 anchors + 30 sparse + 75 full native translation + 2 repeat probes),
  max 4 decoder launches each <= 31 calls, with live Anchor Admissibility Gate inside Launch 1.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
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
    verify_png_valid_768,
)
from stc_stage_a_t058_vis_runner_v2 import (  # noqa: E402
    CumulativeCallLedger,
    _atomic_save_png,
    save_verified_indexed_gif,
)
from stc_stage_a_t059_gain_core_v1 import (  # noqa: E402
    EXPECTED_PRIOR_NPZ_SHA256,
    TARGET_HISTORY_CAP,
    TARGET_N_STEPS,
    T059GainError,
    atomic_write_json,
    rollout_arm_a_gain_n30,
    sha256_file,
    utc_now_iso,
)
from stc_stage_a_t059_gain_runner_v2 import T059CpuForwardLedger  # noqa: E402
from stc_t060_b1_core_v1 import BoundedCountLedger  # noqa: E402
from stc_t060_bf_f_runner_v1 import (  # noqa: E402
    T058_SCORING_AXES_VERBATIM,
    _make_contact_sheet,
    _step_gram_rank_and_r,
)

T061_RUNNER_SCHEMA = "stc-t061-runner-v1"
T061_MANIFEST_SCHEMA = "stc-t061-execution-manifest-v1"

EXPECTED_CKPT_SHA256S: dict[str, str] = {
    "frozen_a42": "d483fe17ff9188b49cbe0a9685de139d6e9b6ce40aa8ba33c87312278243c35e",
    "ft_42": "23865e26d186bf3c517537f0506f245b68a67fb2027579021048a586583c7729",
    "scratch_42": "ccd08608b3334b4d59973d900c0af4681d179cf093f19ede2fa783c2baadd310",
}

SCENARIO_PROMPTS: dict[str, str] = {
    "sphere_translate": (
        "A single bright red glossy sphere translating smoothly from left to right across "
        "a plain light gray matte tabletop, fixed studio camera, soft neutral lighting, clean solid background."
    ),
    "sphere_interact": (
        "Two colored spheres on a plain light gray matte tabletop, a bright blue sphere on the left "
        "moving right toward and contacting a stationary bright yellow sphere on the right, "
        "fixed studio camera, soft neutral lighting, clean solid background."
    ),
}
SCENARIO_ORDER: tuple[str, ...] = ("sphere_translate", "sphere_interact")
NEURAL_ARMS: tuple[str, ...] = ("frozen_a42", "ft_42", "scratch_42")
SPARSE_ORDS: tuple[int, ...] = (0, 6, 12, 18, 24, 30)

T061_PRIOR_MAX_CALLS = 2
T061_CPU_MAX_FORWARDS = 192
T061_VISUAL_MAX_CALLS = 109
T061_VISUAL_MAX_LAUNCHES = 4
T061_VISUAL_MAX_CALLS_PER_LAUNCH = 31
T061_STORAGE_BUDGET_MIB = 512.0
PRIOR_SEED_MAIN = 8599
PRIOR_NUM_STEPS = 25
THRESH_NORM_LT = 120.0
THRESH_ZERO_REPEAT_LE = 1e-6

MANDATORY_PINNED_SCRIPTS_T061: tuple[str, ...] = (
    "stc_t061_runner_v1.py",
    "stc_t061_supervisor_v1.py",
    "stc_stage_a_t059_gain_core_v1.py",
    "stc_stage_a_t058_vis_core_v1.py",
    "stc_stage_a_t058_vis_runner_v2.py",
    "stc_stage_a_t058_vis_external_supervisor_v2.py",
    "stc_stage_a_t055_frozen_visual_runner_v1.py",
    "stc_stage_a_t055b_historical_prompts_runner_v1.py",
    "stc_stage_a_t032_v3_ladder_core_v1.py",
    "stc_stage_a_t044_unified_trainer_core_v2_2.py",
)

# Fixed deterministic arm-blinded permutation for T061 (never exposes arm names in filenames or headers)
BLIND_KEY_T061: tuple[dict[str, Any], ...] = (
    {"blind_code": "T1_SEQ_01", "scenario_id": "sphere_translate", "arm_tag": "ft_42", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
    {"blind_code": "T1_SEQ_02", "scenario_id": "sphere_translate", "arm_tag": "static_hold", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
    {"blind_code": "T1_SEQ_03", "scenario_id": "sphere_translate", "arm_tag": "scratch_42", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
    {"blind_code": "T1_SEQ_04", "scenario_id": "sphere_translate", "arm_tag": "frozen_a42", "horizon": "n30", "fps": 10.0, "native_frame_count": 31},
    {"blind_code": "T2_SEQ_01", "scenario_id": "sphere_interact", "arm_tag": "scratch_42", "horizon": "sparse_n30", "fps": None, "native_frame_count": 6},
    {"blind_code": "T2_SEQ_02", "scenario_id": "sphere_interact", "arm_tag": "frozen_a42", "horizon": "sparse_n30", "fps": None, "native_frame_count": 6},
    {"blind_code": "T2_SEQ_03", "scenario_id": "sphere_interact", "arm_tag": "static_hold", "horizon": "sparse_n30", "fps": None, "native_frame_count": 6},
    {"blind_code": "T2_SEQ_04", "scenario_id": "sphere_interact", "arm_tag": "ft_42", "horizon": "sparse_n30", "fps": None, "native_frame_count": 6},
)


class T061Error(T059GainError):
    """Fail-closed domain error for STC-T061."""


def verify_t061_manifest(
    *,
    manifest_path: Path,
    verify_script_hashes: bool = True,
) -> dict[str, Any]:
    """Fail-closed T061 manifest verification (never imports torch)."""
    manifest_path = Path(manifest_path).resolve()
    out: dict[str, Any] = {
        "schema": T061_RUNNER_SCHEMA,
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

    if mf.get("schema") != T061_MANIFEST_SCHEMA:
        out["error"] = f"INVALID_SCHEMA:{mf.get('schema')}"
        return out
    if int(mf.get("training_updates_cap", -1)) != 0 or int(mf.get("vision_calls_cap", -1)) != 0:
        out["error"] = "FORBIDDEN_TRAINING_OR_VISION_CAP"
        return out
    if int(mf.get("prior_calls_cap", 99)) != T061_PRIOR_MAX_CALLS:
        out["error"] = "INVALID_PRIOR_CAP"
        return out
    if int(mf.get("cpu_forwards_cap", 999)) != T061_CPU_MAX_FORWARDS:
        out["error"] = "INVALID_CPU_CAP"
        return out
    if int(mf.get("visual_k22_calls_cap", 999)) != T061_VISUAL_MAX_CALLS:
        out["error"] = "INVALID_K22_CAP"
        return out
    if int(mf.get("visual_max_launches", 99)) != T061_VISUAL_MAX_LAUNCHES:
        out["error"] = "INVALID_MAX_LAUNCHES"
        return out
    if int(mf.get("visual_max_calls_per_launch", 99)) != T061_VISUAL_MAX_CALLS_PER_LAUNCH:
        out["error"] = "INVALID_MAX_CALLS_PER_LAUNCH"
        return out
    if mf.get("checkpoint_sha256s") != EXPECTED_CKPT_SHA256S:
        out["error"] = "CHECKPOINT_SHA_MAP_MISMATCH"
        return out
    if mf.get("scenario_prompts") != SCENARIO_PROMPTS:
        out["error"] = "SCENARIO_PROMPTS_MISMATCH"
        return out
    if str(mf.get("t055b_prior_npz_sha256", "")) != EXPECTED_PRIOR_NPZ_SHA256:
        out["error"] = "NEG_EMB_PRIOR_NPZ_SHA_MISMATCH"
        return out
    for seal in ("t060_closed_unchanged", "pubcand_v2_unchanged", "protected_splits_sealed", "p01_independent"):
        if not bool(mf.get(seal, False)):
            out["error"] = f"GOVERNANCE_SEAL_VIOLATION:{seal}"
            return out

    if verify_script_hashes:
        pinned = mf.get("pinned_script_sha256s")
        if not isinstance(pinned, Mapping):
            out["error"] = "MISSING_PINNED_SCRIPTS"
            return out
        for sname in MANDATORY_PINNED_SCRIPTS_T061:
            sp = SCRIPT_DIR / sname
            if sname not in pinned or not sp.is_file() or sha256_file(sp) != str(pinned[sname]):
                out["error"] = f"SCRIPT_SHA_MISMATCH:{sname}"
                return out

    if not bool(mf.get("execution_released", False)):
        out["error"] = "EXECUTION_NOT_RELEASED"
        return out
    signoff = str(mf.get("owner_signoff_id", "")).strip()
    if not signoff or signoff.upper().startswith("PENDING"):
        out["error"] = "OWNER_SIGNOFF_PENDING_OR_EMPTY"
        return out

    out["authorized"] = True
    out["owner_signoff_id"] = signoff
    return out


def run_t061_prior(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    t055b_prior_npz_path: Path,
    verify_script_hashes: bool = True,
    prior_fn: Callable[[str, str], tuple[np.ndarray, np.ndarray, int]] | None = None,
) -> dict[str, Any]:
    """Phase 1: Generate exactly 2 prospective K22 Prior anchors + 2 text bundles (0 Vision calls)."""
    task_dir = Path(task_dir).resolve()
    chk = verify_t061_manifest(manifest_path=manifest_path, verify_script_hashes=verify_script_hashes)
    if not chk["authorized"]:
        raise T061Error(f"UNAUTHORIZED_PRIOR:{chk.get('error')}")

    ledger = BoundedCountLedger(
        task_dir / "receipts/t061_prior_call_ledger_v1.json",
        ledger_kind="prior-call",
        max_count=T061_PRIOR_MAX_CALLS,
    )
    work_dir = task_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    npz_prior: dict[str, np.ndarray] = {}
    npz_init: dict[str, np.ndarray] = {}
    scenario_meta: dict[str, Any] = {}

    if prior_fn is None:
        import torch
        from stc_stage_a_t055_frozen_visual_runner_v1 import _load_real_k22_prior_only
        from stc_stage_a_t055b_historical_prompts_core_v1 import make_deterministic_initial_latent
        from stc_stage_a_t055b_historical_prompts_runner_v1 import (
            _extract_prior_text_embeds,
            _run_prior_unclip_with_legacy_seed,
        )
        import stc_track_b_t051_core_v1 as t051_core

        if not torch.cuda.is_available():
            raise T061Error("CUDA_UNAVAILABLE_FOR_PRIOR")
        if sha256_file(t055b_prior_npz_path) != EXPECTED_PRIOR_NPZ_SHA256:
            raise T061Error("T055B_PRIOR_NPZ_SHA_MISMATCH")
        t55 = np.load(t055b_prior_npz_path, allow_pickle=False)
        npz_prior["negative_image_embeds"] = np.asarray(t55["negative_image_embeds"], dtype=np.float16)

        dev = torch.device("cuda:0")
        prior = _load_real_k22_prior_only(hf_cache_dir=t051_core.default_hf_transformers_cache_dir(), device=dev)
        try:
            for sid in SCENARIO_ORDER:
                ptxt = SCENARIO_PROMPTS[sid]
                ledger.reserve(1, tag=f"prior_{sid}", nonce=nonce)
                emb_f32, gen_mode = _run_prior_unclip_with_legacy_seed(
                    prior, ptxt, num_steps=PRIOR_NUM_STEPS, seed=PRIOR_SEED_MAIN, fallback_dev="cuda"
                )
                th_f32, _te, attn_sum = _extract_prior_text_embeds(prior, ptxt, device=dev)
                emb_np = emb_f32.numpy().astype(np.float32)
                th_np = th_f32.numpy().astype(np.float32)
                if not (bool(np.all(np.isfinite(emb_np))) and bool(np.all(np.isfinite(th_np)))):
                    raise T061Error(f"NONFINITE_PRIOR_OUTPUT:{sid}")
                npz_prior[f"unclip_emb_{sid}"] = emb_np
                npz_prior[f"text_hidden_{sid}"] = th_np
                init_lat = make_deterministic_initial_latent(f"t061_{sid}", noise_seed=DECODER_SEED_MAIN).numpy().astype(np.float16)
                npz_init[f"init_{sid}_s{DECODER_SEED_MAIN}"] = init_lat
                scenario_meta[sid] = {
                    "prompt": ptxt,
                    "token_count_attn_sum": int(attn_sum),
                    "prior_gen_mode": gen_mode,
                    "unclip_norm_l2": round(float(np.linalg.norm(emb_np)), 6),
                }
        finally:
            del prior
            torch.cuda.empty_cache()
    else:
        npz_prior["negative_image_embeds"] = np.zeros((1, 1280), dtype=np.float16)
        for sid in SCENARIO_ORDER:
            ptxt = SCENARIO_PROMPTS[sid]
            ledger.reserve(1, tag=f"prior_{sid}", nonce=nonce)
            emb_np, th_np, attn_sum = prior_fn(sid, ptxt)
            npz_prior[f"unclip_emb_{sid}"] = np.asarray(emb_np, dtype=np.float32)
            npz_prior[f"text_hidden_{sid}"] = np.asarray(th_np, dtype=np.float32)
            npz_init[f"init_{sid}_s{DECODER_SEED_MAIN}"] = np.zeros((1, 4, 96, 96), dtype=np.float16)
            scenario_meta[sid] = {"prompt": ptxt, "token_count_attn_sum": int(attn_sum), "unclip_norm_l2": round(float(np.linalg.norm(emb_np)), 6)}

    prior_npz_out = work_dir / "t061_prior_embeds.npz"
    init_npz_out = work_dir / "t061_init_latents_768.npz"
    np.savez(prior_npz_out, **npz_prior)
    np.savez(init_npz_out, **npz_init)

    receipt = {
        "schema": "stc-t061-prior-receipt-v1",
        "generated_at_utc": utc_now_iso(),
        "nonce": nonce,
        "prior_calls_used": int(ledger.snapshot()["used_count"]),
        "prior_calls_cap": T061_PRIOR_MAX_CALLS,
        "text_bundles_created": len(SCENARIO_ORDER),
        "vision_calls_used": 0,
        "prior_seed": PRIOR_SEED_MAIN,
        "prior_num_steps": PRIOR_NUM_STEPS,
        "decoder_seed": DECODER_SEED_MAIN,
        "prior_embeds_npz_sha256": sha256_file(prior_npz_out),
        "init_latents_npz_sha256": sha256_file(init_npz_out),
        "scenarios": scenario_meta,
    }
    atomic_write_json(task_dir / "receipts/t061_prior_receipt_v1.json", receipt)
    return receipt


def run_t061_cpu(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    ckpt_paths: Mapping[str, Path],
    verify_script_hashes: bool = True,
    rollout_fn: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Phase 3: Execute <= 192 CPU operator forwards (2 scenarios x 3 arms x [30 + 1 zero + 1 repeat])."""
    task_dir = Path(task_dir).resolve()
    chk = verify_t061_manifest(manifest_path=manifest_path, verify_script_hashes=verify_script_hashes)
    if not chk["authorized"]:
        raise T061Error(f"UNAUTHORIZED_CPU:{chk.get('error')}")

    prior_npz_path = task_dir / "work/t061_prior_embeds.npz"
    if not prior_npz_path.is_file():
        raise T061Error("MISSING_T061_PRIOR_EMBEDS_NPZ")
    pnpz = np.load(prior_npz_path, allow_pickle=False)

    ledger = T059CpuForwardLedger(
        task_dir / "receipts/t061_cpu_forward_ledger_v1.json",
        max_forwards=T061_CPU_MAX_FORWARDS,
    )

    trajs_out: dict[str, np.ndarray] = {}
    diagnostics: dict[str, dict[str, Any]] = {sid: {} for sid in SCENARIO_ORDER}
    eligible_cells: dict[str, dict[str, bool]] = {sid: {} for sid in SCENARIO_ORDER}

    if rollout_fn is None:
        import torch
        import stc_stage_a_t032_v3_ladder_core_v1 as t032
        import stc_stage_a_t044_unified_trainer_core_v2_2 as t044

        torch.set_num_threads(min(8, max(1, (torch.get_num_threads() or 4))))
        models: dict[str, Any] = {}
        for arm in NEURAL_ARMS:
            cp = Path(ckpt_paths[arm]).resolve()
            if sha256_file(cp) != EXPECTED_CKPT_SHA256S[arm]:
                raise T061Error(f"RUNTIME_CKPT_SHA_MISMATCH:{arm}")
            m = t032.build_v3_ladder_model("v3c", d_model=256)
            m.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True), strict=True)
            m.eval()
            models[arm] = m

        for sid in SCENARIO_ORDER:
            z0 = np.asarray(pnpz[f"unclip_emb_{sid}"], dtype=np.float32).reshape(1, 1280)
            th = np.asarray(pnpz[f"text_hidden_{sid}"], dtype=np.float32).reshape(1, 77, 1280)
            anc_t = torch.from_numpy(z0)
            th_t = torch.from_numpy(th)
            tm_t = torch.ones((1, 77), dtype=torch.bool)

            for arm in NEURAL_ARMS:
                m = models[arm]
                ledger.reserve_forwards(TARGET_N_STEPS, tag=f"{sid}_{arm}_n30", nonce=nonce)
                res = rollout_arm_a_gain_n30(
                    model=m,
                    core_v1=t032,
                    append_history_fn=t044._append_capped_history,
                    anchor_lat=anc_t,
                    text_h=th_t,
                    text_m=tm_t,
                    alpha=1.0,
                    n_steps=TARGET_N_STEPS,
                    history_cap=TARGET_HISTORY_CAP,
                )
                traj = np.asarray(res["trajectory"], dtype=np.float32)
                raw_d0 = np.asarray(res["raw_deltas"][0], dtype=np.float32)

                # Genuine zero-step (p_src == p_dst)
                ledger.reserve_forwards(1, tag=f"{sid}_{arm}_zero", nonce=nonce)
                c0 = list(t032.schedule_coords_5tuple(TARGET_N_STEPS + 1, 0, 0))
                with torch.no_grad():
                    z_out = m(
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
                zero_max = float(torch.max(torch.abs(z_out)).item())

                # Exact repeat probe on step 0 -> 1
                ledger.reserve_forwards(1, tag=f"{sid}_{arm}_repeat", nonce=nonce)
                c1 = list(t032.schedule_coords_5tuple(TARGET_N_STEPS + 1, 0, 1))
                with torch.no_grad():
                    r_out = m(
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
                rep_max = float(np.max(np.abs(r_out[0] - raw_d0)))
                trajs_out[f"traj_{sid}_{arm}_n30"] = traj
                diagnostics[sid][arm] = _score_cpu_traj(traj, zero_max, rep_max)
                eligible_cells[sid][arm] = bool(diagnostics[sid][arm]["screen_pass"])
    else:
        for sid in SCENARIO_ORDER:
            for arm in NEURAL_ARMS:
                ledger.reserve_forwards(TARGET_N_STEPS, tag=f"{sid}_{arm}_n30", nonce=nonce)
                ledger.reserve_forwards(1, tag=f"{sid}_{arm}_zero", nonce=nonce)
                ledger.reserve_forwards(1, tag=f"{sid}_{arm}_repeat", nonce=nonce)
                mr = rollout_fn(sid, arm)
                traj = np.asarray(mr["trajectory"], dtype=np.float32)
                trajs_out[f"traj_{sid}_{arm}_n30"] = traj
                diagnostics[sid][arm] = _score_cpu_traj(traj, float(mr["zero_max"]), float(mr["repeat_max"]))
                eligible_cells[sid][arm] = bool(diagnostics[sid][arm]["screen_pass"])

    # Descriptive cross-arm E_common per scenario
    cross_arm: dict[str, Any] = {}
    for sid in SCENARIO_ORDER:
        nets = np.stack([trajs_out[f"traj_{sid}_{arm}_n30"][-1].astype(np.float64) - trajs_out[f"traj_{sid}_{arm}_n30"][0].astype(np.float64) for arm in NEURAL_ARMS], axis=0)
        mean_d = np.mean(nets, axis=0)
        tot_e = float(np.mean(np.sum(nets * nets, axis=-1)))
        e_com = float(np.sum(mean_d * mean_d) / tot_e) if tot_e > 1e-12 else None
        cross_arm[sid] = {"cross_arm_e_common": round(e_com, 6) if e_com is not None else None}

    traj_npz_path = task_dir / "work/t061_cpu_trajectories_v1.npz"
    np.savez(traj_npz_path, **trajs_out)
    traj_sha = sha256_file(traj_npz_path)

    # Build deterministic ordered render plan (<= 109 slots):
    # [0..1] 2 anchors; [2..31] 30 sparse (ord 6,12,18,24,30); [32..106] 75 native translation; [107..108] 2 repeat probes
    slots: list[dict[str, Any]] = []
    for sid in SCENARIO_ORDER:
        slots.append({"slot_id": f"{sid}__anchor_ord00", "scenario_id": sid, "arm": "anchor", "ord": 0, "stage": "anchor", "is_repeat_probe": False})
    for sid in SCENARIO_ORDER:
        for arm in NEURAL_ARMS:
            if not eligible_cells[sid][arm]:
                continue
            for ord_i in SPARSE_ORDS[1:]:
                slots.append({"slot_id": f"{sid}__{arm}__ord{ord_i:02d}", "scenario_id": sid, "arm": arm, "ord": ord_i, "stage": "sparse", "is_repeat_probe": False})
    for arm in NEURAL_ARMS:
        if not eligible_cells["sphere_translate"][arm]:
            continue
        for ord_i in range(1, TARGET_N_STEPS + 1):
            if ord_i in SPARSE_ORDS:
                continue
            slots.append({"slot_id": f"sphere_translate__{arm}__ord{ord_i:02d}", "scenario_id": "sphere_translate", "arm": arm, "ord": ord_i, "stage": "native_translate", "is_repeat_probe": False})
    if eligible_cells["sphere_translate"].get("ft_42", False):
        slots.append({"slot_id": "sphere_translate__ft_42__ord15_repeat", "scenario_id": "sphere_translate", "arm": "ft_42", "ord": 15, "stage": "repeat_probe", "is_repeat_probe": True, "repeat_of": "sphere_translate__ft_42__ord15"})
    if eligible_cells["sphere_interact"].get("ft_42", False):
        slots.append({"slot_id": "sphere_interact__ft_42__ord18_repeat", "scenario_id": "sphere_interact", "arm": "ft_42", "ord": 18, "stage": "repeat_probe", "is_repeat_probe": True, "repeat_of": "sphere_interact__ft_42__ord18"})
    if len(slots) > T061_VISUAL_MAX_CALLS:
        raise T061Error(f"PLAN_EXCEEDS_109:{len(slots)}")

    plan_path = task_dir / "receipts/t061_visual_render_plan_v1.json"
    atomic_write_json(
        plan_path,
        {
            "schema": "stc-t061-visual-render-plan-v1",
            "generated_at_utc": utc_now_iso(),
            "cpu_trajectories_npz_sha256": traj_sha,
            "total_planned_calls": len(slots),
            "max_calls_ceiling": T061_VISUAL_MAX_CALLS,
            "eligible_cells": eligible_cells,
            "slots": slots,
        },
    )

    diag_rec = {
        "schema": "stc-t061-cpu-diagnostics-v1",
        "generated_at_utc": utc_now_iso(),
        "nonce": nonce,
        "physical_forwards_used": int(ledger.read_snapshot()["physical_forwards_used"]),
        "max_forwards_ceiling": T061_CPU_MAX_FORWARDS,
        "training_updates_used": 0,
        "cpu_trajectories_npz_sha256": traj_sha,
        "render_plan_sha256": sha256_file(plan_path),
        "eligible_cells": eligible_cells,
        "cross_arm_descriptive": cross_arm,
        "diagnostics": diagnostics,
    }
    atomic_write_json(task_dir / "receipts/t061_cpu_diagnostics_v1.json", diag_rec)
    return diag_rec


def _score_cpu_traj(traj: np.ndarray, zero_max: float, rep_max: float) -> dict[str, Any]:
    z = np.asarray(traj, dtype=np.float64)
    fin32 = bool(np.all(np.isfinite(z)))
    with np.errstate(over="ignore", invalid="ignore"):
        fin16 = bool(np.all(np.isfinite(z.astype(np.float16))))
    max_norm = float(np.max(np.linalg.norm(z, axis=-1))) if fin32 else float("inf")
    deltas = np.diff(z, axis=0)
    step_norms = np.linalg.norm(deltas, axis=-1)
    path_len = float(np.sum(step_norms))
    net_disp = float(np.linalg.norm(z[-1] - z[0]))
    straight = (net_disp / path_len) if path_len > 1e-12 else None
    rank, res_r, _ = _step_gram_rank_and_r(deltas)
    g_fin = fin32 and fin16
    g_zr = (zero_max <= THRESH_ZERO_REPEAT_LE) and (rep_max <= THRESH_ZERO_REPEAT_LE)
    g_norm = max_norm < THRESH_NORM_LT
    return {
        "G_FINITE": g_fin,
        "G_ZERO_REPEAT": g_zr,
        "G_NORM_BOUNDED": g_norm,
        "screen_pass": bool(g_fin and g_zr and g_norm),
        "zero_step_max_abs": round(zero_max, 9),
        "repeat_max_abs": round(rep_max, 9),
        "max_state_norm": round(max_norm, 6),
        "net_disp_l2": round(net_disp, 6),
        "path_length_l2": round(path_len, 6),
        "straightness": round(straight, 6) if straight is not None else None,
        "step_gram_rank_descriptive": round(rank, 6) if rank is not None else None,
        "step_resultant_r_descriptive": round(res_r, 6) if res_r is not None else None,
    }


def _slot_png_path(task_dir: Path, slot: Mapping[str, Any]) -> Path:
    sid = str(slot["scenario_id"])
    if slot["stage"] == "anchor":
        return task_dir / "frames" / sid / "anchor_ord00.png"
    if bool(slot.get("is_repeat_probe", False)):
        return task_dir / "repeats" / f"{slot['slot_id']}.png"
    return task_dir / "frames" / sid / f"{slot['arm']}_ord{int(slot['ord']):02d}.png"


def run_t061_visual(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    max_calls_this_launch: int = 31,
    anchor_gate_timeout_sec: float = 600.0,
    verify_script_hashes: bool = True,
    pipeline_factory: Callable[[], Callable[[np.ndarray, np.ndarray, str], Image.Image]] | None = None,
) -> dict[str, Any]:
    """Phase 4: Decode <= 31 calls this launch (<= 109 cumulative) with live Anchor Admissibility Gate."""
    if int(max_calls_this_launch) > T061_VISUAL_MAX_CALLS_PER_LAUNCH:
        raise T061Error(f"LAUNCH_CALL_LIMIT_EXCEEDED:{max_calls_this_launch}>{T061_VISUAL_MAX_CALLS_PER_LAUNCH}")
    task_dir = Path(task_dir).resolve()
    chk = verify_t061_manifest(manifest_path=manifest_path, verify_script_hashes=verify_script_hashes)
    if not chk["authorized"]:
        raise T061Error(f"UNAUTHORIZED_VISUAL:{chk.get('error')}")

    diag = json.loads((task_dir / "receipts/t061_cpu_diagnostics_v1.json").read_text(encoding="utf-8"))
    plan_path = task_dir / "receipts/t061_visual_render_plan_v1.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if sha256_file(plan_path) != str(diag["render_plan_sha256"]):
        raise T061Error("RENDER_PLAN_SHA_MISMATCH")

    pnpz = np.load(task_dir / "work/t061_prior_embeds.npz", allow_pickle=False)
    lnpz = np.load(task_dir / "work/t061_init_latents_768.npz", allow_pickle=False)
    tnpz = np.load(task_dir / "work/t061_cpu_trajectories_v1.npz", allow_pickle=False)

    ledger = CumulativeCallLedger(
        task_dir / "receipts/t061_k22_call_ledger_v1.json",
        max_calls=T061_VISUAL_MAX_CALLS,
    )
    ledger.mark_stale_in_progress_uncertain(nonce=nonce)

    if pipeline_factory is not None:
        decode_fn = pipeline_factory()
    else:
        import torch
        from stc_stage_a_t055_frozen_visual_runner_v1 import _load_real_k22_decoder_only
        import stc_track_b_t051_core_v1 as t051_core

        if not torch.cuda.is_available():
            raise T061Error("CUDA_UNAVAILABLE_FOR_K22")
        dev = torch.device("cuda:0")
        neg_emb = torch.from_numpy(np.asarray(pnpz["negative_image_embeds"], dtype=np.float16)).to(dev)
        pipe = _load_real_k22_decoder_only(hf_cache_dir=t051_core.default_hf_transformers_cache_dir(), device=dev)

        def _live_decode(emb_1280: np.ndarray, init_lat_np: np.ndarray, _sid: str) -> Image.Image:
            emb_t = torch.from_numpy(np.asarray(emb_1280, dtype=np.float16).reshape(1, 1280)).to(dev)
            init_t = torch.from_numpy(np.asarray(init_lat_np, dtype=np.float16)).to(dev)
            gen = torch.Generator(device="cuda").manual_seed(int(DECODER_SEED_MAIN))
            with torch.no_grad():
                out = pipe(
                    image_embeds=emb_t,
                    negative_image_embeds=neg_emb,
                    latents=init_t,
                    height=DECODER_HEIGHT,
                    width=DECODER_WIDTH,
                    num_inference_steps=DECODER_NUM_INFERENCE_STEPS,
                    guidance_scale=DECODER_GUIDANCE_SCALE,
                    generator=gen,
                )
            return out.images[0].convert("RGB")

        decode_fn = _live_decode

    gate_ready_path = task_dir / "receipts/t061_anchors_ready_for_gate.json"
    gate_dec_path = task_dir / "receipts/t061_anchor_admissibility_decision.json"
    calls_this_launch = 0

    def _run_slot(slot: Mapping[str, Any]) -> None:
        nonlocal calls_this_launch
        out_png = _slot_png_path(task_dir, slot)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        sid = str(slot["scenario_id"])
        jid = str(slot["slot_id"])
        ledger.reserve_call(job_id=jid, nonce=nonce, is_repeat=bool(slot.get("is_repeat_probe", False)))
        if slot["stage"] == "anchor":
            emb = np.asarray(pnpz[f"unclip_emb_{sid}"], dtype=np.float32).reshape(-1)
        else:
            emb = np.asarray(tnpz[f"traj_{sid}_{slot['arm']}_n30"][int(slot["ord"])], dtype=np.float32)
        init_lat = np.asarray(lnpz[f"init_{sid}_s{DECODER_SEED_MAIN}"], dtype=np.float16)
        img = decode_fn(emb, init_lat, sid)
        _atomic_save_png(img, out_png)
        verify_png_valid_768(out_png)
        ledger.finalize_call(job_id=jid, status="COMPLETED", png_sha256=sha256_file(out_png))
        calls_this_launch += 1

    # 1. Decode anchors first if missing
    anchor_slots = [s for s in plan["slots"] if s["stage"] == "anchor"]
    for s in anchor_slots:
        if not _slot_png_path(task_dir, s).is_file() and calls_this_launch < int(max_calls_this_launch):
            _run_slot(s)

    # 2. Live Anchor Admissibility Gate before decoding any non-anchor frame
    if all(_slot_png_path(task_dir, s).is_file() for s in anchor_slots):
        if not gate_ready_path.is_file():
            atomic_write_json(
                gate_ready_path,
                {
                    "schema": "stc-t061-anchors-ready-v1",
                    "ready_at_utc": utc_now_iso(),
                    "anchors": {s["scenario_id"]: str(_slot_png_path(task_dir, s).name) for s in anchor_slots},
                },
            )
        t_wait = time.monotonic()
        while not gate_dec_path.is_file():
            if (time.monotonic() - t_wait) > float(anchor_gate_timeout_sec):
                raise T061Error("ANCHOR_ADMISSIBILITY_GATE_TIMEOUT")
            time.sleep(1.0)

    admissibility = json.loads(gate_dec_path.read_text(encoding="utf-8"))
    admissible_scenarios = {sid for sid in SCENARIO_ORDER if str(admissibility.get(sid, "")).upper() == "ADMISSIBLE"}

    # 3. Decode remaining eligible & admissible slots up to max_calls_this_launch
    non_anchor_slots = [s for s in plan["slots"] if s["stage"] != "anchor" and str(s["scenario_id"]) in admissible_scenarios]
    for s in non_anchor_slots:
        if _slot_png_path(task_dir, s).is_file():
            continue
        if calls_this_launch >= int(max_calls_this_launch):
            break
        _run_slot(s)

    pending_admissible = [s["slot_id"] for s in non_anchor_slots if not _slot_png_path(task_dir, s).is_file()]
    completed_all = len(pending_admissible) == 0

    gifs_info: dict[str, Any] = {}
    repeat_checks: list[dict[str, Any]] = []
    sheets_written: list[str] = []
    rubric_path = task_dir / "receipts/t061_blind_rubric_template_v1.json"

    if completed_all:
        # Repeat probe exactness
        for s in non_anchor_slots:
            if not bool(s.get("is_repeat_probe", False)):
                continue
            ref_slot = next(x for x in plan["slots"] if x["slot_id"] == s["repeat_of"])
            p_o = _slot_png_path(task_dir, ref_slot)
            p_r = _slot_png_path(task_dir, s)
            arr_o = np.asarray(Image.open(p_o).convert("RGB"), dtype=np.int16)
            arr_r = np.asarray(Image.open(p_r).convert("RGB"), dtype=np.int16)
            repeat_checks.append({
                "slot_id": s["slot_id"],
                "repeat_of": s["repeat_of"],
                "orig_sha256": sha256_file(p_o),
                "repeat_sha256": sha256_file(p_r),
                "sha256_bitwise_equal": sha256_file(p_o) == sha256_file(p_r),
                "max_abs_pixel_diff": int(np.max(np.abs(arr_o - arr_r))),
            })

        gifs_dir = task_dir / "gifs"
        sheets_dir = task_dir / "sheets"
        blind_dir = task_dir / "blinded"
        for d in (gifs_dir, sheets_dir, blind_dir):
            d.mkdir(parents=True, exist_ok=True)

        def _load_pil_seq(paths: Sequence[Path]) -> list[Image.Image]:
            out_i: list[Image.Image] = []
            for p in paths:
                with Image.open(p) as im:
                    out_i.append(im.convert("RGB").copy())
            return out_i

        # Build sparse contact sheets for each admissible scenario & native 31-frame GIFs for sphere_translate
        arm_seqs_by_scen: dict[str, dict[str, list[Path]]] = {}
        for sid in SCENARIO_ORDER:
            if sid not in admissible_scenarios:
                continue
            p_anc = task_dir / "frames" / sid / "anchor_ord00.png"
            arm_seqs_by_scen[sid] = {}
            if sid == "sphere_translate":
                arm_seqs_by_scen[sid]["static_hold"] = [p_anc] * (TARGET_N_STEPS + 1)
                for arm in NEURAL_ARMS:
                    if diag["eligible_cells"][sid].get(arm, False):
                        arm_seqs_by_scen[sid][arm] = [p_anc] + [task_dir / "frames" / sid / f"{arm}_ord{o:02d}.png" for o in range(1, TARGET_N_STEPS + 1)]
                for arm_tag, seq in arm_seqs_by_scen[sid].items():
                    gpath = gifs_dir / f"t061_sphere_translate_{arm_tag}_n30.gif"
                    gifs_info[arm_tag] = save_verified_indexed_gif(
                        _load_pil_seq(seq), gpath, duration_ms=int(GIF_FRAME_DURATION_MS["n30"]), expected_frame_count=TARGET_N_STEPS + 1
                    )
            else:
                arm_seqs_by_scen[sid]["static_hold"] = [p_anc] * len(SPARSE_ORDS)
                for arm in NEURAL_ARMS:
                    if diag["eligible_cells"][sid].get(arm, False):
                        arm_seqs_by_scen[sid][arm] = [p_anc] + [task_dir / "frames" / sid / f"{arm}_ord{o:02d}.png" for o in SPARSE_ORDS[1:]]

            # Unblinded matched-progress sparse sheet (4 rows x 6 cols)
            sheet_paths: list[Path] = []
            sheet_labels: list[str] = []
            for arm_tag in ("static_hold", "frozen_a42", "ft_42", "scratch_42"):
                if arm_tag not in arm_seqs_by_scen[sid]:
                    continue
                seq = arm_seqs_by_scen[sid][arm_tag]
                if sid == "sphere_translate":
                    picks = [seq[o] for o in SPARSE_ORDS]
                else:
                    picks = seq
                for p, o in zip(picks, SPARSE_ORDS):
                    sheet_paths.append(p)
                    sheet_labels.append(f"{arm_tag}_o{o:02d}")
            sname = f"t061_{sid}_unblinded_sparse_sheet.png"
            _make_contact_sheet(sheet_paths, sheet_labels, sheets_dir / sname, cols=6)
            sheets_written.append(sname)

        # Strictly blinded sheets & dense 31-frame grids for translation
        blinded_entries = []
        for item in BLIND_KEY_T061:
            sid = str(item["scenario_id"])
            atag = str(item["arm_tag"])
            bcode = str(item["blind_code"])
            if sid not in arm_seqs_by_scen or atag not in arm_seqs_by_scen[sid]:
                continue
            seq = arm_seqs_by_scen[sid][atag]
            picks = [seq[o] for o in SPARSE_ORDS] if sid == "sphere_translate" else seq
            _make_contact_sheet(picks, [f"{bcode}_o{o:02d}" for o in SPARSE_ORDS], blind_dir / f"{bcode}_sheet.png", cols=6)
            sheets_written.append(f"blinded/{bcode}_sheet.png")
            if sid == "sphere_translate":
                _make_contact_sheet(seq, [f"{bcode}_f{o:02d}" for o in range(TARGET_N_STEPS + 1)], blind_dir / f"{bcode}_dense31.png", cols=6, tile=192)
                sheets_written.append(f"blinded/{bcode}_dense31.png")
            blinded_entries.append({
                "blind_code": bcode,
                "scenario_id": sid,
                "horizon": item["horizon"],
                "fps": item["fps"],
                "native_frame_count": item["native_frame_count"],
                "interpolated_frames": 0,
            })

        atomic_write_json(
            rubric_path,
            {
                "schema": "stc-t061-blind-rubric-template-v1",
                "generated_at_utc": utc_now_iso(),
                "rubric_parity_source": "stage-a-t058-vis-blind-rubric-template-v2",
                "no_aggregate_score": True,
                "single_rater_no_consensus_claim": True,
                "retain_all_failures_and_blocked_in_denominator": True,
                "na_policy": "N/A permitted for interaction_plausibility when a single-object scenario presents no object-interaction opportunity; report scored denominator per axis.",
                "separate_sparse_interaction_from_native_playback": True,
                "blinded_sequences": blinded_entries,
                "scoring_axes": list(T058_SCORING_AXES_VERBATIM),
            },
        )
        atomic_write_json(task_dir / "receipts/t061_blind_key_sealed_v1.json", {"blind_key": list(BLIND_KEY_T061)})

    snap = ledger.read_snapshot()
    summary = {
        "schema": T061_RUNNER_SCHEMA,
        "phase": "visual",
        "generated_at_utc": utc_now_iso(),
        "nonce": nonce,
        "calls_this_launch": calls_this_launch,
        "cumulative_physical_k22_calls": int(snap["physical_calls_used"]),
        "max_physical_k22_calls": T061_VISUAL_MAX_CALLS,
        "admissible_scenarios": sorted(admissible_scenarios),
        "pending_admissible_slots": len(pending_admissible),
        "completed_all": completed_all,
        "mp4_files_generated": 0,
        "gifs": gifs_info,
        "repeat_checks": repeat_checks,
        "sheets_written": sheets_written,
        "rubric_template_written": rubric_path.is_file(),
    }
    atomic_write_json(task_dir / "receipts/t061_visual_summary_v1.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="STC-T061 Runner (Generative Motion Transfer Validation)")
    sub = ap.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check-config")
    p_chk.add_argument("--execution-manifest", required=True)
    p_chk.add_argument("--out", default=None)

    p_pr = sub.add_parser("run-prior")
    p_pr.add_argument("--task-dir", required=True)
    p_pr.add_argument("--execution-manifest", required=True)
    p_pr.add_argument("--nonce", required=True)
    p_pr.add_argument("--t055b-prior-npz", required=True)

    p_cpu = sub.add_parser("run-cpu")
    p_cpu.add_argument("--task-dir", required=True)
    p_cpu.add_argument("--execution-manifest", required=True)
    p_cpu.add_argument("--nonce", required=True)
    p_cpu.add_argument("--ckpt-frozen-a42", required=True)
    p_cpu.add_argument("--ckpt-ft-42", required=True)
    p_cpu.add_argument("--ckpt-scratch-42", required=True)

    p_vis = sub.add_parser("run-visual")
    p_vis.add_argument("--task-dir", required=True)
    p_vis.add_argument("--execution-manifest", required=True)
    p_vis.add_argument("--nonce", required=True)
    p_vis.add_argument("--max-calls-this-launch", type=int, default=31)

    args = ap.parse_args(argv)
    if args.command == "check-config":
        rec = verify_t061_manifest(manifest_path=Path(args.execution_manifest))
        if args.out:
            atomic_write_json(Path(args.out), rec)
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["authorized"] else 3

    if args.command == "run-prior":
        rec = run_t061_prior(
            task_dir=Path(args.task_dir),
            manifest_path=Path(args.execution_manifest),
            nonce=str(args.nonce),
            t055b_prior_npz_path=Path(args.t055b_prior_npz),
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0

    if args.command == "run-cpu":
        rec = run_t061_cpu(
            task_dir=Path(args.task_dir),
            manifest_path=Path(args.execution_manifest),
            nonce=str(args.nonce),
            ckpt_paths={
                "frozen_a42": Path(args.ckpt_frozen_a42),
                "ft_42": Path(args.ckpt_ft_42),
                "scratch_42": Path(args.ckpt_scratch_42),
            },
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0

    if args.command == "run-visual":
        rec = run_t061_visual(
            task_dir=Path(args.task_dir),
            manifest_path=Path(args.execution_manifest),
            nonce=str(args.nonce),
            max_calls_this_launch=int(args.max_calls_this_launch),
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
