#!/usr/bin/env python3
"""STC-T055-B Historical Prompts Runner (v1): Prior Prepare, Resumable Decode & Economy Exports.

Commands:
- `prepare-prior`: Phase A K22 Prior ONLY -> exact legacy Cell 15 `NEGATIVE_PROMPT` + 5 prompt
  unCLIP/text embeds -> unload <256 MiB -> `work/t055b_prior_embeds.npz`.
- `prepare-plan`: CPU-only rollouts (`seed=42`) & frozen 130-call render plan.
- `check-config`: Fail-closed verification of plan, custody, Prior receipt, NPZ & Owner manifest.
- `run-visual`: Resumable Phase B K22 Decoder (`768x768`, 50 steps, `seed=8599`, `guidance=4.0`) with
  optional `--prompt-filter`, single-copy canonical PNGs, GIF-only exports (0 MP4), and sparse panels.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_stage_a_t053_v2_external_supervisor_v1 import HARDWARE_PROFILES  # noqa: E402
from stc_stage_a_t055_frozen_visual_runner_v1 import (  # noqa: E402
    DEFAULT_THERMAL_CFG_PATH,
    MAX_POST_PHASE_RESIDUAL_MIB,
    T055AuthorizationError,
    T055LaunchLedger,
    _cuda_allocated_mib,
    _cuda_peak_allocated_mib,
    _export_sequence_gif_and_mp4,
    _load_real_k22_decoder_only,
    _load_real_k22_prior_only,
    _make_contact_sheet,
    _try_load_valid_existing_png,
    _write_csv_atomic,
    flush_gpu_memory,
)
from stc_track_b_s3p_vp1_runtime_v1 import ThermalHeartbeatReader  # noqa: E402
from stc_track_b_t048_wp1_supervisor_v1 import query_local_rtx5080_snapshot  # noqa: E402
from stc_track_b_t048_wp1_vectorize_v1 import apply_wp1_hardware_profile  # noqa: E402
import stc_track_b_t051_core_v1 as t051_core  # noqa: E402
from stc_stage_a_t055b_historical_prompts_core_v1 import (  # noqa: E402
    ARM_A_KEY,
    ARM_B_KEY,
    DECODER_DTYPE,
    DECODER_GUIDANCE_SCALE,
    DECODER_HEIGHT,
    DECODER_NUM_INFERENCE_STEPS,
    DECODER_SEED_MAIN,
    DECODER_WIDTH,
    EMBED_DIM,
    HISTORICAL_NEGATIVE_PROMPT,
    HISTORICAL_PRIOR_GUIDANCE,
    HISTORICAL_PRIOR_SEED,
    HISTORICAL_PRIOR_STEPS,
    HISTORICAL_PROMPTS,
    LATENT_CHANNELS,
    LATENT_HEIGHT,
    LATENT_WIDTH,
    MAX_DECODER_CALLS_CEILING,
    MOVQ_SCALE_FACTOR,
    ORDINALS,
    PRIOR_CALLS_EXPECTED,
    P_GRID,
    SPARSE_GEOFEEDBACK_ORDS,
    STAGE1_KEY,
    T055BError,
    T055B_PRIOR_RECEIPT_SCHEMA,
    atomic_write_json,
    build_t055b_prepare_and_plan,
    load_and_verify_prior_embeds,
    prompt_spec_map,
    sha256_bytes,
    sha256_file,
)

T055B_RUNNER_SCHEMA = "stage-a-t055b-historical-prompts-runner-v1"
T055B_MANIFEST_SCHEMA = "stage-a-t055b-owner-execution-manifest-v1"
MAX_ACTUAL_GPU_LAUNCHES_T055B = 4
_SYNTHETIC_TEST_TOKEN = object()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_generator(seed: int, gen_device: str) -> torch.Generator:
    return torch.Generator(device=gen_device).manual_seed(int(seed))


def _run_prior_unclip_with_legacy_seed(prior: Any, prompt_text: str, *, num_steps: int, seed: int, fallback_dev: str) -> tuple[torch.Tensor, str]:
    """Call `prior(prompt=..., ...)` matching `encoders.py:get_unclip_embeds` CPU generator first."""
    try:
        gen = _make_generator(seed, "cpu")
        with torch.no_grad():
            emb = prior(
                prompt=prompt_text,
                num_inference_steps=int(num_steps),
                num_images_per_prompt=1,
                generator=gen,
            ).image_embeds
        return emb.detach().to("cpu", dtype=torch.float32).contiguous(), "cpu_generator_exact_encoders_py"
    except Exception as exc:
        if fallback_dev == "cpu":
            raise T055BError(f"Prior call failed on CPU generator: {exc}") from exc
        gen_fb = _make_generator(seed, fallback_dev)
        with torch.no_grad():
            emb = prior(
                prompt=prompt_text,
                num_inference_steps=int(num_steps),
                num_images_per_prompt=1,
                generator=gen_fb,
            ).image_embeds
        return emb.detach().to("cpu", dtype=torch.float32).contiguous(), f"{fallback_dev}_generator_fallback"


def _extract_prior_text_embeds(prior: Any, prompt_text: str, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Reproduce `Encode_Kand22.get_text_embeds` using `prior.tokenizer` & `prior.text_encoder`."""
    tok_out = prior.tokenizer(
        [prompt_text],
        padding="max_length",
        max_length=int(prior.tokenizer.model_max_length),
        truncation=True,
        return_tensors="pt",
    )
    attn_sum = int(tok_out["attention_mask"].sum().item())
    te_dev = next(prior.text_encoder.parameters()).device if hasattr(prior.text_encoder, "parameters") else device
    in_ids = tok_out["input_ids"].to(te_dev)
    attn_mask = tok_out["attention_mask"].to(te_dev)
    with torch.no_grad():
        try:
            enc_out = prior.text_encoder(input_ids=in_ids, attention_mask=attn_mask)
        except TypeError:
            enc_out = prior.text_encoder(in_ids)
    text_emb = enc_out.text_embeds.detach().to("cpu", dtype=torch.float32).contiguous()
    last_hidden = enc_out.last_hidden_state.detach().to("cpu", dtype=torch.float32).contiguous()
    return last_hidden, text_emb, attn_sum


def run_t055b_prepare_prior(
    *,
    task_dir: Path,
    device: str = "cuda:0",
    hf_cache_dir: Path | None = None,
    hardware_profile: str = "local_rtx5080_laptop",
    pipeline_factory: Callable[[], Mapping[str, Any]] | None = None,
    query_fn: Callable[[], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Phase A: compute & persist exact legacy Cell 15 negative_image_embeds + 5 prompt Prior embeds."""
    task_dir = Path(task_dir).resolve()
    work_dir = task_dir / "work"
    receipts_dir = task_dir / "receipts"
    work_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    is_synthetic = pipeline_factory is not None
    dev = torch.device("cpu" if is_synthetic else device)
    eff_hf = hf_cache_dir or t051_core.default_hf_transformers_cache_dir()

    if not is_synthetic:
        if hardware_profile not in HARDWARE_PROFILES:
            raise T055BError(f"Unknown hardware_profile={hardware_profile}")
        prof = HARDWARE_PROFILES[hardware_profile]
        snap = (query_fn or query_local_rtx5080_snapshot)()
        if float(snap["gpu_temp_c"]) >= float(prof["launch_temp_lt_c"]):
            raise T055BError(f"GPU temp {snap['gpu_temp_c']}C >= start gate {prof['launch_temp_lt_c']}C")
        free_vram_mib = float(snap.get("memory_free_mib", snap.get("free_vram_mib", 0.0)))
        if free_vram_mib < 6144.0:
            raise T055BError(f"Free VRAM {free_vram_mib} MiB < 6144 MiB for K22 Prior")

    def _reset_peak() -> None:
        if dev.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(dev):
                torch.cuda.reset_peak_memory_stats(dev)

    _reset_peak()
    hooks = pipeline_factory() if is_synthetic else None
    prior = hooks["load_prior"]() if hooks is not None else _load_real_k22_prior_only(hf_cache_dir=eff_hf, device=dev)
    loaded_mib = _cuda_allocated_mib(dev)

    npz_dict: dict[str, np.ndarray] = {}
    prompt_receipts: dict[str, Any] = {}
    prior_calls_used = 0
    gen_modes: set[str] = set()

    try:
        # 1) Historical Cell 15 NEGATIVE_PROMPT via prompt=NEGATIVE_PROMPT -> .image_embeds
        neg_f32, neg_gen_mode = _run_prior_unclip_with_legacy_seed(
            prior,
            HISTORICAL_NEGATIVE_PROMPT,
            num_steps=HISTORICAL_PRIOR_STEPS,
            seed=HISTORICAL_PRIOR_SEED,
            fallback_dev=dev.type,
        )
        prior_calls_used += 1
        gen_modes.add(neg_gen_mode)
        neg_f16 = neg_f32.to(dtype=torch.float16).contiguous()
        npz_dict["negative_image_embeds"] = neg_f16.numpy()

        # 2) All 5 historical prompts
        for pspec in HISTORICAL_PROMPTS:
            pid = str(pspec["prompt_id"])
            ptext = str(pspec["prompt"])
            unclip_f32, g_mode = _run_prior_unclip_with_legacy_seed(
                prior,
                ptext,
                num_steps=HISTORICAL_PRIOR_STEPS,
                seed=HISTORICAL_PRIOR_SEED,
                fallback_dev=dev.type,
            )
            prior_calls_used += 1
            gen_modes.add(g_mode)
            th_f32, te_f32, attn_sum = _extract_prior_text_embeds(prior, ptext, device=dev)

            npz_dict[f"unclip_emb_{pid}"] = unclip_f32.numpy().astype(np.float32)
            npz_dict[f"text_hidden_{pid}"] = th_f32.numpy().astype(np.float32)
            npz_dict[f"text_emb_{pid}"] = te_f32.numpy().astype(np.float32)

            prompt_receipts[pid] = {
                "prompt_sha256": sha256_bytes(ptext.encode("utf-8")),
                "tokenizer_attention_mask_sum": int(attn_sum),
                "unclip_emb_sha256": sha256_bytes(npz_dict[f"unclip_emb_{pid}"].tobytes()),
                "unclip_emb_norm": float(torch.linalg.vector_norm(unclip_f32).item()),
                "text_emb_norm": float(torch.linalg.vector_norm(te_f32).item()),
                "text_hidden_norm": float(torch.linalg.vector_norm(th_f32).item()),
                "generator_mode": g_mode,
            }

        peak_mib = _cuda_peak_allocated_mib(dev)
    finally:
        if hooks is not None and "unload_prior" in hooks:
            hooks["unload_prior"](prior)
        else:
            try:
                prior.to("cpu")
            except Exception:
                pass
        del prior
        post_unload_mib = flush_gpu_memory(dev)

    if not is_synthetic and dev.type == "cuda" and post_unload_mib >= MAX_POST_PHASE_RESIDUAL_MIB:
        raise T055BError(f"Prior GPU memory failed to unload <{MAX_POST_PHASE_RESIDUAL_MIB} MiB: {post_unload_mib}")
    if prior_calls_used != PRIOR_CALLS_EXPECTED:
        raise T055BError(f"Expected {PRIOR_CALLS_EXPECTED} prior calls, got {prior_calls_used}")

    npz_path = work_dir / "t055b_prior_embeds.npz"
    npz_tmp = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez(npz_tmp, **{k: npz_dict[k] for k in sorted(npz_dict.keys())})
    npz_tmp.replace(npz_path)
    npz_sha = sha256_file(npz_path)

    rec_doc = {
        "schema": T055B_PRIOR_RECEIPT_SCHEMA,
        "generated_at_utc": _utc_now(),
        "zero_training_updates": True,
        "prior_calls_used": int(prior_calls_used),
        "prior_num_inference_steps": HISTORICAL_PRIOR_STEPS,
        "prior_seed": HISTORICAL_PRIOR_SEED,
        "prior_guidance_scale": HISTORICAL_PRIOR_GUIDANCE,
        "negative_prompt_text": HISTORICAL_NEGATIVE_PROMPT,
        "negative_prompt_sha256": sha256_bytes(HISTORICAL_NEGATIVE_PROMPT.encode("utf-8")),
        "negative_prompt_semantics": "encoders_k22_get_unclip_embeds_prompt_argument_image_embeds",
        "negative_image_embeds_sha256": sha256_bytes(npz_dict["negative_image_embeds"].tobytes()),
        "negative_image_embeds_norm": float(np.linalg.norm(npz_dict["negative_image_embeds"].astype(np.float32))),
        "generator_modes_observed": sorted(gen_modes),
        "prior_embeds_npz_relpath": "work/t055b_prior_embeds.npz",
        "prior_embeds_npz_sha256": npz_sha,
        "gpu_memory": {
            "loaded_allocated_mib": loaded_mib,
            "peak_allocated_mib": peak_mib,
            "post_unload_allocated_mib": post_unload_mib,
        },
        "prompts": prompt_receipts,
    }
    rec_path = receipts_dir / "t055b_prior_embeds_receipt.json"
    atomic_write_json(rec_path, rec_doc)
    return rec_doc


def run_t055b_check_config(
    *,
    task_dir: Path,
    owner_signed_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed CPU config, Prior embeds, NPZ & Owner manifest check for T055-B."""
    task_dir = Path(task_dir).resolve()
    plan_path = task_dir / "receipts" / "t055b_render_plan.json"
    prior_rec_path = task_dir / "receipts" / "t055b_prior_embeds_receipt.json"
    abi_path = task_dir / "receipts" / "t055b_decoder_abi_768_audit.json"
    npz_path = task_dir / "work" / "t055b_precomputed_latents_768.npz"
    diag_path = task_dir / "receipts" / "t055b_latent_diagnostics.json"
    gf_path = task_dir / "receipts" / "t055b_geofeedback_semantic_comparison.json"

    for req in (plan_path, prior_rec_path, abi_path, npz_path, diag_path, gf_path):
        if not req.is_file():
            raise T055BError(f"Missing required T055-B prepared artifact: {req}")

    load_and_verify_prior_embeds(task_dir)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    abi = json.loads(abi_path.read_text(encoding="utf-8"))

    if not plan.get("all_fixtures_ok") or not plan.get("zero_training_updates"):
        raise T055BError("T055-B plan fixture/zero-update gate is not satisfied")
    custody = plan.get("custody", {})
    if (
        custody.get("reserve23_opened") is not False
        or custody.get("heldout50_opened") is not False
        or custody.get("excluded13_opened") is not False
    ):
        raise T055BError("Split custody violation in t055b_render_plan.json")

    planned = int(plan.get("planned_decoder_calls", -1))
    jobs = list(plan.get("render_jobs", []))
    if planned <= 0 or planned > MAX_DECODER_CALLS_CEILING or len(jobs) != planned:
        raise T055BError(f"Decoder call ceiling invalid: planned={planned}, jobs={len(jobs)}")
    if str(plan.get("negative_prompt_sha256", "")) != sha256_bytes(HISTORICAL_NEGATIVE_PROMPT.encode("utf-8")):
        raise T055BError("Negative prompt SHA mismatch in render plan")

    if (
        int(abi.get("height", -1)) != DECODER_HEIGHT
        or int(abi.get("width", -1)) != DECODER_WIDTH
        or int(abi.get("num_inference_steps", -1)) != DECODER_NUM_INFERENCE_STEPS
        or list(abi.get("latent_shape", [])) != [1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH]
    ):
        raise T055BError("Decoder 768x768 ABI audit mismatch")

    act_npz_sha = sha256_file(npz_path)
    if act_npz_sha != str(plan.get("precomputed_latents_npz_sha256", "")):
        raise T055BError("Precomputed latents NPZ SHA-256 mismatch")

    with np.load(npz_path, allow_pickle=False) as npz:
        if "negative_image_embeds" not in npz:
            raise T055BError("Missing negative_image_embeds in precomputed NPZ")
        for job in jobs:
            ek = str(job["embed_npz_key"])
            ik = str(job["init_latent_npz_key"])
            if ek not in npz or ik not in npz:
                raise T055BError(f"Missing NPZ key for job {job['job_id']}")
            e_arr = np.asarray(npz[ek], dtype=np.float32)
            i_arr = np.asarray(npz[ik], dtype=np.float16)
            if e_arr.shape != (1, EMBED_DIM) or not np.all(np.isfinite(e_arr)):
                raise T055BError(f"Corrupt embedding {ek}")
            if i_arr.shape != (1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH) or not np.all(np.isfinite(i_arr)):
                raise T055BError(f"Corrupt init latent {ik}")

    manifest_sha = None
    if owner_signed_manifest_path is not None:
        mp = Path(owner_signed_manifest_path).resolve()
        if not mp.is_file():
            raise T055AuthorizationError(f"Missing owner signed manifest: {mp}")
        manifest_sha = sha256_file(mp)
        m_doc = json.loads(mp.read_text(encoding="utf-8"))
        if (
            m_doc.get("schema") != T055B_MANIFEST_SCHEMA
            or m_doc.get("zero_optimizer_updates") is not True
            or m_doc.get("reserve23_sealed") is not True
            or m_doc.get("heldout50_sealed") is not True
            or m_doc.get("excluded13_sealed") is not True
            or not str(m_doc.get("nonce", "")).strip()
            or not str(m_doc.get("owner_signoff_id", "")).strip()
        ):
            raise T055AuthorizationError("Owner signed manifest schema/custody fields invalid")
        if str(m_doc.get("render_plan_sha256", "")) != sha256_file(plan_path):
            raise T055AuthorizationError("Owner signed manifest render_plan_sha256 mismatch")
        if str(m_doc.get("precomputed_latents_npz_sha256", "")) != act_npz_sha:
            raise T055AuthorizationError("Owner signed manifest precomputed_latents_npz_sha256 mismatch")

    return {
        "ok": True,
        "schema_version": T055B_RUNNER_SCHEMA,
        "planned_decoder_calls": planned,
        "render_plan_sha256": sha256_file(plan_path),
        "precomputed_latents_npz_sha256": act_npz_sha,
        "prior_embeds_receipt_sha256": sha256_file(prior_rec_path),
        "owner_signed_manifest_sha256": manifest_sha,
    }


def _collect_economy_receipt_and_derivatives(
    *,
    task_dir: Path,
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    """Generate GIFs & contact sheets strictly for complete prompts and emit artifact economy receipt."""
    task_dir = Path(task_dir).resolve()
    frames_root = task_dir / "frames"
    gifs_root = task_dir / "gifs"
    sheets_root = task_dir / "sheets"
    traj_manifests = plan["trajectory_manifests"]

    gif_exports: list[dict[str, Any]] = []
    sheet_exports: list[dict[str, Any]] = []
    completed_prompts: list[str] = []
    pending_prompts: list[str] = []
    manifest_reused_slots_completed = 0

    for pspec in HISTORICAL_PROMPTS:
        pid = str(pspec["prompt_id"])
        pm = traj_manifests[pid]
        contiguous_arms = ("s1_s42_indep", "arm_a_s42_indep", "arm_a_s42_rec_fixed", "arm_b_s42_indep", "arm_b_s42_rec_fixed")

        arm_imgs: dict[str, list[Image.Image]] = {}
        all_main_ready = True
        for arm_name in contiguous_arms:
            frames_meta = pm[arm_name]["frames"]
            imgs_here: list[Image.Image] = []
            for fmeta in frames_meta:
                im = _try_load_valid_existing_png(task_dir / str(fmeta["png_relpath"]), expect_exact_decoder_dims=True)
                if im is None:
                    all_main_ready = False
                    break
                imgs_here.append(im)
            if not all_main_ready:
                break
            arm_imgs[arm_name] = imgs_here

        if not all_main_ready:
            pending_prompts.append(pid)
            continue

        completed_prompts.append(pid)
        for arm_name in contiguous_arms:
            for fmeta in pm[arm_name]["frames"]:
                if fmeta.get("reused_from"):
                    manifest_reused_slots_completed += 1
            gif_path = gifs_root / f"{pid}_s{DECODER_SEED_MAIN}_{arm_name}.gif"
            gif_ok, mp4_ok = _export_sequence_gif_and_mp4(
                frames_rgb=arm_imgs[arm_name],
                gif_path=gif_path,
                mp4_path=None,  # Permanent policy: zero automatic MP4 alongside GIF
                fps=2.0,
            )
            if mp4_ok:
                raise T055BError("Unexpected auto-MP4 creation violated visual economy policy")
            if gif_ok:
                gif_exports.append(
                    {
                        "prompt_id": pid,
                        "condition": arm_name,
                        "gif_relpath": str(gif_path.relative_to(task_dir)).replace("\\", "/"),
                        "frame_count": len(arm_imgs[arm_name]),
                        "bytes": int(gif_path.stat().st_size),
                    }
                )

        # Meaningful overview contact sheet (5 regimes x 6 ordinals)
        overview_path = sheets_root / f"{pid}_s{DECODER_SEED_MAIN}_overview_ordered.png"
        row_specs = [
            ("Stage1 Indep", arm_imgs["s1_s42_indep"]),
            ("ArmA Indep", arm_imgs["arm_a_s42_indep"]),
            ("ArmA RecFixed", arm_imgs["arm_a_s42_rec_fixed"]),
            ("ArmB Indep", arm_imgs["arm_b_s42_indep"]),
            ("ArmB RecFixed", arm_imgs["arm_b_s42_rec_fixed"]),
        ]
        _make_contact_sheet(
            title=f"STC-T055-B {pid} | K22 768x768 s={DECODER_SEED_MAIN} | {pspec['prompt'][:60]}",
            row_specs=row_specs,
            col_headers=[f"p={P_GRID[o]:.1f}" for o in ORDINALS],
            out_path=overview_path,
            tile_sz=192,
        )
        sheet_exports.append(
            {
                "prompt_id": pid,
                "sheet_type": "overview_ordered",
                "sheet_relpath": str(overview_path.relative_to(task_dir)).replace("\\", "/"),
                "bytes": int(overview_path.stat().st_size),
            }
        )

        # Meaningful sparse GeoFeedback panel (NO interpolated GIF!) when all 4 sparse PNGs exist
        if bool(pspec["sparse_geofeedback"]):
            gf_arms = ("arm_a_s42_rec_geofeedback", "arm_b_s42_rec_geofeedback")
            gf_imgs: dict[str, list[Image.Image]] = {}
            gf_ready = True
            for gname in gf_arms:
                loaded_list: list[Image.Image] = []
                for fmeta in pm[gname]["frames"]:
                    im = _try_load_valid_existing_png(task_dir / str(fmeta["png_relpath"]), expect_exact_decoder_dims=True)
                    if im is None:
                        gf_ready = False
                        break
                    loaded_list.append(im)
                if not gf_ready:
                    break
                gf_imgs[gname] = loaded_list
            if gf_ready:
                for gname in gf_arms:
                    for fmeta in pm[gname]["frames"]:
                        if fmeta.get("reused_from"):
                            manifest_reused_slots_completed += 1
                panel_path = sheets_root / f"{pid}_s{DECODER_SEED_MAIN}_sparse_geofeedback_panel.png"
                sparse_cols = [0, 1, 3, 5]
                panel_rows = [
                    ("ArmA RecFixed", [arm_imgs["arm_a_s42_rec_fixed"][i] for i in sparse_cols]),
                    ("ArmA GeoFB(anc)", gf_imgs["arm_a_s42_rec_geofeedback"]),
                    ("ArmB RecFixed", [arm_imgs["arm_b_s42_rec_fixed"][i] for i in sparse_cols]),
                    ("ArmB GeoFB(anc)", gf_imgs["arm_b_s42_rec_geofeedback"]),
                ]
                _make_contact_sheet(
                    title=f"STC-T055-B {pid} | Sparse GeoFeedback Panel (No Interpolated GIF)",
                    row_specs=panel_rows,
                    col_headers=["p=0.0 (z0)", "p=0.2 (shared)", "p=0.6", "p=1.0"],
                    out_path=panel_path,
                    tile_sz=192,
                )
                sheet_exports.append(
                    {
                        "prompt_id": pid,
                        "sheet_type": "sparse_geofeedback_panel",
                        "sheet_relpath": str(panel_path.relative_to(task_dir)).replace("\\", "/"),
                        "bytes": int(panel_path.stat().st_size),
                    }
                )

    # Repeatability checks across saved pairs
    repeat_checks: list[dict[str, Any]] = []
    jobs_by_id = {str(j["job_id"]): j for j in plan["render_jobs"]}
    for j in plan["render_jobs"]:
        rep_target = j.get("is_repeat_of")
        if not rep_target:
            continue
        p_rep = task_dir / str(j["output_png_relpath"])
        p_orig = task_dir / str(jobs_by_id[str(rep_target)]["output_png_relpath"])
        im_rep = _try_load_valid_existing_png(p_rep, expect_exact_decoder_dims=True)
        im_orig = _try_load_valid_existing_png(p_orig, expect_exact_decoder_dims=True)
        if im_rep is None or im_orig is None:
            continue
        arr_r = np.asarray(im_rep, dtype=np.int16)
        arr_o = np.asarray(im_orig, dtype=np.int16)
        max_abs = int(np.max(np.abs(arr_r - arr_o)))
        repeat_checks.append(
            {
                "prompt_id": str(j["prompt_id"]),
                "job_id": str(j["job_id"]),
                "repeat_of": str(rep_target),
                "max_pixel_abs_diff": max_abs,
                "sha256_equal": sha256_file(p_rep) == sha256_file(p_orig),
            }
        )

    all_raw_pngs = sorted(frames_root.rglob("*.png")) if frames_root.is_dir() else []
    all_gifs = sorted(gifs_root.rglob("*.gif")) if gifs_root.is_dir() else []
    all_sheets = sorted(sheets_root.rglob("*.png")) if sheets_root.is_dir() else []
    all_mp4s = sorted(task_dir.rglob("*.mp4"))
    if len(all_mp4s) != 0:
        raise T055BError(f"Auto-MP4 files forbidden under Visual Artifact Economy Policy: {all_mp4s}")

    receipt = {
        "schema": "stage-a-t055b-visual-artifact-economy-receipt-v1",
        "generated_at_utc": _utc_now(),
        "policy_enforced": True,
        "unique_raw_png_count": len(all_raw_pngs),
        "unique_raw_png_bytes": sum(int(p.stat().st_size) for p in all_raw_pngs),
        "gif_count": len(all_gifs),
        "gif_bytes": sum(int(p.stat().st_size) for p in all_gifs),
        "contact_sheet_count": len(all_sheets),
        "contact_sheet_bytes": sum(int(p.stat().st_size) for p in all_sheets),
        "mp4_count": len(all_mp4s),
        "manifest_reused_slots_completed": int(manifest_reused_slots_completed),
        "completed_prompts": completed_prompts,
        "pending_prompts": pending_prompts,
        "gif_exports": gif_exports,
        "sheet_exports": sheet_exports,
        "repeatability_checks": repeat_checks,
    }
    atomic_write_json(task_dir / "receipts" / "t055b_visual_artifact_economy_receipt.json", receipt)
    atomic_write_json(
        task_dir / "receipts" / "t055b_repeatability_checks.json",
        {"schema": "stage-a-t055b-repeatability-checks-v1", "checks": repeat_checks},
    )
    return receipt


def run_t055b_visual_execution(
    *,
    task_dir: Path,
    owner_signed_manifest_path: Path | None,
    nonce: str,
    owner_decoder_authorized: bool = False,
    hardware_profile: str = "local_rtx5080_laptop",
    device: str = "cuda:0",
    hf_cache_dir: Path | None = None,
    heartbeat_path: Path | None = None,
    prompt_filter: Sequence[str] | None = None,
    resume_existing: bool = True,
    max_decoder_calls: int = MAX_DECODER_CALLS_CEILING,
    proactive_pause_temp_c: float = 72.0,
    proactive_resume_temp_c: float = 66.0,
    query_fn: Callable[[], Mapping[str, Any]] | None = None,
    pipeline_factory: Callable[[], Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Resumable Phase B K22 768x768 decoding with single-copy PNGs and visual artifact economy."""
    task_dir = Path(task_dir).resolve()
    receipts_dir = task_dir / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    is_synthetic = pipeline_factory is not None
    if not is_synthetic:
        if not owner_decoder_authorized:
            raise T055AuthorizationError("Missing --owner-decoder-authorized flag")
        if owner_signed_manifest_path is None:
            raise T055AuthorizationError("Missing --owner-signed-manifest")
    if hardware_profile not in HARDWARE_PROFILES:
        raise T055BError(f"Unknown hardware_profile={hardware_profile}")

    chk = run_t055b_check_config(task_dir=task_dir, owner_signed_manifest_path=owner_signed_manifest_path)
    plan = json.loads((receipts_dir / "t055b_render_plan.json").read_text(encoding="utf-8"))
    prior_rec = json.loads((receipts_dir / "t055b_prior_embeds_receipt.json").read_text(encoding="utf-8"))
    npz_path = task_dir / "work" / "t055b_precomputed_latents_768.npz"

    valid_pids = set(prompt_spec_map().keys())
    selected_pids: set[str] | None = None
    if prompt_filter:
        selected_pids = set()
        for tok in prompt_filter:
            for item in str(tok).split(","):
                item = item.strip()
                if item:
                    if item not in valid_pids:
                        raise T055BError(f"Unknown prompt_id in --prompt-filter: {item}")
                    selected_pids.add(item)
        if not selected_pids:
            selected_pids = None

    eff_max_calls = min(int(max_decoder_calls), MAX_DECODER_CALLS_CEILING)
    dev = torch.device("cpu" if is_synthetic else device)
    eff_hf = hf_cache_dir or t051_core.default_hf_transformers_cache_dir()
    eff_query = query_fn or (query_local_rtx5080_snapshot if (not is_synthetic and hardware_profile == "local_rtx5080_laptop") else None)
    hb_reader: ThermalHeartbeatReader | None = None
    if heartbeat_path is not None:
        raw_tcfg = json.loads(Path(DEFAULT_THERMAL_CFG_PATH).read_text(encoding="utf-8"))
        eff_tcfg = apply_wp1_hardware_profile(raw_tcfg, hardware_profile=hardware_profile)
        hb_reader = ThermalHeartbeatReader(heartbeat_path, eff_tcfg)

    ledger = T055LaunchLedger(receipts_dir / "t055b_launch_ledger_v1.json", max_launches=MAX_ACTUAL_GPU_LAUNCHES_T055B)
    ledger.reserve(
        nonce,
        hardware_profile=hardware_profile,
        manifest_sha256=str(chk["owner_signed_manifest_sha256"] or "synthetic"),
    )

    stop_state = {"requested": False, "reason": None}
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_stop_signal(signum: int, _frame: Any) -> None:
        stop_state["requested"] = True
        stop_state["reason"] = f"SIGNAL_{signum}"

    signal.signal(signal.SIGTERM, _on_stop_signal)
    signal.signal(signal.SIGINT, _on_stop_signal)

    decoded_calls_used = 0
    resumed_existing_target = 0
    resumed_existing_global = 0
    thermal_pacing_events = 0
    thermal_pacing_sec = 0.0
    thermal_pacing_cap_events = 0
    status_final = "COMPLETED"
    jsonl_path = receipts_dir / "t055b_render_progress.jsonl"
    summary_path = receipts_dir / "t055b_execution_summary.json"
    render_rows: list[dict[str, Any]] = []
    gpu_phases: dict[str, Any] = {
        "prior_calls_in_run_visual": 0,
        "phase_b_decoder_loaded_allocated_mib": 0.0,
        "phase_b_peak_allocated_mib": 0.0,
        "phase_b_post_unload_allocated_mib": 0.0,
        "decoder_movq_scale_factor_verified": None,
    }

    def _reset_peak() -> None:
        if dev.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(dev):
                torch.cuda.reset_peak_memory_stats(dev)

    all_jobs = list(plan["render_jobs"])

    try:
        if hb_reader is not None:
            hb_reader.read_fresh(phase="start", require_advance=False)

        with np.load(npz_path, allow_pickle=False) as npz:
            neg_emb_cpu = torch.from_numpy(np.asarray(npz["negative_image_embeds"], dtype=np.float16)).contiguous()

            # Pre-check how many PNGs already exist globally across the 130-job roster
            target_jobs: list[dict[str, Any]] = []
            for job in all_jobs:
                out_png = task_dir / str(job["output_png_relpath"])
                existing = _try_load_valid_existing_png(out_png, expect_exact_decoder_dims=True) if resume_existing else None
                in_filter = (selected_pids is None) or (str(job["prompt_id"]) in selected_pids)
                if existing is not None:
                    resumed_existing_global += 1
                    if in_filter:
                        resumed_existing_target += 1
                        render_rows.append(
                            {
                                "job_id": str(job["job_id"]),
                                "prompt_id": str(job["prompt_id"]),
                                "block": str(job["block"]),
                                "condition": str(job["condition"]),
                                "ord": int(job["ord"]),
                                "p": float(job["p"]),
                                "seed": int(job["seed"]),
                                "status": "RESUMED_EXISTING",
                                "png_relpath": str(job["output_png_relpath"]),
                                "png_sha256": sha256_file(out_png),
                            }
                        )
                elif in_filter:
                    target_jobs.append(job)

            if target_jobs:
                _reset_peak()
                hooks = pipeline_factory() if is_synthetic else None
                decoder = hooks["load_decoder"]() if hooks is not None else _load_real_k22_decoder_only(hf_cache_dir=eff_hf, device=dev)
                gpu_phases["phase_b_decoder_loaded_allocated_mib"] = _cuda_allocated_mib(dev)
                movq_sf = int(getattr(decoder, "movq_scale_factor", MOVQ_SCALE_FACTOR))
                if (DECODER_HEIGHT // movq_sf, DECODER_WIDTH // movq_sf) != (LATENT_HEIGHT, LATENT_WIDTH):
                    raise T055BError(f"Decoder movq_scale_factor={movq_sf} mismatches 768x768 latent")
                gpu_phases["decoder_movq_scale_factor_verified"] = movq_sf
                neg_emb_dev = neg_emb_cpu.to(device=dev, dtype=torch.float16)

                try:
                    for job in target_jobs:
                        if stop_state["requested"]:
                            status_final = f"INTERRUPTED_{stop_state['reason']}"
                            break
                        if (resumed_existing_global + decoded_calls_used) >= MAX_DECODER_CALLS_CEILING or decoded_calls_used >= eff_max_calls:
                            raise T055BError(
                                f"Decoder ceiling hit: global={resumed_existing_global}+{decoded_calls_used}/{MAX_DECODER_CALLS_CEILING}"
                            )

                        snap = hb_reader.read_fresh(phase="loop", require_advance=False) if hb_reader is not None else (eff_query() if eff_query is not None else None)
                        if hardware_profile == "local_rtx5080_laptop" and snap is not None and float(snap["gpu_temp_c"]) >= float(proactive_pause_temp_c):
                            thermal_pacing_events += 1
                            cool_t0 = time.monotonic()
                            while float(snap["gpu_temp_c"]) > float(proactive_resume_temp_c):
                                if stop_state["requested"] or (time.monotonic() - cool_t0) >= 90.0:
                                    thermal_pacing_cap_events += 1
                                    break
                                sleep_fn(1.0)
                                snap = hb_reader.read_fresh(phase="loop", require_advance=False) if hb_reader is not None else (eff_query() if eff_query is not None else snap)
                            thermal_pacing_sec += max(0.0, time.monotonic() - cool_t0)
                            if stop_state["requested"]:
                                status_final = f"INTERRUPTED_{stop_state['reason']}"
                                break

                        d_seed = int(job["seed"])
                        random.seed(d_seed)
                        np.random.seed(d_seed)
                        torch.manual_seed(d_seed)
                        if dev.type == "cuda":
                            torch.cuda.manual_seed_all(d_seed)
                        d_gen = torch.Generator(device=dev.type if dev.type == "cuda" else "cpu").manual_seed(d_seed)

                        emb_t = torch.from_numpy(np.asarray(npz[str(job["embed_npz_key"])], dtype=np.float32)).to(
                            device=dev, dtype=torch.float16
                        )
                        init_t = torch.from_numpy(np.asarray(npz[str(job["init_latent_npz_key"])], dtype=np.float16)).to(
                            device=dev, dtype=torch.float16
                        )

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
                        decoded_calls_used += 1

                        out_png = task_dir / str(job["output_png_relpath"])
                        out_png.parent.mkdir(parents=True, exist_ok=True)
                        tmp_png = out_png.with_suffix(".png.tmp")
                        out_img.save(tmp_png, format="PNG")
                        tmp_png.replace(out_png)
                        out_sha = sha256_file(out_png)

                        row = {
                            "job_id": str(job["job_id"]),
                            "prompt_id": str(job["prompt_id"]),
                            "block": str(job["block"]),
                            "condition": str(job["condition"]),
                            "ord": int(job["ord"]),
                            "p": float(job["p"]),
                            "seed": d_seed,
                            "status": "DECODED",
                            "png_relpath": str(job["output_png_relpath"]),
                            "png_sha256": out_sha,
                        }
                        render_rows.append(row)
                        with jsonl_path.open("a", encoding="utf-8") as jfh:
                            jfh.write(json.dumps({**row, "ts_utc": _utc_now()}, ensure_ascii=True) + "\n")

                    gpu_phases["phase_b_peak_allocated_mib"] = _cuda_peak_allocated_mib(dev)
                finally:
                    del neg_emb_dev
                    if hooks is not None and "unload_decoder" in hooks:
                        hooks["unload_decoder"](decoder)
                    else:
                        try:
                            decoder.to("cpu")
                        except Exception:
                            pass
                    del decoder
                    gpu_phases["phase_b_post_unload_allocated_mib"] = flush_gpu_memory(dev)

            if not is_synthetic and dev.type == "cuda" and float(gpu_phases["phase_b_post_unload_allocated_mib"]) >= MAX_POST_PHASE_RESIDUAL_MIB:
                raise T055BError(
                    f"Decoder GPU memory failed to unload <{MAX_POST_PHASE_RESIDUAL_MIB} MiB: {gpu_phases['phase_b_post_unload_allocated_mib']}"
                )

        if selected_pids is not None and len(selected_pids) < len(HISTORICAL_PROMPTS) and status_final == "COMPLETED":
            status_final = "PARTIAL_SLICE_COMPLETED"

        _write_csv_atomic(
            receipts_dir / "t055b_render_metrics.csv",
            ("job_id", "prompt_id", "block", "condition", "ord", "p", "seed", "status", "png_relpath", "png_sha256"),
            render_rows,
        )
        economy_receipt = _collect_economy_receipt_and_derivatives(task_dir=task_dir, plan=plan)

        summary_doc = {
            "schema": T055B_RUNNER_SCHEMA,
            "generated_at_utc": _utc_now(),
            "status": status_final,
            "nonce": str(nonce),
            "hardware_profile": hardware_profile,
            "prompt_filter": sorted(selected_pids) if selected_pids is not None else "ALL",
            "resume_existing": bool(resume_existing),
            "prior_calls_used_in_prepare_prior": int(prior_rec["prior_calls_used"]),
            "prior_calls_used_in_run_visual": 0,
            "decoded_calls_this_launch": int(decoded_calls_used),
            "resumed_existing_target": int(resumed_existing_target),
            "resumed_existing_global_before_launch": int(resumed_existing_global),
            "total_completed_frames_on_disk": int(economy_receipt["unique_raw_png_count"]),
            "decoder_calls_ceiling": MAX_DECODER_CALLS_CEILING,
            "thermal_pacing_events": int(thermal_pacing_events),
            "thermal_pacing_sec": round(thermal_pacing_sec, 2),
            "thermal_pacing_cap_events": int(thermal_pacing_cap_events),
            "gpu_phases": gpu_phases,
            "economy_receipt": {
                "unique_raw_png_count": economy_receipt["unique_raw_png_count"],
                "gif_count": economy_receipt["gif_count"],
                "contact_sheet_count": economy_receipt["contact_sheet_count"],
                "mp4_count": economy_receipt["mp4_count"],
                "manifest_reused_slots_completed": economy_receipt["manifest_reused_slots_completed"],
                "completed_prompts": economy_receipt["completed_prompts"],
                "pending_prompts": economy_receipt["pending_prompts"],
            },
            "repeatability_checks": economy_receipt["repeatability_checks"],
            "custody": plan["custody"],
        }
        atomic_write_json(summary_path, summary_doc)
        ledger.finalize(
            nonce,
            status=status_final,
            decoded_calls=decoded_calls_used,
            summary_sha256=sha256_file(summary_path),
        )
        return summary_doc
    except Exception as exc:
        err_doc = {
            "schema": T055B_RUNNER_SCHEMA,
            "generated_at_utc": _utc_now(),
            "status": "ABORTED",
            "error": str(exc),
            "nonce": str(nonce),
            "decoded_calls_this_launch": int(decoded_calls_used),
            "gpu_phases": gpu_phases,
        }
        atomic_write_json(summary_path, err_doc)
        ledger.finalize(nonce, status="ABORTED", decoded_calls=decoded_calls_used, summary_sha256=sha256_file(summary_path))
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="STC-T055-B Historical Prompts Runner (v1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prior = sub.add_parser("prepare-prior")
    p_prior.add_argument("--task-dir", required=True)
    p_prior.add_argument("--device", default="cuda:0")
    p_prior.add_argument("--hardware-profile", default="local_rtx5080_laptop")
    p_prior.add_argument("--hf-cache-dir", default=None)

    p_plan = sub.add_parser("prepare-plan")
    p_plan.add_argument("--task-dir", required=True)

    p_chk = sub.add_parser("check-config")
    p_chk.add_argument("--task-dir", required=True)
    p_chk.add_argument("--owner-signed-manifest", default=None)

    p_run = sub.add_parser("run-visual")
    p_run.add_argument("--task-dir", required=True)
    p_run.add_argument("--owner-signed-manifest", required=True)
    p_run.add_argument("--nonce", required=True)
    p_run.add_argument("--owner-decoder-authorized", action="store_true")
    p_run.add_argument("--hardware-profile", default="local_rtx5080_laptop")
    p_run.add_argument("--device", default="cuda:0")
    p_run.add_argument("--hf-cache-dir", default=None)
    p_run.add_argument("--heartbeat-path", default=None)
    p_run.add_argument("--prompt-filter", action="append", default=None)
    p_run.add_argument("--no-resume-existing", action="store_true")
    p_run.add_argument("--max-decoder-calls", type=int, default=MAX_DECODER_CALLS_CEILING)

    args = parser.parse_args(argv)
    if args.cmd == "prepare-prior":
        out = run_t055b_prepare_prior(
            task_dir=Path(args.task_dir),
            device=str(args.device),
            hf_cache_dir=Path(args.hf_cache_dir) if args.hf_cache_dir else None,
            hardware_profile=str(args.hardware_profile),
        )
    elif args.cmd == "prepare-plan":
        out = build_t055b_prepare_and_plan(task_dir=Path(args.task_dir))
    elif args.cmd == "check-config":
        out = run_t055b_check_config(
            task_dir=Path(args.task_dir),
            owner_signed_manifest_path=Path(args.owner_signed_manifest) if args.owner_signed_manifest else None,
        )
    else:
        out = run_t055b_visual_execution(
            task_dir=Path(args.task_dir),
            owner_signed_manifest_path=Path(args.owner_signed_manifest),
            nonce=str(args.nonce),
            owner_decoder_authorized=bool(args.owner_decoder_authorized),
            hardware_profile=str(args.hardware_profile),
            device=str(args.device),
            hf_cache_dir=Path(args.hf_cache_dir) if args.hf_cache_dir else None,
            heartbeat_path=Path(args.heartbeat_path) if args.heartbeat_path else None,
            prompt_filter=args.prompt_filter,
            resume_existing=not bool(args.no_resume_existing),
            max_decoder_calls=int(args.max_decoder_calls),
        )
    print(json.dumps(out, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
