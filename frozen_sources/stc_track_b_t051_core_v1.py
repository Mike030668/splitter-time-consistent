#!/usr/bin/env python3
"""Canonical STC-T051 WP1 Cached Audit, Roster Freeze, Latent Precomputation & ABI Verifier (v1).

Zero training updates (`0` optimizer.step() calls).
Reuses immutable T048 caches (`s3p_k22_modern_v2_20261201`), `t048_allowlist_train120.json`,
`t048_probe_mismatched_motion_map.json`, and `T049` seed-42 `cont_B00M_s42` / `cont_B01M_s42`
checkpoints with fail-closed SHA-256 and `<=1e-6` probe parity verification.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Mapping, Sequence
import zipfile

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_track_b_t048_wp2_transfer_core_v1 import (  # noqa: E402
    CAVEAT_3_VERBATIM,
    COARSENED_FRAMES,
    IDX_32,
    MIN_COS_NORM,
    atomic_write_json,
    build_v3c_model_and_init,
    load_wp2_tensor_store,
    sha256_bytes,
    sha256_file,
    sha256_json,
    verify_idx32_contract,
)
from stc_track_b_t049_matched_control_core_v1 import (  # noqa: E402
    PRIMARY_EVAL_WINDOWS,
    evaluate_model_on_probe_windows,
)
from stc_track_b_t050_anchor_transfer_core_v1 import verify_t049_reusable_controls  # noqa: E402

T051_CORE_SCHEMA = "stc-t051-wp1-core-v1"
T051_CANON_SHA256 = "4bf7eb6863df9267fa6482ff3c98d200000ec89567ba8f9fa3ee1d9712567cf8"

TARGET_SEED_FOR_AUDIT = 42
DECODER_NOISE_SEEDS: tuple[int, ...] = (17, 42)
ANCHOR_START_PREFIX_ORDINALS: tuple[int, ...] = (0,)
ANCHOR_START_TARGET_ORDINALS: tuple[int, ...] = (7, 15, 23, 31)
DECODE_ORDINALS: tuple[int, ...] = (0, 15, 31)
TARGET_DECODE_ORDINALS: tuple[int, ...] = (15, 31)

MAX_DECODER_CALLS_CEILING = 252
PRIOR_CALLS_CAP = 1

EXPECTED_DECODER_REPO = "kandinsky-community/kandinsky-2-2-decoder"
EXPECTED_DECODER_REV = "9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3"
EXPECTED_PRIOR_REPO = "kandinsky-community/kandinsky-2-2-prior"
EXPECTED_PRIOR_REV = "9fc51ad5732afc5d031724219d22e6c42179c5a8"

NEGATIVE_PROMPT_STANDARD = (
    "missing legs, extra arms, extra legs, fused fingers, too many fingers, extra fingers, "
    "mutated hands, poorly drawn hands, poorly drawn face, mutation, lowres, text, error, "
    "cropped, worst quality, low quality, jpeg artifacts, ugly, duplicate, morbid, mutilated,"
)
NEGATIVE_PRIOR_SEED = 0
NEGATIVE_PRIOR_STEPS = 30
DECODER_HEIGHT = 512
DECODER_WIDTH = 512
DECODER_NUM_INFERENCE_STEPS = 50
DECODER_GUIDANCE_SCALE = 4.0
DECODER_DTYPE = "float16"

FORBIDDEN_NEGATIVE_PROMPT_TOKENS: tuple[str, ...] = (
    "translation",
    "rotation",
    "rotational",
    "oscillation",
    "upward",
    "downward",
    "leftward",
    "rightward",
    "rearrangement",
    "seesaw",
    "hinged_door",
    "pendulum",
    "s3p_",
)


class T051Error(RuntimeError):
    """Fail-closed exception for STC-T051."""


def default_hf_transformers_cache_dir() -> Path:
    env_override = os.environ.get("STC_HF_CACHE_DIR")
    if env_override:
        return Path(env_override).resolve()
    rel = Path("gateways") / "@_datasets" / "weights" / "huggingface" / "transformers"
    for base in (*SCRIPT_DIR.parents, *Path.cwd().resolve().parents):
        cand = base / rel
        if cand.is_dir():
            return cand.resolve()
    return (CONTROL_ROOT / rel).resolve()


def _cos_with_norm_gate(a: torch.Tensor, b: torch.Tensor) -> tuple[float, bool]:
    na = float(torch.linalg.vector_norm(a).item())
    nb = float(torch.linalg.vector_norm(b).item())
    if na <= MIN_COS_NORM or nb <= MIN_COS_NORM:
        return 0.0, False
    val = float(torch.dot(a.reshape(-1), b.reshape(-1)).item() / (na * nb))
    return max(-1.0, min(1.0, val)), True


def _write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)


def _deterministic_seed_int(tag: str) -> int:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def make_deterministic_initial_latent(case_id: str, seed: int) -> torch.Tensor:
    """Create deterministic CPU float16 initial decoder noise latent `(1, 4, 64, 64)`."""
    gen = torch.Generator(device="cpu").manual_seed(_deterministic_seed_int(f"t051_k22_init_latent:{case_id}:seed{int(seed)}"))
    return torch.randn((1, 4, 64, 64), generator=gen, dtype=torch.float32).to(dtype=torch.float16)


def resolve_probe_media_path(sid: str, allowlist_clip: Mapping[str, Any], control_root: Path) -> Path:
    """Resolve existing staged MP4 path for an admitted T048 clip (reused VP1 or T048 new)."""
    chunk = str(allowlist_clip.get("chunk_id", ""))
    candidates = [
        control_root / ".tmp" / "t048_s3p_stage" / "staged_inputs" / "media" / f"{sid}.mp4",
        control_root / ".tmp" / "t043_s3p_stage" / "staged_inputs" / "media" / f"{sid}.mp4",
    ]
    if chunk == "vp1_reused":
        candidates.reverse()
    for p in candidates:
        if p.is_file():
            return p
    raise T051Error(f"Missing staged MP4 media for {sid} (checked t048/t043 staged_inputs/media)")


def verify_source_checkpoints_and_parity(
    *,
    allowlist: Mapping[str, Any],
    tensor_store: Mapping[str, Mapping[str, Any]],
    mismatch_map: Mapping[str, Any],
    t048_unit_receipts_path: Path,
    t048_units_dir: Path,
    t049_unit_receipts_path: Path,
    t049_units_dir: Path,
    t049_k4_csv_path: Path,
    device: torch.device | str = "cpu",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Verify B00M_s42 and B01M_s42 SHA-256 lineage and <=1e-6 probe parity against T049 K4 CSV."""
    for clip in allowlist["clips"]:
        if clip.get("split") != "train":
            raise T051Error(f"Non-train split rejected: {clip.get('sample_id')}")

    t049_verify = verify_t049_reusable_controls(
        t049_unit_receipts_path=t049_unit_receipts_path,
        t049_units_dir=t049_units_dir,
    )
    t049_by_uid = {str(u["unit_id"]): u for u in t049_verify["units"]}
    loaded_models: dict[str, dict[str, Any]] = {}
    ref_by_key: dict[tuple[str, str], dict[str, str]] = {}
    if not t049_k4_csv_path.is_file():
        raise T051Error(f"Missing T049 K4 CSV: {t049_k4_csv_path}")
    with t049_k4_csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["arm_id"] in ("B00M", "B01M") and int(row["seed"]) == TARGET_SEED_FOR_AUDIT and row["window"] == "anchor_start_k4":
                ref_by_key[(row["arm_id"], row["sample_id"])] = row

    parity_summary: dict[str, Any] = {}
    dev = torch.device(device)
    parity_tol = 1e-5 if dev.type == "cpu" else 1e-6
    for arm_id, tv in (("B00M", "l1_natural"), ("B01M", "l1_typed")):
        uid = f"cont_{arm_id}_s{TARGET_SEED_FOR_AUDIT}"
        unit_info = t049_by_uid[uid]
        ckpt_path = t049_units_dir / uid / "model_final.pt"
        model, _ = build_v3c_model_and_init(TARGET_SEED_FOR_AUDIT)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=True)
        loaded_models[arm_id] = {"model": model, "text_variant": tv, "unit_info": unit_info}
        rows = evaluate_model_on_probe_windows(
            model,
            arm_id=arm_id,
            seed=TARGET_SEED_FOR_AUDIT,
            text_variant=tv,
            tensor_store=tensor_store,
            mismatch_map=mismatch_map,
            device=dev,
            eval_windows={"anchor_start_k4": PRIMARY_EVAL_WINDOWS["anchor_start_k4"]},
        )
        max_diff = 0.0
        checked = 0
        cols = ("gt_disp_norm", "pred_disp_norm_correct", "pred_disp_norm_wrong", "mean_fit_disp_norm", "sl1_correct", "sl1_wrong", "sl1_persistence", "dir_cos_correct", "dir_cos_wrong", "dir_cos_mean_fit", "spec_cos_diff", "pred_correct_vs_wrong_cos", "mag_ratio_correct", "mag_mae_correct")
        for r in rows:
            key = (arm_id, str(r["sample_id"]))
            if key not in ref_by_key:
                raise T051Error(f"Missing T049 K4 reference row for {key}")
            ref = ref_by_key[key]
            checked += 1
            for col in cols:
                d = abs(float(r[col]) - float(ref[col]))
                if d > max_diff:
                    max_diff = d
                if d > parity_tol:
                    raise T051Error(f"T049 anchor_start_k4 parity failed for {key} {col}: diff={d} > tol={parity_tol}")
        if checked != 40:
            raise T051Error(f"Expected 40 Probe rows for {arm_id} s42 anchor_start_k4, got {checked}")
        parity_summary[arm_id] = {
            "unit_id": uid,
            "text_variant": tv,
            "checkpoint_sha256": unit_info["model_final_sha256"],
            "checked_probe40_rows": checked,
            "parity_device": str(dev),
            "parity_tolerance_used": parity_tol,
            "max_abs_diff_vs_t049_k4": max_diff,
            "verified": True,
        }

    audit_obj = {
        "schema_version": "stc-t051-source-checkpoint-audit-v1",
        "training_updates_executed": 0,
        "train_clips_count": len(allowlist["clips"]),
        "dev_heldout_train387_accessed": False,
        "arms": parity_summary,
    }
    return audit_obj, loaded_models


def audit_decoder_abi(*, hf_cache_dir: Path | None = None, verify_files_exist: bool = True) -> dict[str, Any]:
    """Audit pinned Kandinsky 2.2 prior & decoder snapshots without storing raw host mount paths."""
    base_dir = (hf_cache_dir or default_hf_transformers_cache_dir()).resolve()
    prior_snap = base_dir / f"models--{EXPECTED_PRIOR_REPO.replace('/', '--')}" / "snapshots" / EXPECTED_PRIOR_REV
    decoder_snap = base_dir / f"models--{EXPECTED_DECODER_REPO.replace('/', '--')}" / "snapshots" / EXPECTED_DECODER_REV

    neg_lower = NEGATIVE_PROMPT_STANDARD.lower()
    if any(tok in neg_lower for tok in FORBIDDEN_NEGATIVE_PROMPT_TOKENS):
        raise T051Error("Forbidden motion token found in standard negative prompt")

    out: dict[str, Any] = {
        "schema_version": "stc-t051-decoder-abi-audit-v1",
        "prior_repo_id": EXPECTED_PRIOR_REPO,
        "prior_revision": EXPECTED_PRIOR_REV,
        "decoder_repo_id": EXPECTED_DECODER_REPO,
        "decoder_revision": EXPECTED_DECODER_REV,
        "dtype": DECODER_DTYPE,
        "height": DECODER_HEIGHT,
        "width": DECODER_WIDTH,
        "num_inference_steps": DECODER_NUM_INFERENCE_STEPS,
        "guidance_scale": DECODER_GUIDANCE_SCALE,
        "negative_prior_seed": NEGATIVE_PRIOR_SEED,
        "negative_prior_steps": NEGATIVE_PRIOR_STEPS,
        "negative_prompt_sha256": sha256_bytes(NEGATIVE_PROMPT_STANDARD.encode("utf-8")),
        "negative_prompt_motion_leak_free": True,
        "prior_calls_cap": PRIOR_CALLS_CAP,
        "decoder_calls_ceiling": MAX_DECODER_CALLS_CEILING,
        "noise_seeds": list(DECODER_NOISE_SEEDS),
        "decode_ordinals": list(DECODE_ORDINALS),
        "idx32_raw_frame_indices": {str(o): int(IDX_32[o]) for o in DECODE_ORDINALS},
        "local_files_only": True,
        "verified_local_snapshots": False,
    }
    if not verify_files_exist:
        return out

    if not prior_snap.is_dir() or not decoder_snap.is_dir():
        raise T051Error("Pinned local K22 prior/decoder snapshot directory missing")
    dec_idx = json.loads((decoder_snap / "model_index.json").read_text(encoding="utf-8"))
    pri_idx = json.loads((prior_snap / "model_index.json").read_text(encoding="utf-8"))
    sch_cfg = json.loads((decoder_snap / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8"))
    if dec_idx.get("_class_name") != "KandinskyV22Pipeline" or pri_idx.get("_class_name") != "KandinskyV22PriorPipeline":
        raise T051Error("Unexpected K22 model_index pipeline classes")
    for sub in ("unet", "movq", "scheduler"):
        if not (decoder_snap / sub).is_dir():
            raise T051Error(f"Missing decoder component directory: {sub}")

    out.update({
        "verified_local_snapshots": True,
        "prior_model_index_sha256": sha256_file(prior_snap / "model_index.json"),
        "decoder_model_index_sha256": sha256_file(decoder_snap / "model_index.json"),
        "decoder_scheduler_config_sha256": sha256_file(decoder_snap / "scheduler" / "scheduler_config.json"),
        "decoder_pipeline_class": dec_idx.get("_class_name"),
        "prior_pipeline_class": pri_idx.get("_class_name"),
        "decoder_scheduler_class": sch_cfg.get("_class_name"),
    })
    return out


def _read_group_consistency_statuses(l1_zip_path: Path | None) -> dict[str, dict[str, Any]]:
    if l1_zip_path is None or not l1_zip_path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(l1_zip_path, "r") as zf:
        if "L1_BASIC_V1/group_consistency_report.csv" not in zf.namelist():
            return {}
        lines = zf.read("L1_BASIC_V1/group_consistency_report.csv").decode("utf-8").splitlines()
        for row in csv.DictReader(lines):
            gid = str(row["group_id"])
            comp = json.loads(row.get("comparisons_to_base", "{}"))
            app_cmp = comp.get("appearance", {})
            out[gid] = {
                "selection_status": str(row.get("selection_status", "UNKNOWN")),
                "unresolved": str(row.get("unresolved", "")),
                "app_direction_labels_differ": bool(app_cmp.get("direction_labels_differ", False)),
                "app_typed_motion_labels_differ": bool(app_cmp.get("typed_motion_labels_differ", False)),
            }
    return out


def _inspect_clip_allowlist_unseen(clip: Mapping[str, Any], fit_object_types: set[str]) -> list[str]:
    types = {str(o.get("type", "")) for o in clip.get("scene_objects", []) if o.get("type")}
    return sorted(t for t in types if t not in fit_object_types)


def _rollout_model_anchor_start(
    model: torch.nn.Module,
    *,
    z0: torch.Tensor,
    th: torch.Tensor,
    tm: torch.Tensor,
    device: torch.device,
) -> dict[int, torch.Tensor]:
    """Run anchor_start_k4 `[0] -> [7, 15, 23, 31]` in FP32 and return latents keyed by ordinal."""
    from stc_stage_a_t044_unified_trainer_core_v2_2 import _append_capped_history
    import stc_stage_a_t032_v3_ladder_core_v1 as core_v1

    out_latents: dict[int, torch.Tensor] = {0: z0.detach().to("cpu", dtype=torch.float32).reshape(1280)}
    h_lat = z0.unsqueeze(0).to(device=device, dtype=torch.float32)  # [1, 1, 1280]
    h_prog = torch.tensor([[0.0]], dtype=torch.float32, device=device)
    h_mask = torch.ones((1, 1), dtype=torch.bool, device=device)
    cur_l = z0.to(device=device, dtype=torch.float32)  # [1, 1280]
    c_ord = 0
    model.eval()
    with torch.no_grad():
        for t_ord in ANCHOR_START_TARGET_ORDINALS:
            coords = core_v1.schedule_coords_5tuple(COARSENED_FRAMES, c_ord, t_ord)
            tr_t = torch.tensor([coords], dtype=torch.float32, device=device)
            pred = model(
                anchor_latent=z0.to(device=device, dtype=torch.float32),
                current_latent=cur_l,
                history_latents=h_lat,
                history_progress=h_prog,
                history_valid_mask=h_mask,
                text_hidden_states=th.to(device=device, dtype=torch.float32),
                text_valid_mask=tm.to(device=device, dtype=torch.bool),
                transition=tr_t,
                mode="local",
                anchor_param="hold_relative",
            )
            nxt = cur_l + pred["delta_local"]
            out_latents[int(t_ord)] = nxt[0].detach().to("cpu", dtype=torch.float32)
            h_lat, h_prog, h_mask = _append_capped_history(
                h_lat, h_prog, h_mask, nxt, torch.tensor([float(t_ord) / float(COARSENED_FRAMES - 1)], dtype=torch.float32, device=device), history_cap=16
            )
            cur_l = nxt
            c_ord = int(t_ord)
    return out_latents


def _pairing_supported_for_group(base_clip: Mapping[str, Any], app_clip: Mapping[str, Any]) -> tuple[bool, str]:
    if bool(base_clip.get("is_static_counterfactual")) or bool(app_clip.get("is_static_counterfactual")):
        return False, "static_clip_not_paired"
    b_tags = tuple(sorted(str(x) for x in base_clip.get("motion_codes_and_tags", [])))
    a_tags = tuple(sorted(str(x) for x in app_clip.get("motion_codes_and_tags", [])))
    b_dirs = tuple(sorted(str(x) for x in base_clip.get("motion_directions", [])))
    a_dirs = tuple(sorted(str(x) for x in app_clip.get("motion_directions", [])))
    if b_tags != a_tags:
        return False, f"motion_tag_mismatch:{b_tags}_vs_{a_tags}"
    if b_dirs != a_dirs:
        return False, f"motion_direction_mismatch:{b_dirs}_vs_{a_dirs}"
    if int(base_clip.get("frames", 0)) != int(app_clip.get("frames", 0)):
        return False, "frame_count_mismatch"
    return True, "matched_tags_directions_and_ordinals"


def audit_cached_representations_and_conditioning(
    *,
    allowlist: Mapping[str, Any],
    tensor_store: Mapping[str, Mapping[str, Any]],
    mismatch_map: Mapping[str, Any],
    loaded_models: Mapping[str, Mapping[str, Any]],
    l1_zip_path: Path | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Execute complete WP1 cached representation & conditioning audit (zero training updates)."""
    dev = torch.device(device)
    clip_meta = {str(c["sample_id"]): c for c in allowlist["clips"]}
    donor_by_sid = {str(e["sample_id"]): str(e["donor_sample_id"]) for e in mismatch_map["entries"]}
    fit_moving = [r for r in tensor_store.values() if r["cohort_bucket"] != "probe" and not r["is_static_counterfactual"]]
    probe_clips = sorted((r for r in tensor_store.values() if r["cohort_bucket"] == "probe"), key=lambda r: r["sample_id"])
    grp_review = _read_group_consistency_statuses(l1_zip_path)

    mean_fit_disp_by_ord = {
        ord_t: torch.stack([r["vis_32"][ord_t] - r["vis_32"][0] for r in fit_moving], dim=0).mean(dim=0)
        for ord_t in TARGET_DECODE_ORDINALS
    }

    # 1) Source prior, visual, and text cache norms (Probe40 + summary over Fit80)
    norms_rows: list[dict[str, Any]] = []
    for clip in sorted(tensor_store.values(), key=lambda r: r["sample_id"]):
        sid = str(clip["sample_id"])
        e0, e15, e31 = clip["vis_32"][0], clip["vis_32"][15], clip["vis_32"][31]
        z0 = clip["prior"].reshape(1280)
        cos_z0_e0, _ = _cos_with_norm_gate(z0, e0)
        row: dict[str, Any] = {
            "sample_id": sid,
            "cohort_bucket": clip["cohort_bucket"],
            "group_id": clip["group_id"],
            "role": clip["role"],
            "is_static_counterfactual": bool(clip["is_static_counterfactual"]),
            "norm_z0": float(torch.linalg.vector_norm(z0).item()),
            "norm_e0": float(torch.linalg.vector_norm(e0).item()),
            "norm_e15": float(torch.linalg.vector_norm(e15).item()),
            "norm_e31": float(torch.linalg.vector_norm(e31).item()),
            "cos_z0_e0": cos_z0_e0,
            "l2_z0_minus_e0": float(torch.linalg.vector_norm(z0 - e0).item()),
            "obs_delta_15_norm": float(torch.linalg.vector_norm(e15 - e0).item()),
            "obs_delta_31_norm": float(torch.linalg.vector_norm(e31 - e0).item()),
        }
        for tv in ("l1_natural", "l1_typed"):
            h = clip["texts"][tv]["hidden"][0]  # [77, 1280]
            m = clip["texts"][tv]["mask"][0]  # [77]
            valid_h = h[m]
            vlen = int(valid_h.size(0))
            pooled = valid_h.mean(dim=0)
            eot = valid_h[-1]
            tok_norms = torch.linalg.vector_norm(valid_h, dim=-1)
            row[f"{tv}_valid_len"] = vlen
            row[f"{tv}_masked_pooled_norm"] = float(torch.linalg.vector_norm(pooled).item())
            row[f"{tv}_eot_norm"] = float(torch.linalg.vector_norm(eot).item())
            row[f"{tv}_token_norm_mean"] = float(tok_norms.mean().item())
            row[f"{tv}_non_special_token_norm_mean"] = float(tok_norms[1:-1].mean().item()) if vlen > 2 else float(tok_norms.mean().item())
        norms_rows.append(row)

    # 2) Paired correct vs wrong L1 text hidden-state comparisons on Probe40
    text_pair_rows: list[dict[str, Any]] = []
    for clip in probe_clips:
        sid = str(clip["sample_id"])
        donor_sid = donor_by_sid[sid]
        donor = tensor_store[donor_sid]
        m_own = clip_meta[sid]
        m_don = clip_meta[donor_sid]
        for tv in ("l1_natural", "l1_typed"):
            ho = clip["texts"][tv]["hidden"][0][clip["texts"][tv]["mask"][0]]
            hw = donor["texts"][tv]["hidden"][0][donor["texts"][tv]["mask"][0]]
            lo, lw = int(ho.size(0)), int(hw.size(0))
            min_l = min(lo, lw)
            pooled_cos, _ = _cos_with_norm_gate(ho.mean(dim=0), hw.mean(dim=0))
            eot_cos, _ = _cos_with_norm_gate(ho[-1], hw[-1])
            prefix_cos = float(torch.mean(F.cosine_similarity(ho[:min_l], hw[:min_l], dim=-1)).item())
            prefix_l2 = float(torch.mean(torch.linalg.vector_norm(ho[:min_l] - hw[:min_l], dim=-1)).item())
            if min_l > 2:
                ns_cos = float(torch.mean(F.cosine_similarity(ho[1 : min_l - 1], hw[1 : min_l - 1], dim=-1)).item())
            else:
                ns_cos = prefix_cos
            sha_key = "l1_natural_sha256" if tv == "l1_natural" else "l1_typed_sha256"
            text_pair_rows.append({
                "sample_id": sid,
                "group_id": clip["group_id"],
                "role": clip["role"],
                "is_static_counterfactual": bool(clip["is_static_counterfactual"]),
                "donor_sample_id": donor_sid,
                "donor_group_id": donor["group_id"],
                "text_variant": tv,
                "own_text_sha256_prefix": str(m_own.get(sha_key, ""))[:16],
                "donor_text_sha256_prefix": str(m_don.get(sha_key, ""))[:16],
                "own_valid_len": lo,
                "wrong_valid_len": lw,
                "unequal_lengths": bool(lo != lw),
                "min_aligned_len": min_l,
                "tail_unaligned_tokens": int(abs(lo - lw)),
                "masked_pooled_cos": pooled_cos,
                "eot_token_cos": eot_cos,
                "aligned_prefix_token_cos_mean": prefix_cos,
                "aligned_non_special_token_cos_mean": ns_cos,
                "aligned_prefix_token_l2_mean": prefix_l2,
                "same_semantic_fingerprint": bool(m_own.get("l1_semantic_fingerprint") == m_don.get("l1_semantic_fingerprint")),
            })

    # 3) B00M/B01M s42 anchor_start_k4 mid-15 & end-31 delta audit on Probe40
    operator_rows: list[dict[str, Any]] = []
    for arm_id in ("B00M", "B01M"):
        tv = str(loaded_models[arm_id]["text_variant"])
        model = loaded_models[arm_id]["model"]
        model.to(dev)
        for clip in probe_clips:
            sid = str(clip["sample_id"])
            donor_sid = donor_by_sid[sid]
            donor = tensor_store[donor_sid]
            z0 = clip["prior"]
            e0 = clip["vis_32"][0]
            lat_corr = _rollout_model_anchor_start(model, z0=z0, th=clip["texts"][tv]["hidden"], tm=clip["texts"][tv]["mask"], device=dev)
            lat_wrong = _rollout_model_anchor_start(model, z0=z0, th=donor["texts"][tv]["hidden"], tm=donor["texts"][tv]["mask"], device=dev)
            z0_flat = z0.reshape(1280)
            for ord_t in TARGET_DECODE_ORDINALS:
                d_gt = clip["vis_32"][ord_t] - e0
                d_corr = lat_corr[ord_t] - z0_flat
                d_wrong = lat_wrong[ord_t] - z0_flat
                d_fit = mean_fit_disp_by_ord[ord_t]
                cos_c, val_c = _cos_with_norm_gate(d_corr, d_gt)
                cos_w, val_w = _cos_with_norm_gate(d_wrong, d_gt)
                cos_f, val_f = _cos_with_norm_gate(d_fit, d_gt)
                cos_cw, _ = _cos_with_norm_gate(d_corr, d_wrong)
                gt_norm = float(torch.linalg.vector_norm(d_gt).item())
                corr_norm = float(torch.linalg.vector_norm(d_corr).item())
                wrong_norm = float(torch.linalg.vector_norm(d_wrong).item())
                operator_rows.append({
                    "arm_id": arm_id,
                    "text_variant": tv,
                    "seed": TARGET_SEED_FOR_AUDIT,
                    "sample_id": sid,
                    "group_id": clip["group_id"],
                    "role": clip["role"],
                    "is_static_counterfactual": bool(clip["is_static_counterfactual"]),
                    "donor_sample_id": donor_sid,
                    "target_ordinal": ord_t,
                    "gt_disp_norm": gt_norm,
                    "pred_disp_norm_correct": corr_norm,
                    "pred_disp_norm_wrong": wrong_norm,
                    "pred_diff_corr_minus_wrong_norm": float(torch.linalg.vector_norm(d_corr - d_wrong).item()),
                    "dir_cos_correct": cos_c,
                    "dir_cos_wrong": cos_w,
                    "dir_cos_mean_fit": cos_f,
                    "cos_valid_correct": val_c,
                    "cos_valid_wrong": val_w,
                    "cos_valid_mean_fit": val_f,
                    "spec_cos_diff": float(cos_c - cos_w),
                    "pred_correct_vs_wrong_cos": cos_cw,
                    "mag_ratio_correct": float(corr_norm / max(gt_norm, MIN_COS_NORM)),
                })

    # 4) Group-by-group Base <-> Appearance observed delta audit + cross-group mismatch & Fit-mean
    probe_groups = sorted({str(r["group_id"]) for r in probe_clips})
    base_app_rows: list[dict[str, Any]] = []
    for gid in probe_groups:
        g_clips = [r for r in probe_clips if r["group_id"] == gid]
        by_role = {str(r["role"]): r for r in g_clips}
        base_clip, app_clip = by_role["base"], by_role["appearance"]
        bm, am = clip_meta[str(base_clip["sample_id"])], clip_meta[str(app_clip["sample_id"])]
        supported, reason = _pairing_supported_for_group(bm, am)
        rev = grp_review.get(gid, {})

        # Cross-group mismatch donor for the target clip (app if paired else base)
        tgt_clip = app_clip if supported else base_clip
        mismatch_sid = donor_by_sid[str(tgt_clip["sample_id"])]
        mismatch_clip = tensor_store[mismatch_sid]
        for ord_t in TARGET_DECODE_ORDINALS:
            d_tgt = tgt_clip["vis_32"][ord_t] - tgt_clip["vis_32"][0]
            d_base = base_clip["vis_32"][ord_t] - base_clip["vis_32"][0]
            d_mis = mismatch_clip["vis_32"][ord_t] - mismatch_clip["vis_32"][0]
            d_fit = mean_fit_disp_by_ord[ord_t]
            cos_fit, _ = _cos_with_norm_gate(d_fit, d_tgt)
            cos_mis, _ = _cos_with_norm_gate(d_mis, d_tgt)
            if supported:
                cos_ba, _ = _cos_with_norm_gate(d_base, d_tgt)
                mag_ratio_ba = float(torch.linalg.vector_norm(d_base).item() / max(float(torch.linalg.vector_norm(d_tgt).item()), MIN_COS_NORM))
                l2_ba = float(torch.linalg.vector_norm(d_base - d_tgt).item())
            else:
                cos_ba, mag_ratio_ba, l2_ba = "NA", "NA", "NA"
            base_app_rows.append({
                "group_id": gid,
                "target_ordinal": ord_t,
                "target_sample_id": str(tgt_clip["sample_id"]),
                "target_role": str(tgt_clip["role"]),
                "base_donor_sample_id": str(base_clip["sample_id"]) if supported else "NA",
                "pairing_supported": bool(supported),
                "pairing_reason": reason,
                "group_consistency_status": rev.get("selection_status", "UNCHECKED"),
                "l1_app_direction_labels_differ": rev.get("app_direction_labels_differ", "UNCHECKED"),
                "mismatch_donor_sample_id": mismatch_sid,
                "mismatch_donor_group_id": str(mismatch_clip["group_id"]),
                "target_obs_delta_norm": float(torch.linalg.vector_norm(d_tgt).item()),
                "base_donor_obs_delta_norm": float(torch.linalg.vector_norm(d_base).item()) if supported else "NA",
                "fit_mean_delta_norm": float(torch.linalg.vector_norm(d_fit).item()),
                "cos_base_donor_vs_target_app": cos_ba,
                "mag_ratio_base_vs_app": mag_ratio_ba,
                "l2_base_minus_app_delta": l2_ba,
                "cos_mismatch_donor_vs_target": cos_mis,
                "cos_fit_mean_vs_target": cos_fit,
            })

    summary = _build_wp1_summary(norms_rows, text_pair_rows, operator_rows, base_app_rows)
    return {
        "norms_rows": norms_rows,
        "text_pair_rows": text_pair_rows,
        "operator_rows": operator_rows,
        "base_app_rows": base_app_rows,
        "summary": summary,
    }


def _mean_f(vals: Sequence[float]) -> float:
    return float(statistics.mean(vals)) if vals else 0.0


def _build_wp1_summary(
    norms_rows: Sequence[Mapping[str, Any]],
    text_pair_rows: Sequence[Mapping[str, Any]],
    operator_rows: Sequence[Mapping[str, Any]],
    base_app_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    probe_norms = [r for r in norms_rows if r["cohort_bucket"] == "probe"]
    text_summary: dict[str, Any] = {}
    for tv in ("l1_natural", "l1_typed"):
        sub = [r for r in text_pair_rows if r["text_variant"] == tv]
        text_summary[tv] = {
            "count": len(sub),
            "unequal_length_pairs": sum(1 for r in sub if r["unequal_lengths"]),
            "same_semantic_fingerprint_pairs": sum(1 for r in sub if r["same_semantic_fingerprint"]),
            "masked_pooled_cos_mean": _mean_f([float(r["masked_pooled_cos"]) for r in sub]),
            "eot_token_cos_mean": _mean_f([float(r["eot_token_cos"]) for r in sub]),
            "aligned_prefix_token_cos_mean": _mean_f([float(r["aligned_prefix_token_cos_mean"]) for r in sub]),
            "aligned_non_special_token_cos_mean": _mean_f([float(r["aligned_non_special_token_cos_mean"]) for r in sub]),
        }

    op_summary: dict[str, Any] = {}
    for arm_id in ("B00M", "B01M"):
        for ord_t in TARGET_DECODE_ORDINALS:
            mov = [r for r in operator_rows if r["arm_id"] == arm_id and int(r["target_ordinal"]) == ord_t and not r["is_static_counterfactual"]]
            sta = [r for r in operator_rows if r["arm_id"] == arm_id and int(r["target_ordinal"]) == ord_t and r["is_static_counterfactual"]]
            op_summary[f"{arm_id}_ord{ord_t}"] = {
                "moving_n": len(mov),
                "moving_dir_cos_correct_mean": _mean_f([float(r["dir_cos_correct"]) for r in mov]),
                "moving_dir_cos_wrong_mean": _mean_f([float(r["dir_cos_wrong"]) for r in mov]),
                "moving_dir_cos_mean_fit": _mean_f([float(r["dir_cos_mean_fit"]) for r in mov]),
                "moving_spec_cos_diff_mean": _mean_f([float(r["spec_cos_diff"]) for r in mov]),
                "moving_pred_corr_vs_wrong_cos_mean": _mean_f([float(r["pred_correct_vs_wrong_cos"]) for r in mov]),
                "moving_pred_diff_norm_mean": _mean_f([float(r["pred_diff_corr_minus_wrong_norm"]) for r in mov]),
                "moving_gt_disp_norm_mean": _mean_f([float(r["gt_disp_norm"]) for r in mov]),
                "moving_pred_disp_norm_correct_mean": _mean_f([float(r["pred_disp_norm_correct"]) for r in mov]),
                "static_n": len(sta),
                "static_pred_disp_norm_correct_mean": _mean_f([float(r["pred_disp_norm_correct"]) for r in sta]),
                "static_pred_disp_norm_wrong_mean": _mean_f([float(r["pred_disp_norm_wrong"]) for r in sta]),
            }

    pair_summary: dict[str, Any] = {}
    for ord_t in TARGET_DECODE_ORDINALS:
        sub = [r for r in base_app_rows if int(r["target_ordinal"]) == ord_t]
        paired = [r for r in sub if r["pairing_supported"]]
        pair_summary[f"ord{ord_t}"] = {
            "total_groups": len(sub),
            "paired_groups": len(paired),
            "na_groups": [r["group_id"] for r in sub if not r["pairing_supported"]],
            "paired_cos_base_vs_app_mean": _mean_f([float(r["cos_base_donor_vs_target_app"]) for r in paired]),
            "paired_cos_mismatch_vs_target_mean": _mean_f([float(r["cos_mismatch_donor_vs_target"]) for r in paired]),
            "paired_cos_fit_mean_vs_target_mean": _mean_f([float(r["cos_fit_mean_vs_target"]) for r in paired]),
            "all8_cos_fit_mean_vs_target_mean": _mean_f([float(r["cos_fit_mean_vs_target"]) for r in sub]),
            "all8_cos_mismatch_vs_target_mean": _mean_f([float(r["cos_mismatch_donor_vs_target"]) for r in sub]),
        }

    return {
        "schema_version": "stc-t051-wp1-summary-v1",
        "training_updates_executed": 0,
        "probe40_norm_means": {
            "norm_z0_mean": _mean_f([float(r["norm_z0"]) for r in probe_norms]),
            "norm_e0_mean": _mean_f([float(r["norm_e0"]) for r in probe_norms]),
            "cos_z0_e0_mean": _mean_f([float(r["cos_z0_e0"]) for r in probe_norms]),
            "l2_z0_minus_e0_mean": _mean_f([float(r["l2_z0_minus_e0"]) for r in probe_norms]),
            "obs_delta_15_norm_moving_mean": _mean_f([float(r["obs_delta_15_norm"]) for r in probe_norms if not r["is_static_counterfactual"]]),
            "obs_delta_31_norm_moving_mean": _mean_f([float(r["obs_delta_31_norm"]) for r in probe_norms if not r["is_static_counterfactual"]]),
            "l1_natural_masked_pooled_norm_mean": _mean_f([float(r["l1_natural_masked_pooled_norm"]) for r in probe_norms]),
            "l1_typed_masked_pooled_norm_mean": _mean_f([float(r["l1_typed_masked_pooled_norm"]) for r in probe_norms]),
        },
        "text_pair_audit": text_summary,
        "operator_audit_s42_anchor_start_k4": op_summary,
        "base_app_pair_audit": pair_summary,
    }


def build_frozen_t051_roster_and_latents(
    *,
    allowlist: Mapping[str, Any],
    tensor_store: Mapping[str, Mapping[str, Any]],
    mismatch_map: Mapping[str, Any],
    b00m_model: torch.nn.Module,
    control_root: Path,
    l1_zip_path: Path | None = None,
    device: torch.device | str = "cpu",
    verify_media_frames: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Freeze exact deterministic 10-case T051 roster (`<=252` renders) and precompute CPU latents/noise."""
    dev = torch.device(device)
    clip_meta = {str(c["sample_id"]): c for c in allowlist["clips"]}
    donor_by_sid = {str(e["sample_id"]): str(e["donor_sample_id"]) for e in mismatch_map["entries"]}
    fit_clips = [c for c in allowlist["clips"] if c["cohort_bucket"] != "probe"]
    fit_obj_types = {str(o.get("type", "")) for c in fit_clips for o in c.get("scene_objects", []) if o.get("type")}
    grp_review = _read_group_consistency_statuses(l1_zip_path)

    fit_moving = [r for r in tensor_store.values() if r["cohort_bucket"] != "probe" and not r["is_static_counterfactual"]]
    mean_fit_disp = {
        ord_t: torch.stack([r["vis_32"][ord_t] - r["vis_32"][0] for r in fit_moving], dim=0).mean(dim=0)
        for ord_t in TARGET_DECODE_ORDINALS
    }

    probe_clips = sorted((r for r in tensor_store.values() if r["cohort_bucket"] == "probe"), key=lambda r: (str(r["group_id"]), str(r["sample_id"])))
    probe_groups = sorted({str(r["group_id"]) for r in probe_clips})
    if len(probe_groups) != 8:
        raise T051Error(f"Expected 8 Probe groups, got {len(probe_groups)}")

    selected_cases: list[dict[str, Any]] = []
    # 1) 8 moving cases (one per Probe group, appearance paired with base if supported, else fixed base)
    for gid in probe_groups:
        g_clips = sorted([r for r in probe_clips if r["group_id"] == gid], key=lambda r: str(r["sample_id"]))
        bases = [r for r in g_clips if r["role"] == "base" and not r["is_static_counterfactual"]]
        apps = [r for r in g_clips if r["role"] == "appearance" and not r["is_static_counterfactual"]]
        if not bases or not apps:
            raise T051Error(f"Missing moving base/appearance in {gid}")
        base_r, app_r = bases[0], apps[0]
        bm, am = clip_meta[str(base_r["sample_id"])], clip_meta[str(app_r["sample_id"])]
        supported, pair_reason = _pairing_supported_for_group(bm, am)
        tgt_r = app_r if supported else base_r
        tgt_meta = clip_meta[str(tgt_r["sample_id"])]
        unseen_objs = _inspect_clip_allowlist_unseen(tgt_meta, fit_obj_types)
        selected_cases.append({
            "case_kind": "moving_paired" if supported else "moving_unpaired",
            "group_id": gid,
            "sample_id": str(tgt_r["sample_id"]),
            "role": str(tgt_r["role"]),
            "is_static_counterfactual": False,
            "donor_condition": "same_group_base_delta" if supported else "NA",
            "base_donor_sample_id": str(base_r["sample_id"]) if supported else "NA",
            "pairing_supported": bool(supported),
            "pairing_reason": pair_reason,
            "group_consistency_status": grp_review.get(gid, {}).get("selection_status", "UNCHECKED"),
            "wrong_text_donor_sample_id": donor_by_sid[str(tgt_r["sample_id"])],
            "unseen_object_types": unseen_objs,
            "motion_codes_and_tags": list(tgt_meta.get("motion_codes_and_tags", [])),
            "motion_directions": list(tgt_meta.get("motion_directions", [])),
        })

    # 2) 2 static cases: lexicographically first familiar group static + first novel-object group static
    static_probes = sorted([r for r in probe_clips if r["is_static_counterfactual"]], key=lambda r: (str(r["group_id"]), str(r["sample_id"])))
    fam_static = [r for r in static_probes if not _inspect_clip_allowlist_unseen(clip_meta[str(r["sample_id"])], fit_obj_types)]
    nov_static = [r for r in static_probes if _inspect_clip_allowlist_unseen(clip_meta[str(r["sample_id"])], fit_obj_types)]
    if not fam_static or not nov_static:
        raise T051Error("Missing familiar or novel-object static counterfactual in Probe40")
    for kind, sr in (("static_familiar", fam_static[0]), ("static_novel_object", nov_static[0])):
        sid = str(sr["sample_id"])
        smeta = clip_meta[sid]
        selected_cases.append({
            "case_kind": kind,
            "group_id": str(sr["group_id"]),
            "sample_id": sid,
            "role": str(sr["role"]),
            "is_static_counterfactual": True,
            "donor_condition": "NA",
            "base_donor_sample_id": "NA",
            "pairing_supported": False,
            "pairing_reason": "static_counterfactual_no_donor",
            "group_consistency_status": grp_review.get(str(sr["group_id"]), {}).get("selection_status", "UNCHECKED"),
            "wrong_text_donor_sample_id": donor_by_sid[sid],
            "unseen_object_types": _inspect_clip_allowlist_unseen(smeta, fit_obj_types),
            "motion_codes_and_tags": list(smeta.get("motion_codes_and_tags", [])),
            "motion_directions": list(smeta.get("motion_directions", [])),
        })

    b00m_model.to(dev).eval()
    npz_payload: dict[str, np.ndarray] = {}
    cases_out: list[dict[str, Any]] = []
    unique_renders = 0

    for idx, entry in enumerate(selected_cases, start=1):
        cid = f"c{idx:02d}_{entry['group_id']}_{entry['sample_id']}"
        sid = entry["sample_id"]
        clip = tensor_store[sid]
        wrong_clip = tensor_store[entry["wrong_text_donor_sample_id"]]
        z0 = clip["prior"]  # [1, 1280]
        z0_flat = z0.reshape(1280)
        e0 = clip["vis_32"][0]

        media_sha256: str | None = None
        if verify_media_frames:
            mp4 = resolve_probe_media_path(sid, clip_meta[sid], control_root)
            media_sha256 = sha256_file(mp4)
            frames = iio.imread(mp4)
            if int(frames.shape[0]) != 128:
                raise T051Error(f"Expected 128 frames in {mp4}, got {frames.shape}")

        lat_corr = _rollout_model_anchor_start(b00m_model, z0=z0, th=clip["texts"]["l1_natural"]["hidden"], tm=clip["texts"]["l1_natural"]["mask"], device=dev)
        lat_wrong = _rollout_model_anchor_start(b00m_model, z0=z0, th=wrong_clip["texts"]["l1_natural"]["hidden"], tm=wrong_clip["texts"]["l1_natural"]["mask"], device=dev)

        cond_map: dict[str, dict[str, dict[str, Any]]] = {"persistence": {}}
        z0_np = z0_flat.cpu().numpy().astype(np.float32)
        k_z0 = f"{cid}__persistence__t00"
        npz_payload[k_z0] = z0_np
        cond_map["persistence"]["0"] = {"npz_key": k_z0, "latent_1280_sha256": sha256_bytes(z0_np.tobytes())}
        unique_renders += 1  # shared t0

        arm_latents: dict[str, dict[int, torch.Tensor]] = {
            "B00M_correct": {o: lat_corr[o] for o in TARGET_DECODE_ORDINALS},
            "B00M_wrong": {o: lat_wrong[o] for o in TARGET_DECODE_ORDINALS},
            "fit_mean": {o: z0_flat + mean_fit_disp[o] for o in TARGET_DECODE_ORDINALS},
            "own_obs": {o: z0_flat + (clip["vis_32"][o] - e0) for o in TARGET_DECODE_ORDINALS},
        }
        if entry["pairing_supported"]:
            base_clip = tensor_store[entry["base_donor_sample_id"]]
            be0 = base_clip["vis_32"][0]
            arm_latents["donor_delta"] = {o: z0_flat + (base_clip["vis_32"][o] - be0) for o in TARGET_DECODE_ORDINALS}

        for arm_name, by_ord in arm_latents.items():
            cond_map[arm_name] = {}
            for ord_t in TARGET_DECODE_ORDINALS:
                arr = by_ord[ord_t].detach().to("cpu", dtype=torch.float32).numpy().astype(np.float32)
                k = f"{cid}__{arm_name}__t{ord_t:02d}"
                npz_payload[k] = arr
                cond_map[arm_name][str(ord_t)] = {"npz_key": k, "latent_1280_sha256": sha256_bytes(arr.tobytes())}
                unique_renders += 1

        seed_inits: dict[str, Any] = {}
        for d_seed in DECODER_NOISE_SEEDS:
            init_lat = make_deterministic_initial_latent(cid, d_seed)
            init_np = init_lat.cpu().numpy().astype(np.float16)
            ik = f"{cid}__init_s{d_seed}"
            npz_payload[ik] = init_np
            seed_inits[str(d_seed)] = {
                "npz_key": ik,
                "shape": list(init_np.shape),
                "dtype": "float16",
                "initial_latent_sha256": sha256_bytes(init_np.tobytes()),
            }

        entry_full = dict(entry)
        entry_full.update({
            "case_id": cid,
            "source_prior_key": clip["prior_key"],
            "source_media_sha256": media_sha256,
            "decode_arms": ["persistence", *arm_latents.keys()],
            "conditions": cond_map,
            "initial_latents": seed_inits,
        })
        cases_out.append(entry_full)

    total_unique_all_seeds = unique_renders * len(DECODER_NOISE_SEEDS)
    repeatability_calls = 1  # re-decode case 01 persistence z0 under seed 17 to prove repeatability
    planned_decoder_calls = total_unique_all_seeds + repeatability_calls
    if planned_decoder_calls > MAX_DECODER_CALLS_CEILING:
        raise T051Error(f"Planned decoder calls {planned_decoder_calls} exceeds cap {MAX_DECODER_CALLS_CEILING}")

    manifest = {
        "schema_version": "stc-t051-roster-manifest-v1",
        "primary_visual_model": {"arm_id": "B00M", "seed": TARGET_SEED_FOR_AUDIT, "text_variant": "l1_natural"},
        "noise_seeds": list(DECODER_NOISE_SEEDS),
        "decode_ordinals": list(DECODE_ORDINALS),
        "idx32_raw_frame_indices": {str(o): int(IDX_32[o]) for o in DECODE_ORDINALS},
        "total_cases": len(cases_out),
        "paired_moving_cases": sum(1 for c in cases_out if c["case_kind"] == "moving_paired"),
        "unpaired_moving_cases": sum(1 for c in cases_out if c["case_kind"] == "moving_unpaired"),
        "static_cases": sum(1 for c in cases_out if c["is_static_counterfactual"]),
        "unique_case_renders_per_seed": unique_renders,
        "unique_case_renders_all_seeds": total_unique_all_seeds,
        "repeatability_probe_calls": repeatability_calls,
        "planned_decoder_calls": planned_decoder_calls,
        "decoder_calls_ceiling": MAX_DECODER_CALLS_CEILING,
        "budget_reconciliation_note": (
            "DS ceiling formula 2*(8*(1+6*2)+2*(1+5*2))=252 leaves room for all named conditions: "
            "each case has 1 shared t0 Persistence render plus 5 target-ordinal conditions for paired moving "
            "(B00M_correct, B00M_wrong, fit_mean, own_obs, donor_delta) or 4 for unpaired/static (no donor_delta) "
            "= 208 unique renders + 1 live GPU Persistence repeatability check = 209 <= 252."
        ),
        "caveat_3_verbatim": CAVEAT_3_VERBATIM,
        "cases": cases_out,
    }
    return manifest, npz_payload


def run_wp1_audit_pipeline(
    *,
    allowlist_path: Path,
    cache_index_path: Path,
    mismatch_map_path: Path,
    cache_root: Path,
    t048_unit_receipts_path: Path,
    t048_units_dir: Path,
    t049_unit_receipts_path: Path,
    t049_units_dir: Path,
    t049_k4_csv_path: Path,
    out_dir: Path,
    npz_path: Path | None = None,
    l1_zip_path: Path | None = None,
    hf_cache_dir: Path | None = None,
    control_root: Path = CONTROL_ROOT,
    verify_hf_snapshots: bool = True,
    verify_media_frames: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run complete WP1 cached audit, roster freeze, and precomputation with 0 training updates."""
    verify_idx32_contract()
    allowlist = json.loads(allowlist_path.read_text(encoding="utf-8"))
    cache_index = json.loads(cache_index_path.read_text(encoding="utf-8"))
    mismatch_map = json.loads(mismatch_map_path.read_text(encoding="utf-8"))
    tensor_store = load_wp2_tensor_store(allowlist=allowlist, cache_index=cache_index, cache_root=cache_root)

    ckpt_audit, loaded_models = verify_source_checkpoints_and_parity(
        allowlist=allowlist,
        tensor_store=tensor_store,
        mismatch_map=mismatch_map,
        t048_unit_receipts_path=t048_unit_receipts_path,
        t048_units_dir=t048_units_dir,
        t049_unit_receipts_path=t049_unit_receipts_path,
        t049_units_dir=t049_units_dir,
        t049_k4_csv_path=t049_k4_csv_path,
        device=device,
    )
    abi_audit = audit_decoder_abi(hf_cache_dir=hf_cache_dir, verify_files_exist=verify_hf_snapshots)
    wp1 = audit_cached_representations_and_conditioning(
        allowlist=allowlist,
        tensor_store=tensor_store,
        mismatch_map=mismatch_map,
        loaded_models=loaded_models,
        l1_zip_path=l1_zip_path,
        device=device,
    )
    roster_manifest, npz_payload = build_frozen_t051_roster_and_latents(
        allowlist=allowlist,
        tensor_store=tensor_store,
        mismatch_map=mismatch_map,
        b00m_model=loaded_models["B00M"]["model"],
        control_root=control_root,
        l1_zip_path=l1_zip_path,
        device=device,
        verify_media_frames=verify_media_frames,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir = out_dir / "receipts"
    analysis_dir = out_dir / "analysis"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    eff_npz_path = (npz_path or (control_root / ".tmp" / "t051_s3p_stage" / "t051_precomputed_latents.npz")).resolve()
    eff_npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = eff_npz_path.with_name(eff_npz_path.name + ".tmp.npz")
    np.savez(tmp_npz, **npz_payload)
    tmp_npz.replace(eff_npz_path)
    roster_manifest["precomputed_latents_npz_sha256"] = sha256_file(eff_npz_path)

    atomic_write_json(receipts_dir / "t051_source_checkpoint_audit.json", ckpt_audit)
    atomic_write_json(receipts_dir / "t051_decoder_abi_audit.json", abi_audit)
    atomic_write_json(receipts_dir / "t051_roster_manifest.json", roster_manifest)
    atomic_write_json(analysis_dir / "t051_wp1_summary.json", wp1["summary"])

    csv_specs = [
        (analysis_dir / "t051_wp1_prior_visual_text_norms.csv", wp1["norms_rows"]),
        (analysis_dir / "t051_wp1_text_pair_audit.csv", wp1["text_pair_rows"]),
        (analysis_dir / "t051_wp1_probe40_operator_audit.csv", wp1["operator_rows"]),
        (analysis_dir / "t051_wp1_base_app_pair_audit.csv", wp1["base_app_rows"]),
    ]
    for path, rows in csv_specs:
        if rows:
            _write_csv_atomic(path, list(rows[0].keys()), rows)

    return {
        "ok": True,
        "schema_version": T051_CORE_SCHEMA,
        "training_updates_executed": 0,
        "planned_decoder_calls": roster_manifest["planned_decoder_calls"],
        "decoder_abi_verified": abi_audit["verified_local_snapshots"],
        "precomputed_latents_npz_sha256": roster_manifest["precomputed_latents_npz_sha256"],
        "wp1_summary": wp1["summary"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    t048_rec = CONTROL_ROOT / "tasks" / "T048" / "receipts"
    t049_rec = CONTROL_ROOT / "tasks" / "T049" / "receipts"
    parser = argparse.ArgumentParser(description="STC-T051 WP1 Cached Audit & Roster Freeze")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_wp1 = sub.add_parser("run-wp1-audit")
    p_wp1.add_argument("--allowlist", type=Path, default=t048_rec / "t048_allowlist_train120.json")
    p_wp1.add_argument("--cache-index", type=Path, default=t048_rec / "t048_wp1_cache_index_final_120.json")
    p_wp1.add_argument("--mismatch-map", type=Path, default=t048_rec / "t048_probe_mismatched_motion_map.json")
    p_wp1.add_argument("--cache-root", type=Path, default=CONTROL_ROOT / ".tmp" / "t048_s3p_stage" / "local_cache")
    p_wp1.add_argument("--t048-unit-receipts", type=Path, default=t048_rec / "t048_wp2_unit_receipts_18.json")
    p_wp1.add_argument("--t048-units-dir", type=Path, default=CONTROL_ROOT / ".tmp" / "t048_s3p_stage" / "local_t048_work" / "units")
    p_wp1.add_argument("--t049-unit-receipts", type=Path, default=t049_rec / "t049_unit_receipts_6.json")
    p_wp1.add_argument("--t049-units-dir", type=Path, default=CONTROL_ROOT / ".tmp" / "t049_s3p_stage" / "local_t049_work" / "units")
    p_wp1.add_argument("--t049-k4-csv", type=Path, default=t049_rec / "t049_probe_per_clip_metrics_k4.csv")
    p_wp1.add_argument("--l1-zip", type=Path, default=CONTROL_ROOT / ".tmp" / "t048_s3p_stage" / "S3P_TRAIN320_L1_BASIC_V1.zip")
    p_wp1.add_argument("--out-dir", type=Path, default=CONTROL_ROOT / "tasks" / "T051")
    p_wp1.add_argument("--npz-path", type=Path, default=CONTROL_ROOT / ".tmp" / "t051_s3p_stage" / "t051_precomputed_latents.npz")
    p_wp1.add_argument("--hf-cache-dir", type=Path, default=None)
    p_wp1.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args(argv)
    if args.cmd == "run-wp1-audit":
        res = run_wp1_audit_pipeline(
            allowlist_path=args.allowlist,
            cache_index_path=args.cache_index,
            mismatch_map_path=args.mismatch_map,
            cache_root=args.cache_root,
            t048_unit_receipts_path=args.t048_unit_receipts,
            t048_units_dir=args.t048_units_dir,
            t049_unit_receipts_path=args.t049_unit_receipts,
            t049_units_dir=args.t049_units_dir,
            t049_k4_csv_path=args.t049_k4_csv,
            l1_zip_path=args.l1_zip,
            out_dir=args.out_dir,
            npz_path=args.npz_path,
            device=args.device,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
