#!/usr/bin/env python3
"""STC-T058-VIS Core: Native Autoregressive Visual Reference Plan, Reuse Audit & Blind Rubric (v1).

Strictly CPU-only metadata/array planning (zero GPU, zero K22 loading, zero Prior calls, zero training).
Preserves exact T055-B / T056 K22 768x768 settings, zero latent normalization/clipping, static anchor
repeat controls, and deterministic randomized arm-blinded evaluation protocol.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

ARM_A_KEY = "arm_a_sl1_local"
ARM_B_KEY = "arm_b_sl1_dir_mag"
DECODER_GUIDANCE_SCALE = 4.0
DECODER_HEIGHT = 768
DECODER_WIDTH = 768
DECODER_NUM_INFERENCE_STEPS = 50
DECODER_SEED_MAIN = 8599
EMBED_DIM = 1280
LATENT_CHANNELS = 4
LATENT_HEIGHT = 96
LATENT_WIDTH = 96
MOVQ_SCALE_FACTOR = 8

PROMPT_TEXTS: dict[str, str] = {
    "dog_grass": "dog runs on the grass",
    "phoenix_monet": (
        "magnificent phoenix flapping wings, cosmic, dark, epic, cinematic, "
        "moonlight, stars, high resolution, texture, Oscar-Claude Monet"
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, p)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

T058_VIS_CORE_SCHEMA = "stage-a-t058-vis-core-v1"
T058_VIS_PLAN_SCHEMA = "stage-a-t058-vis-render-plan-v1"
T058_VIS_MANIFEST_SCHEMA = "stage-a-t058-vis-execution-manifest-v1"

PROMPTS: tuple[str, ...] = ("dog_grass", "phoenix_monet")
ARMS: tuple[str, ...] = ("arm_a", "arm_b")
SEED_CHECKPOINT = 42
BLINDED_EVAL_SEED = 20261214

MAX_DECODER_CALLS_CEILING = 148
PRIOR_CALLS_CAP = 0
TRAINING_UPDATES_CAP = 0
OPERATOR_FORWARDS_CAP = 0

EXPECTED_T056_CPU_NPZ_SHA256 = "3e0b48cbda1bd1b959d472a35551e8c41a202e80a3790e5d43c0ead4e1732e89"
EXPECTED_PRIOR_NPZ_SHA256 = "b9dda1ba568a0d0db3fd012ffa48d6c5e70c766b38bd783df3214fcfec2e4e77"

# Matched playback wall duration (~3.0-3.1s) with ZERO intermediate frame interpolation.
GIF_FPS_BY_HORIZON: dict[str, float] = {"n5": 2.0, "n30": 10.0}
GIF_FRAME_DURATION_MS: dict[str, int] = {"n5": 500, "n30": 100}

# Empirical calibration from accepted T056 Phase 2 receipts (92 physical calls, 6153.87 s wall, 1084.19 s active).
T056_EMPIRICAL_WALL_SEC_PER_CALL = 66.89
T056_EMPIRICAL_ACTIVE_SEC_PER_CALL = 11.78
T056_EMPIRICAL_MEAN_PNG_BYTES = 629862  # 615.1 KB
T056_EMPIRICAL_MAX_PNG_BYTES = 1224704  # 1196.0 KB
T056_EMPIRICAL_PEAK_ALLOCATED_VRAM_MIB = 4002.49
T056_EMPIRICAL_MIN_FREE_VRAM_MIB = 7812.0

PREDECLARED_OPTIONS: dict[str, dict[str, Any]] = {
    "option_a_full_reused": {
        "label": "Option A (Primary): Full native N5 + N30 with T056-matched verified reuse",
        "n30_ords": tuple(range(0, 31)),
        "reuse_t055b_n5_policy": "fp32_le_1e5_t056_matched",
        "expected_logical_slots": 148,
        "expected_duplicate_anchor_slots": 6,
        "expected_unique_state_slots": 142,
        "expected_reused_verified_frames": 32,
        "expected_new_unique_calls": 110,
        "expected_repeat_probes": 2,
        "expected_total_physical_calls": 112,
        "recommended_launches": 2,
        "calls_per_launch_target": 60,
    },
    "option_b_strict_fp16": {
        "label": "Option B: Full native N5 + N30 reusing strictly bit-exact FP16 frames only",
        "n30_ords": tuple(range(0, 31)),
        "reuse_t055b_n5_policy": "fp16_bit_exact_only",
        "expected_logical_slots": 148,
        "expected_duplicate_anchor_slots": 6,
        "expected_unique_state_slots": 142,
        "expected_reused_verified_frames": 21,
        "expected_new_unique_calls": 121,
        "expected_repeat_probes": 2,
        "expected_total_physical_calls": 123,
        "recommended_launches": 3,
        "calls_per_launch_target": 50,
    },
    "option_b_zero_n5_reuse": {
        "label": "Option B2: Full native N5 + N30 reusing strictly bit-exact FP32 frames only (anchors + T056 N30)",
        "n30_ords": tuple(range(0, 31)),
        "reuse_t055b_n5_policy": "none",
        "expected_logical_slots": 148,
        "expected_duplicate_anchor_slots": 6,
        "expected_unique_state_slots": 142,
        "expected_reused_verified_frames": 12,
        "expected_new_unique_calls": 130,
        "expected_repeat_probes": 2,
        "expected_total_physical_calls": 132,
        "recommended_launches": 3,
        "calls_per_launch_target": 50,
    },
    "option_c_compact_even_stride": {
        "label": "Option C (Compact Fallback): Full N5 + even-stride native N30 (ord 0,2,...,30; preserves p=0.0..1.0)",
        "n30_ords": tuple(range(0, 31, 2)),
        "reuse_t055b_n5_policy": "fp32_le_1e5_t056_matched",
        "expected_logical_slots": 88,
        "expected_duplicate_anchor_slots": 6,
        "expected_unique_state_slots": 82,
        "expected_reused_verified_frames": 32,
        "expected_new_unique_calls": 50,
        "expected_repeat_probes": 2,
        "expected_total_physical_calls": 52,
        "recommended_launches": 1,
        "calls_per_launch_target": 52,
    },
}

VISUAL_RUBRIC_AXES: tuple[dict[str, Any], ...] = (
    {
        "axis_id": "motion_activity",
        "scale": [0, 4],
        "description": "Genuine visual motion/change across native states (0=static/frozen, 4=clear continuous activity).",
    },
    {
        "axis_id": "action_coherence",
        "scale": [0, 4],
        "description": "Temporal coherence of subject action/pose progression across frames (0=incoherent/random, 4=coherent).",
    },
    {
        "axis_id": "event_continuity",
        "scale": [0, 4],
        "description": "Smooth chronological event progression without teleportation or reset loops (0=broken, 4=continuous).",
    },
    {
        "axis_id": "interaction_plausibility",
        "scale": [0, 4],
        "description": "Physical/semantic plausibility of subject-environment interaction (0=implausible/nonsense, 4=plausible).",
    },
    {
        "axis_id": "relevant_property_retention",
        "scale": [0, 4],
        "description": "Retention of prompt-relevant attributes/style/composition, distinct from mere static identity (0=lost, 4=retained).",
    },
    {
        "axis_id": "artifacts_severity",
        "scale": [0, 4],
        "description": "Visual artifact severity (0=severe collapse/tiling/color blowup/spurious text, 4=clean/artifact-free).",
    },
    {
        "axis_id": "frame_to_frame_discontinuities",
        "scale": [0, 4],
        "description": "Absence of abrupt frame-to-frame visual jumps/flicker between adjacent native states (0=severe jumps, 4=smooth).",
    },
)


class T058VisError(RuntimeError):
    """Fail-closed error for STC-T058-VIS design, verification, or runtime."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_t056_cpu_npz_path() -> Path:
    return CONTROL_ROOT / "tasks" / "T056_CPU_OPERATOR_DYNAMICS" / "arrays" / "t056_cpu_trajectories_compact.npz"


def default_t055b_latents_npz_path() -> Path:
    return CONTROL_ROOT / "tasks" / "T055B_HISTORICAL_PROMPTS" / "work" / "t055b_precomputed_latents_768.npz"


def default_t055b_prior_npz_path() -> Path:
    return CONTROL_ROOT / "tasks" / "T055B_HISTORICAL_PROMPTS" / "work" / "t055b_prior_embeds.npz"


def verify_png_valid_768(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        with Image.open(path) as im:
            im.load()
            return im.size == (DECODER_WIDTH, DECODER_HEIGHT)
    except Exception:
        return False


def audit_t058_decoder_abi(*, verify_files_exist: bool = True) -> dict[str, Any]:
    """Audit frozen K22 768x768 decoder ABI using local cache only (zero downloads, zero GPU)."""
    import stc_track_b_t051_core_v1 as t051_core

    base = t051_core.audit_decoder_abi(verify_files_exist=verify_files_exist)
    return {
        "schema_version": "stage-a-t058-vis-decoder-abi-768-v1",
        "decoder_repo_id": base.get("decoder_repo_id"),
        "decoder_revision": base.get("decoder_revision"),
        "decoder_pipeline_class": base.get("decoder_pipeline_class"),
        "decoder_scheduler_class": base.get("decoder_scheduler_class"),
        "decoder_model_index_sha256": base.get("decoder_model_index_sha256"),
        "decoder_scheduler_config_sha256": base.get("decoder_scheduler_config_sha256"),
        "local_files_only": bool(base.get("local_files_only", True)),
        "verified_local_snapshots": bool(base.get("verified_local_snapshots", False)),
        "dtype": "float16",
        "height": DECODER_HEIGHT,
        "width": DECODER_WIDTH,
        "num_inference_steps": DECODER_NUM_INFERENCE_STEPS,
        "guidance_scale": DECODER_GUIDANCE_SCALE,
        "decoder_seed_main": DECODER_SEED_MAIN,
        "movq_scale_factor": MOVQ_SCALE_FACTOR,
        "latent_shape": [1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH],
        "prior_calls_cap": PRIOR_CALLS_CAP,
        "training_updates_cap": TRAINING_UPDATES_CAP,
        "operator_forwards_cap": OPERATOR_FORWARDS_CAP,
        "latent_modification_policy": "ZERO_NORMALIZATION_ZERO_CLIPPING_ZERO_MODIFICATION",
    }


def build_blind_evaluation_protocol(seed: int = BLINDED_EVAL_SEED) -> dict[str, Any]:
    """Generate deterministic randomized arm-blinded sequence codes and 7-axis visual rubric."""
    rng = random.Random(int(seed))
    conditions = (
        ("arm_a", "n5", "reference_n5"),
        ("arm_b", "n5", "dynamic_comparator_n5"),
        ("arm_a", "n30", "reference_n30"),
        ("arm_b", "n30", "explicit_negative_control_n30"),
        ("static_anchor", "n5", "static_anchor_repeat_control_n5"),
        ("static_anchor", "n30", "static_anchor_repeat_control_n30"),
    )
    entries: list[dict[str, Any]] = []
    for p_idx, pid in enumerate(PROMPTS, start=1):
        order = list(conditions)
        rng.shuffle(order)
        for c_idx, (arm_tag, horizon, role) in enumerate(order, start=1):
            entries.append(
                {
                    "blind_code": f"P{p_idx}_SEQ_{c_idx:02d}",
                    "prompt_id": pid,
                    "arm_tag": arm_tag,
                    "horizon": horizon,
                    "role": role,
                    "fps": GIF_FPS_BY_HORIZON[horizon],
                    "frame_duration_ms": GIF_FRAME_DURATION_MS[horizon],
                    "native_frame_count": 6 if horizon == "n5" else 31,
                    "interpolated_frames": 0,
                    "progress_range": [0.0, 1.0],
                }
            )
    return {
        "schema": "stage-a-t058-vis-blind-eval-protocol-v1",
        "rng_seed": int(seed),
        "sequence_count": len(entries),
        "static_control_count": sum(1 for e in entries if e["arm_tag"] == "static_anchor"),
        "discretization_disclosure": "All sequences span native progress p in [0, 1]. N30 is finer discretization, not extended horizon > 1; zero intermediate playback frames are generated.",
        "scoring_axes": list(VISUAL_RUBRIC_AXES),
        "rater_response_schema": {
            "required_fields": [
                "rater_id",
                "blind_code",
                "motion_activity",
                "action_coherence",
                "event_continuity",
                "interaction_plausibility",
                "relevant_property_retention",
                "artifacts_severity",
                "frame_to_frame_discontinuities",
                "notes",
            ],
            "retain_individual_responses": True,
            "single_rater_no_consensus_claim": True,
            "retain_all_failures_and_blocked_in_denominator": True,
            "no_cherry_picking": True,
        },
        "blind_key_entries": entries,
    }


def estimate_resources_from_t056_receipts(
    *,
    physical_calls: int,
    new_unique_pngs: int,
    recommended_launches: int,
) -> dict[str, Any]:
    """Calibrate wall-clock, active GPU time, VRAM, and disk estimates strictly from T056 Phase 2 receipts."""
    est_wall_sec = round(float(physical_calls) * T056_EMPIRICAL_WALL_SEC_PER_CALL, 1)
    est_active_sec = round(float(physical_calls) * T056_EMPIRICAL_ACTIVE_SEC_PER_CALL, 1)
    est_png_mb_mean = round((float(new_unique_pngs) * T056_EMPIRICAL_MEAN_PNG_BYTES) / (1024.0 ** 2), 2)
    est_png_mb_max = round((float(new_unique_pngs) * T056_EMPIRICAL_MAX_PNG_BYTES) / (1024.0 ** 2), 2)
    est_gifs_and_sheets_mb = round(45.0 + 0.35 * float(new_unique_pngs), 2)
    return {
        "calibration_source": "STC_STAGE_A_T056_VISUAL_AND_CROSS_SEED_V1_20261211/receipts/supervisor/t056_supervisor_summary_t056_vis_run_{01,02}.json",
        "t056_empirical_wall_sec_per_call": T056_EMPIRICAL_WALL_SEC_PER_CALL,
        "t056_empirical_active_sec_per_call": T056_EMPIRICAL_ACTIVE_SEC_PER_CALL,
        "estimated_total_wall_sec": est_wall_sec,
        "estimated_total_wall_min": round(est_wall_sec / 60.0, 1),
        "estimated_active_gpu_sec": est_active_sec,
        "estimated_active_gpu_min": round(est_active_sec / 60.0, 1),
        "recommended_resumable_launches": int(recommended_launches),
        "wall_timeout_sec_per_launch": 5400.0,
        "max_launches_cap": 4,
        "expected_peak_allocated_vram_mib": T056_EMPIRICAL_PEAK_ALLOCATED_VRAM_MIB,
        "expected_min_free_vram_mib": T056_EMPIRICAL_MIN_FREE_VRAM_MIB,
        "estimated_new_png_storage_mb_mean": est_png_mb_mean,
        "estimated_new_png_storage_mb_worst": est_png_mb_max,
        "estimated_gifs_sheets_storage_mb": est_gifs_and_sheets_mb,
        "estimated_total_output_mb_upper": round(est_png_mb_max + est_gifs_and_sheets_mb, 2),
        "storage_budget_mib": 512.0,
    }


def _check_vector_safety(vec_fp32: np.ndarray) -> dict[str, Any]:
    v32 = np.asarray(vec_fp32, dtype=np.float32).reshape(-1)
    v16 = v32.astype(np.float16)
    finite32 = bool(np.all(np.isfinite(v32)))
    finite16 = bool(np.all(np.isfinite(v16)))
    norm32 = float(np.linalg.norm(v32.astype(np.float64))) if finite32 else float("nan")
    max_abs32 = float(np.max(np.abs(v32))) if finite32 else float("nan")
    safe_eligible = bool(finite32 and finite16)
    return {
        "finite_fp32": finite32,
        "finite_fp16": finite16,
        "l2_norm_fp32": round(norm32, 6) if finite32 else None,
        "max_abs_fp32": round(max_abs32, 6) if finite32 else None,
        "decoder_eligible": safe_eligible,
        "block_reason": None if safe_eligible else "NONFINITE_LATENT_FP32_OR_FP16",
    }


def build_t058_render_plan(
    *,
    task_dir: Path,
    selected_option: str = "option_a_full_reused",
    t056_cpu_npz_path: Path | None = None,
    t055b_latents_npz_path: Path | None = None,
    t055b_prior_npz_path: Path | None = None,
    t055b_frames_dir: Path | None = None,
    t056_frames_dir: Path | None = None,
    verify_decoder_abi: bool = True,
) -> dict[str, Any]:
    """Build deterministic CPU-only T058-VIS render plan, reuse custody ledger, and packed latents NPZ."""
    if selected_option not in PREDECLARED_OPTIONS:
        raise T058VisError(f"Unknown selected_option={selected_option!r}")
    opt_cfg = PREDECLARED_OPTIONS[selected_option]

    task_dir = Path(task_dir).resolve()
    work_dir = task_dir / "work"
    receipts_dir = task_dir / "receipts"
    work_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    cpu_npz = Path(t056_cpu_npz_path or default_t056_cpu_npz_path()).resolve()
    lat55_npz = Path(t055b_latents_npz_path or default_t055b_latents_npz_path()).resolve()
    prior_npz = Path(t055b_prior_npz_path or default_t055b_prior_npz_path()).resolve()

    if not cpu_npz.is_file():
        raise T058VisError(f"Missing T056 CPU trajectories NPZ: {cpu_npz.name}")
    if not lat55_npz.is_file():
        raise T058VisError(f"Missing T055-B precomputed latents NPZ: {lat55_npz.name}")
    if not prior_npz.is_file():
        raise T058VisError(f"Missing T055-B prior embeds NPZ: {prior_npz.name}")

    cpu_npz_sha = sha256_file(cpu_npz)
    if cpu_npz_sha != EXPECTED_T056_CPU_NPZ_SHA256:
        raise T058VisError(f"T056 CPU NPZ SHA mismatch: {cpu_npz_sha} != {EXPECTED_T056_CPU_NPZ_SHA256}")
    prior_npz_sha = sha256_file(prior_npz)
    if prior_npz_sha != EXPECTED_PRIOR_NPZ_SHA256:
        raise T058VisError(f"Prior NPZ SHA mismatch: {prior_npz_sha} != {EXPECTED_PRIOR_NPZ_SHA256}")
    lat55_npz_sha = sha256_file(lat55_npz)

    n30_ords: tuple[int, ...] = tuple(opt_cfg["n30_ords"])
    n5_ords: tuple[int, ...] = tuple(range(0, 6))
    reuse_n5_policy = str(opt_cfg["reuse_t055b_n5_policy"])

    packed_npz: dict[str, np.ndarray] = {}
    reused_frames: list[dict[str, Any]] = []
    render_jobs: list[dict[str, Any]] = []
    blocked_slots: list[dict[str, Any]] = []
    anchor_dedup_records: list[dict[str, Any]] = []
    logical_slot_count = 0

    t055b_n5_suffix = {
        1: "indep_p02",
        2: "rec_fixed_p04",
        3: "rec_fixed_p06",
        4: "rec_fixed_p08",
        5: "rec_fixed_p10",
    }
    t056_n30_ptag = {6: "p02", 12: "p04", 18: "p06", 24: "p08", 30: "p10"}

    with np.load(cpu_npz, allow_pickle=False) as d56, np.load(lat55_npz, allow_pickle=False) as d55:
        neg_emb = np.asarray(d55["negative_image_embeds"], dtype=np.float16).copy()
        if neg_emb.shape != (1, EMBED_DIM) or not np.all(np.isfinite(neg_emb)):
            raise T058VisError("Corrupt negative_image_embeds in T055-B latents NPZ")
        packed_npz["negative_image_embeds"] = neg_emb

        for pid in PROMPTS:
            init_key = f"init_{pid}_s{DECODER_SEED_MAIN}"
            if init_key not in d55:
                raise T058VisError(f"Missing {init_key} in T055-B latents NPZ")
            init_lat = np.asarray(d55[init_key], dtype=np.float16).copy()
            if init_lat.shape != (1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH) or not np.all(np.isfinite(init_lat)):
                raise T058VisError(f"Corrupt init latent {init_key}")
            packed_npz[init_key] = init_lat

            # Verify anchor ord=0 byte equality across all 4 (arm x horizon) trajectories
            ref_anchor = np.asarray(d56[f"traj_{pid}_arm_a_internal_n5"][0], dtype=np.float32)
            for arm_s in ARMS:
                for hz_key in ("internal_n5", "internal_n30"):
                    cand = np.asarray(d56[f"traj_{pid}_{arm_s}_{hz_key}"][0], dtype=np.float32)
                    if not np.array_equal(ref_anchor, cand):
                        raise T058VisError(f"Anchor mismatch for {pid} {arm_s} {hz_key}")

            anchor_safety = _check_vector_safety(ref_anchor)
            if not anchor_safety["decoder_eligible"]:
                raise T058VisError(f"Anchor non-finite for {pid}")
            emb_anchor_key = f"emb_{pid}_anchor_z0"
            packed_npz[emb_anchor_key] = ref_anchor.reshape(1, EMBED_DIM)

            # Check reusable anchor PNG from T055-B
            anchor_png_name = f"{pid}_s{DECODER_SEED_MAIN}_anchor_z0_p00.png"
            anchor_reused = False
            if t055b_frames_dir is not None:
                cand_png = Path(t055b_frames_dir) / pid / anchor_png_name
                if not verify_png_valid_768(cand_png):
                    raise T058VisError(f"Missing or corrupt reusable T055-B anchor PNG: {anchor_png_name}")
                v55_anchor = np.asarray(d55[f"emb_{pid}_s{DECODER_SEED_MAIN}_anchor_z0_p00"], dtype=np.float32).reshape(-1)
                if not np.array_equal(ref_anchor, v55_anchor):
                    raise T058VisError(f"T055-B anchor vector mismatch for {pid}")
                reused_frames.append(
                    {
                        "slot_id": f"{pid}__anchor__ord00",
                        "prompt_id": pid,
                        "arm_short": "shared_anchor",
                        "horizon": "shared",
                        "ord": 0,
                        "p": 0.0,
                        "source_package": "STC_STAGE_A_T055B_HISTORICAL_PROMPTS_VISUAL_V1_20261211",
                        "source_relpath": f"frames/{pid}/{anchor_png_name}",
                        "png_sha256": sha256_file(cand_png),
                        "fp32_max_abs_diff": 0.0,
                        "fp16_diff_elems": 0,
                        "reuse_tier": "bit_exact_fp32_fp16",
                    }
                )
                anchor_reused = True

            if not anchor_reused:
                render_jobs.append(
                    {
                        "job_index": len(render_jobs),
                        "job_id": f"{pid}__anchor__ord00",
                        "prompt_id": pid,
                        "arm_short": "shared_anchor",
                        "horizon": "shared",
                        "ord": 0,
                        "p": 0.0,
                        "seed": int(DECODER_SEED_MAIN),
                        "embed_npz_key": emb_anchor_key,
                        "init_latent_npz_key": init_key,
                        "output_png_relpath": f"frames/{pid}/{pid}_s{DECODER_SEED_MAIN}_anchor_z0_ord00.png",
                        "hash_only": False,
                        "is_repeat_of": None,
                        "safety": anchor_safety,
                    }
                )

            anchor_dedup_records.append(
                {
                    "prompt_id": pid,
                    "canonical_anchor_slot": f"{pid}__anchor__ord00",
                    "duplicate_slots_deduplicated": 3,
                    "covered_logical_slots": [
                        f"{pid}__arm_a__n5__ord00",
                        f"{pid}__arm_a__n30__ord00",
                        f"{pid}__arm_b__n5__ord00",
                        f"{pid}__arm_b__n30__ord00",
                    ],
                }
            )

            for arm_short in ARMS:
                # 1. N5 states (ord 0..5)
                traj5 = np.asarray(d56[f"traj_{pid}_{arm_short}_internal_n5"], dtype=np.float32)
                for ord_i in n5_ords:
                    logical_slot_count += 1
                    if ord_i == 0:
                        continue  # Deduplicated to canonical shared anchor
                    vec = traj5[ord_i]
                    safety = _check_vector_safety(vec)
                    p_val = round(float(ord_i) / 5.0, 6)
                    slot_id = f"{pid}__{arm_short}__n5__ord{ord_i:02d}"
                    if not safety["decoder_eligible"]:
                        blocked_slots.append({"slot_id": slot_id, "safety": safety})
                        continue

                    reused_this = False
                    if t055b_frames_dir is not None and reuse_n5_policy != "none":
                        suf = t055b_n5_suffix[ord_i]
                        v55 = np.asarray(d55[f"emb_{pid}_s{DECODER_SEED_MAIN}_{arm_short}_s42_{suf}"], dtype=np.float32).reshape(-1)
                        d32 = float(np.max(np.abs(v55 - vec)))
                        diff16 = int(np.sum(v55.astype(np.float16) != vec.astype(np.float16)))
                        allow = (
                            (reuse_n5_policy == "fp32_le_1e5_t056_matched" and d32 <= 1e-5)
                            or (reuse_n5_policy == "fp16_bit_exact_only" and diff16 == 0 and d32 <= 1e-5)
                        )
                        if allow:
                            fname = f"{pid}_s{DECODER_SEED_MAIN}_{arm_short}_s42_{suf}.png"
                            cand_png = Path(t055b_frames_dir) / pid / fname
                            if not verify_png_valid_768(cand_png):
                                raise T058VisError(f"Missing or corrupt reusable T055-B N5 PNG: {fname}")
                            reused_frames.append(
                                {
                                    "slot_id": slot_id,
                                    "prompt_id": pid,
                                    "arm_short": arm_short,
                                    "horizon": "n5",
                                    "ord": int(ord_i),
                                    "p": p_val,
                                    "source_package": "STC_STAGE_A_T055B_HISTORICAL_PROMPTS_VISUAL_V1_20261211",
                                    "source_relpath": f"frames/{pid}/{fname}",
                                    "png_sha256": sha256_file(cand_png),
                                    "fp32_max_abs_diff": d32,
                                    "fp16_diff_elems": diff16,
                                    "reuse_tier": "bit_exact_fp16" if diff16 == 0 else "t056_matched_fp32_le_1e5",
                                }
                            )
                            reused_this = True

                    if not reused_this:
                        emb_key = f"emb_{slot_id}"
                        packed_npz[emb_key] = vec.reshape(1, EMBED_DIM)
                        render_jobs.append(
                            {
                                "job_index": len(render_jobs),
                                "job_id": slot_id,
                                "prompt_id": pid,
                                "arm_short": arm_short,
                                "arm_key": ARM_A_KEY if arm_short == "arm_a" else ARM_B_KEY,
                                "horizon": "n5",
                                "ord": int(ord_i),
                                "p": p_val,
                                "seed": int(DECODER_SEED_MAIN),
                                "embed_npz_key": emb_key,
                                "init_latent_npz_key": init_key,
                                "output_png_relpath": f"frames/{pid}/{pid}_s{DECODER_SEED_MAIN}_{arm_short}_s42_n5_ord{ord_i:02d}.png",
                                "hash_only": False,
                                "is_repeat_of": None,
                                "safety": safety,
                            }
                        )

                # 2. N30 states (ord in n30_ords)
                traj30 = np.asarray(d56[f"traj_{pid}_{arm_short}_internal_n30"], dtype=np.float32)
                for ord_i in n30_ords:
                    logical_slot_count += 1
                    if ord_i == 0:
                        continue  # Deduplicated to canonical shared anchor
                    vec = traj30[ord_i]
                    safety = _check_vector_safety(vec)
                    p_val = round(float(ord_i) / 30.0, 6)
                    slot_id = f"{pid}__{arm_short}__n30__ord{ord_i:02d}"
                    if not safety["decoder_eligible"]:
                        blocked_slots.append({"slot_id": slot_id, "safety": safety})
                        continue

                    reused_this = False
                    if (
                        t056_frames_dir is not None
                        and pid == "phoenix_monet"
                        and ord_i in t056_n30_ptag
                    ):
                        ptag = t056_n30_ptag[ord_i]
                        fname = f"{pid}_s{DECODER_SEED_MAIN}_{arm_short}_s42_n30_{ptag}.png"
                        cand_png = Path(t056_frames_dir) / pid / fname
                        if not verify_png_valid_768(cand_png):
                            raise T058VisError(f"Missing or corrupt reusable T056 N30 PNG: {fname}")
                        reused_frames.append(
                            {
                                "slot_id": slot_id,
                                "prompt_id": pid,
                                "arm_short": arm_short,
                                "horizon": "n30",
                                "ord": int(ord_i),
                                "p": p_val,
                                "source_package": "STC_STAGE_A_T056_VISUAL_AND_CROSS_SEED_V1_20261211",
                                "source_relpath": f"frames/{pid}/{fname}",
                                "png_sha256": sha256_file(cand_png),
                                "fp32_max_abs_diff": 0.0,
                                "fp16_diff_elems": 0,
                                "reuse_tier": "bit_exact_fp32_fp16",
                            }
                        )
                        reused_this = True

                    if not reused_this:
                        emb_key = f"emb_{slot_id}"
                        packed_npz[emb_key] = vec.reshape(1, EMBED_DIM)
                        render_jobs.append(
                            {
                                "job_index": len(render_jobs),
                                "job_id": slot_id,
                                "prompt_id": pid,
                                "arm_short": arm_short,
                                "arm_key": ARM_A_KEY if arm_short == "arm_a" else ARM_B_KEY,
                                "horizon": "n30",
                                "ord": int(ord_i),
                                "p": p_val,
                                "seed": int(DECODER_SEED_MAIN),
                                "embed_npz_key": emb_key,
                                "init_latent_npz_key": init_key,
                                "output_png_relpath": f"frames/{pid}/{pid}_s{DECODER_SEED_MAIN}_{arm_short}_s42_n30_ord{ord_i:02d}.png",
                                "hash_only": False,
                                "is_repeat_of": None,
                                "safety": safety,
                            }
                        )

    # Add 2 predeclared hash-only physical repeatability probes
    # Probe 1: dog_grass anchor_z0 (cross-verifies exact determinism vs T055-B anchor PNG)
    # Probe 2: dog_grass arm_b n30 ord=30 (verifies determinism at peak norm 233.99)
    jobs_by_id = {j["job_id"]: j for j in render_jobs}
    probe2_orig = jobs_by_id["dog_grass__arm_b__n30__ord30"]
    repeat_jobs = [
        {
            "job_index": len(render_jobs),
            "job_id": "rep_probe_dog_grass_anchor_z0_vs_t055b",
            "prompt_id": "dog_grass",
            "arm_short": "shared_anchor",
            "horizon": "shared",
            "ord": 0,
            "p": 0.0,
            "seed": int(DECODER_SEED_MAIN),
            "embed_npz_key": "emb_dog_grass_anchor_z0",
            "init_latent_npz_key": f"init_dog_grass_s{DECODER_SEED_MAIN}",
            "output_png_relpath": f"frames/dog_grass/dog_grass_s{DECODER_SEED_MAIN}_anchor_z0_p00.png",
            "hash_only": True,
            "is_repeat_of": "dog_grass__anchor__ord00",
        },
        {
            "job_index": len(render_jobs) + 1,
            "job_id": "rep_probe_dog_grass_arm_b_n30_ord30",
            "prompt_id": "dog_grass",
            "arm_short": "arm_b",
            "arm_key": ARM_B_KEY,
            "horizon": "n30",
            "ord": 30,
            "p": 1.0,
            "seed": int(DECODER_SEED_MAIN),
            "embed_npz_key": probe2_orig["embed_npz_key"],
            "init_latent_npz_key": probe2_orig["init_latent_npz_key"],
            "output_png_relpath": probe2_orig["output_png_relpath"],
            "hash_only": True,
            "is_repeat_of": probe2_orig["job_id"],
        },
    ]
    render_jobs.extend(repeat_jobs)

    new_unique_count = sum(1 for j in render_jobs if not j["hash_only"])
    repeat_count = sum(1 for j in render_jobs if j["hash_only"])
    physical_calls = len(render_jobs)
    if physical_calls > MAX_DECODER_CALLS_CEILING:
        raise T058VisError(f"Physical calls {physical_calls} exceed ceiling {MAX_DECODER_CALLS_CEILING}")

    latents_out = work_dir / "t058_vis_latents_768.npz"
    np.savez(latents_out, **packed_npz)
    latents_out_sha = sha256_file(latents_out)

    abi = audit_t058_decoder_abi(verify_files_exist=verify_decoder_abi)
    blind_protocol = build_blind_evaluation_protocol()
    resources = estimate_resources_from_t056_receipts(
        physical_calls=physical_calls,
        new_unique_pngs=new_unique_count,
        recommended_launches=int(opt_cfg["recommended_launches"]),
    )

    static_controls = []
    for pid in PROMPTS:
        for hz, n_frames in (("n5", 6), ("n30", len(n30_ords))):
            static_controls.append(
                {
                    "control_id": f"{pid}__static_anchor__{hz}",
                    "prompt_id": pid,
                    "horizon": hz,
                    "frame_count": n_frames,
                    "fps": GIF_FPS_BY_HORIZON[hz],
                    "new_decoder_calls": 0,
                    "source_anchor_slot": f"{pid}__anchor__ord00",
                    "gif_relpath": f"gifs/{pid}_s{DECODER_SEED_MAIN}_static_anchor_{hz}.gif",
                }
            )

    plan = {
        "schema": T058_VIS_PLAN_SCHEMA,
        "generated_at_utc": utc_now_iso(),
        "selected_option": selected_option,
        "option_label": opt_cfg["label"],
        "seed_checkpoint": SEED_CHECKPOINT,
        "prompts": {pid: PROMPT_TEXTS[pid] for pid in PROMPTS},
        "arms": {"arm_a": ARM_A_KEY, "arm_b": ARM_B_KEY},
        "source_hashes": {
            "t056_cpu_trajectories_compact_npz_sha256": cpu_npz_sha,
            "t055b_prior_embeds_npz_sha256": prior_npz_sha,
            "t055b_precomputed_latents_768_npz_sha256": lat55_npz_sha,
            "packed_t058_vis_latents_768_npz_sha256": latents_out_sha,
        },
        "decoder_abi": abi,
        "accounting": {
            "logical_image_slots": logical_slot_count,
            "duplicate_anchor_slots_deduplicated": sum(r["duplicate_slots_deduplicated"] for r in anchor_dedup_records),
            "unique_latent_state_slots": logical_slot_count - sum(r["duplicate_slots_deduplicated"] for r in anchor_dedup_records),
            "reused_existing_verified_frames": len(reused_frames),
            "new_unique_decoder_calls": new_unique_count,
            "physical_repeatability_probes": repeat_count,
            "planned_physical_decoder_calls": physical_calls,
            "max_decoder_calls_ceiling": MAX_DECODER_CALLS_CEILING,
            "blocked_ineligible_slots_count": len(blocked_slots),
            "prior_calls": PRIOR_CALLS_CAP,
            "training_updates": TRAINING_UPDATES_CAP,
            "operator_forwards": OPERATOR_FORWARDS_CAP,
        },
        "resource_estimate_from_t056_receipts": resources,
        "playback_and_discretization_policy": {
            "gif_fps_by_horizon": GIF_FPS_BY_HORIZON,
            "gif_frame_duration_ms": GIF_FRAME_DURATION_MS,
            "interpolated_intermediate_frames": 0,
            "progress_range": [0.0, 1.0],
            "discretization_note": "N30 is a finer discretization of progress 0..1, not an extended horizon > 1; gain-controlled Arm A inference is excluded from this baseline.",
            "contact_sheets": [
                "chronological_n5_6panel_per_prompt_arm",
                "chronological_n30_31panel_per_prompt_arm",
                "equal_progress_p00_p02_p04_p06_p08_p10_comparison_per_prompt",
            ],
            "mp4_auto_export": False,
        },
        "anchor_deduplication": anchor_dedup_records,
        "static_anchor_controls": static_controls,
        "reused_frames_manifest": reused_frames,
        "blocked_slots": blocked_slots,
        "blind_evaluation_protocol": blind_protocol,
        "render_jobs": render_jobs,
    }
    atomic_write_json(receipts_dir / "t058_vis_render_plan.json", plan)
    return plan
