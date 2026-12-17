#!/usr/bin/env python3
"""STC-T055-B Historical Prompts Qualitative Extension Core (v1).

Scientific & custody invariants:
- Zero optimizer / weight updates; prior immutable releases (T032..T055-A) remain untouched.
- Strict split custody preserved (`Reserve23`, `HELDOUT50`, `EXCLUDED13` never opened).
- Reproduces legacy notebook `NEGATIVE_PROMPT` via `prior(prompt=NEGATIVE_PROMPT).image_embeds`.
- Fixed frozen endpoints (`seed=42`: `shared_stage1`, `arm_a_sl1_local`, `arm_b_sl1_dir_mag`)
  and `768x768`, `50` steps, `guidance_scale=4.0`, `DDPMScheduler`, decoder `seed=8599`.
- Global decoder call ceiling: `130` (`120` main + `8` sparse GeoFeedback + `2` repeatability).
- Visual Artifact Economy Policy: every unique PNG saved once, manifest reuse at `p=0.0` and `p=0.2`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_unified_trainer_core_v2_2 as t044  # noqa: E402
import stc_stage_a_t053_full_trainer_core_v2 as t053  # noqa: E402
import stc_stage_a_t055_frozen_visual_core_v1 as t055_core  # noqa: E402
import stc_track_b_t051_core_v1 as t051_core  # noqa: E402

T055B_CORE_SCHEMA = "stage-a-t055b-historical-prompts-core-v1"
T055B_PRIOR_RECEIPT_SCHEMA = "stage-a-t055b-prior-embeds-receipt-v1"
T055B_PLAN_SCHEMA = "stage-a-t055b-render-plan-v1"

DECODER_HEIGHT = int(t055_core.DECODER_HEIGHT)  # 768
DECODER_WIDTH = int(t055_core.DECODER_WIDTH)  # 768
LATENT_CHANNELS = int(t055_core.LATENT_CHANNELS)  # 4
LATENT_HEIGHT = int(t055_core.LATENT_HEIGHT)  # 96
LATENT_WIDTH = int(t055_core.LATENT_WIDTH)  # 96
MOVQ_SCALE_FACTOR = int(t055_core.MOVQ_SCALE_FACTOR)  # 8
DECODER_NUM_INFERENCE_STEPS = int(t055_core.DECODER_NUM_INFERENCE_STEPS)  # 50
DECODER_GUIDANCE_SCALE = float(t055_core.DECODER_GUIDANCE_SCALE)  # 4.0
DECODER_DTYPE = str(t055_core.DECODER_DTYPE)  # "float16"
DECODER_SEED_MAIN = 8599
TRAIN_CHECKPOINT_SEED = 42
HISTORICAL_PRIOR_STEPS = 30
HISTORICAL_PRIOR_SEED = 0
HISTORICAL_PRIOR_GUIDANCE = 4.0
PRIOR_CALLS_EXPECTED = 6  # 1 historical NEGATIVE_PROMPT + 5 historical prompts
MAX_DECODER_CALLS_CEILING = 130
EMBED_DIM = int(t055_core.EMBED_DIM)  # 1280

STAGE1_KEY = t055_core.STAGE1_KEY
ARM_A_KEY = t055_core.ARM_A_KEY
ARM_B_KEY = t055_core.ARM_B_KEY

# Exact legacy Cell 15 negative prompt from Inference_spliter_incriment_dual.ipynb
HISTORICAL_NEGATIVE_PROMPT = (
    "\nmissing legs, extra arms, extra legs, fused fingers, too many fingers, extra fingers,\n"
    "mutated hands, poorly drawn hands, poorly drawn face, mutation, lowres, text, error,\n"
    "cropped, worst quality, low quality, jpeg artifacts, ugly, duplicate, morbid, mutilated,\n"
)

# Exact legacy Cell 16 prompt strings in deterministic evaluation order (`dog_grass` first)
HISTORICAL_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "prompt_id": "dog_grass",
        "prompt": "dog runs on the grass",
        "sparse_geofeedback": True,
        "repeat_target_condition": "anchor_z0",
        "repeat_target_ord": 0,
    },
    {
        "prompt_id": "green_suit",
        "prompt": (
            "The image features woman walks down a city street, "
            "she is dressed in a green suit. High definition, 4k"
        ),
        "sparse_geofeedback": False,
        "repeat_target_condition": None,
        "repeat_target_ord": None,
    },
    {
        "prompt_id": "colossal_dragon",
        "prompt": (
            "An epic landscape, a brave warrior fights a colossal dragon. "
            "This dragon flaps its wings and beats the warrior. High definition, 4k"
        ),
        "sparse_geofeedback": False,
        "repeat_target_condition": None,
        "repeat_target_ord": None,
    },
    {
        "prompt_id": "battement_frappe",
        "prompt": "beautiful silhouette shot of a ballerina dancer in doing of battement frappe",
        "sparse_geofeedback": False,
        "repeat_target_condition": None,
        "repeat_target_ord": None,
    },
    {
        "prompt_id": "phoenix_monet",
        "prompt": (
            "magnificent phoenix flapping wings, cosmic, dark, epic, cinematic, "
            "moonlight, stars, high resolution, texture, Oscar-Claude Monet"
        ),
        "sparse_geofeedback": True,
        "repeat_target_condition": "arm_b_s42_indep",
        "repeat_target_ord": 5,
    },
)

P_GRID: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
ORDINALS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
SPARSE_GEOFEEDBACK_ORDS: tuple[int, ...] = (3, 5)  # p=0.6, p=1.0

HISTORICAL_REFERENCE_METADATA: dict[str, Any] = {
    "notebook_path": "Inference_spliter_incriment_dual.ipynb",
    "cell15_height": 768,
    "cell15_width": 768,
    "cell15_num_steps_inf": 50,
    "cell15_seed": 8599,
    "cell22_step_rise": 0.01,
    "cell22_qty": 200,
    "cell22_subsample_slice": "[::40]",
    "cell32_39_regress_rise": 1e-25,
    "cell32_39_qty": 15,
    "cell32_39_subsample_slice": "[::3]",
    "cell32_39_rote_pow": 0,
    "dual_replay_executed": False,
}


class T055BError(RuntimeError):
    """Fail-closed exception for STC-T055-B."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return t055_core.sha256_file(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    t055_core.atomic_write_json(path, payload)


def prompt_spec_map() -> dict[str, dict[str, Any]]:
    return {str(p["prompt_id"]): dict(p) for p in HISTORICAL_PROMPTS}


def make_deterministic_initial_latent(prompt_id: str, noise_seed: int = DECODER_SEED_MAIN) -> torch.Tensor:
    """Create deterministic CPU float16 initial noise latent `(1, 4, 96, 96)` for 768x768 K22."""
    tag = f"t055b_k22_768_init_latent:{prompt_id}:seed{int(noise_seed)}"
    gen = torch.Generator(device="cpu").manual_seed(t055_core._deterministic_seed_int(tag))
    return torch.randn(
        (1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH),
        generator=gen,
        dtype=torch.float32,
    ).to(dtype=torch.float16)


def verify_split_custody_sealed(
    *,
    adapter_dir: Path = t055_core.DEFAULT_ADAPTER_DIR,
    splits_dir: Path = t055_core.DEFAULT_SPLITS_DIR,
    exclusion_manifest_path: Path = t055_core.DEFAULT_EXCLUSION_MANIFEST,
    rem215_manifest_path: Path = t055_core.DEFAULT_REM215_MANIFEST,
) -> dict[str, Any]:
    """Audit split metadata integrity without opening Reserve23/HELDOUT50/EXCLUDED13 tensors."""
    audit = t053.audit_500_1_metadata_only_v2(
        adapter_dir=adapter_dir,
        splits_dir=splits_dir,
        exclusion_manifest_path=exclusion_manifest_path,
        rem215_manifest_path=rem215_manifest_path,
        verify_canonical_shas=True,
    )
    return {
        "custody_audit_ok": True,
        "train364_count": len(audit["train364_ids"]),
        "dev50_count": len(audit["dev50_ids"]),
        "reserve23_opened": False,
        "heldout50_opened": False,
        "excluded13_opened": False,
        "data_source": "text_prompts_only_k22_prior",
    }


def load_t053_seed42_endpoints_and_verify(
    *,
    run_out_dir: Path = t055_core.DEFAULT_T053_RUN_OUT_DIR,
    config_path: Path = t055_core.DEFAULT_T053_CONFIG_PATH,
    device: torch.device,
) -> tuple[t053.T053V2TrainerConfig, Any, dict[str, Any], list[dict[str, Any]]]:
    """Load and SHA-verify only the `seed=42` frozen T053 V2 endpoints (Stage1, Arm A, Arm B)."""
    cfg_raw = t044.strict_json_loads(Path(config_path).read_bytes())
    cfg = t053.validate_t053_v2_config(cfg_raw, allow_synthetic_dim=False)
    core_v1 = t053.load_t032_core()
    summary_doc = t044.strict_json_loads((Path(run_out_dir) / "t053_v2_run_summary.json").read_bytes())

    final_step = int(cfg.stage1_updates) + int(cfg.stage2_updates)
    endpoints: dict[str, Any] = {}
    receipts: list[dict[str, Any]] = []

    specs = (
        (STAGE1_KEY, int(cfg.stage1_updates), None),
        (
            ARM_A_KEY,
            final_step,
            str(summary_doc["training_result"]["per_seed_arm_results"][str(TRAIN_CHECKPOINT_SEED)][ARM_A_KEY]["final_model_sha256"]),
        ),
        (
            ARM_B_KEY,
            final_step,
            str(summary_doc["training_result"]["per_seed_arm_results"][str(TRAIN_CHECKPOINT_SEED)][ARM_B_KEY]["final_model_sha256"]),
        ),
    )

    for arm_key, step, expect_digest in specs:
        ep_dir = Path(run_out_dir) / "checkpoints" / arm_key / f"seed_{TRAIN_CHECKPOINT_SEED}" / f"u{step}"
        man_path = ep_dir / "checkpoint_manifest.json"
        ms_path = ep_dir / "model_state.pt"
        rng_path = ep_dir / "rng_and_schedule_state.json"
        for req in (man_path, ms_path, rng_path):
            if not req.is_file():
                raise T055BError(f"Missing frozen T053 endpoint file: {req}")
        man_doc = json.loads(man_path.read_text(encoding="utf-8"))
        ms_sha = sha256_file(ms_path)
        if ms_sha != str(man_doc["files"]["model_state.pt"]["sha256"]):
            raise T055BError(f"model_state.pt SHA mismatch at {ep_dir}")

        model = core_v1.build_v3_ladder_model(
            cfg.arch_variant,
            d_model=cfg.d_model,
            transition_hidden_dim=min(128, cfg.d_model),
        ).to(device)
        ms_dict = torch.load(ms_path, map_location=device, weights_only=False)
        nonfinite = sum(
            int((~torch.isfinite(t)).sum().item())
            for t in ms_dict.values()
            if isinstance(t, torch.Tensor)
        )
        if nonfinite != 0:
            raise T055BError(f"Non-finite weights detected in {ep_dir}")
        model.load_state_dict(ms_dict, strict=True)
        model.eval()
        blocks = core_v1.classify_ladder_param_blocks(model)
        p_digest = core_v1._params_digest_subset(blocks["all_params"], torch)
        if expect_digest is not None and p_digest != expect_digest:
            raise T055BError(f"Param digest mismatch for {arm_key} seed {TRAIN_CHECKPOINT_SEED}: {p_digest} != {expect_digest}")
        endpoints[arm_key] = model
        receipts.append(
            {
                "arm_key": arm_key,
                "seed": int(TRAIN_CHECKPOINT_SEED),
                "step": int(step),
                "checkpoint_manifest_sha256": sha256_file(man_path),
                "model_state_sha256": ms_sha,
                "param_digest_sha256": p_digest,
                "nonfinite_elements": int(nonfinite),
            }
        )

    return cfg, core_v1, endpoints, receipts


def rollout_causal_incremental_cumulative_geofeedback(
    *,
    model: Any,
    core_v1: Any,
    anchor_lat: torch.Tensor,
    text_hidden_states: torch.Tensor,
    text_valid_mask: torch.Tensor,
    ords: Sequence[int],
    history_cap: int,
    device: torch.device,
) -> dict[str, Any]:
    """CPU-only causal cumulative GeoFeedback diagnostic (sequential step-to-step text rotation).

    Distinct from `use_geofeedback=True` in `t055_core.rollout_recursive_closed_loop`, which
    rotates the unmutated original `text_hidden_states` against `(anchor_lat, cur_state)`.
    """
    dev = device
    anchor_lat = anchor_lat.to(dev, dtype=torch.float32)
    th_step = text_hidden_states.to(dev, dtype=torch.float32).clone()
    tm = text_valid_mask.to(dev, dtype=torch.bool)
    denom = max(1, int(ords[-1]))

    states: dict[int, torch.Tensor] = {int(ords[0]): anchor_lat.detach().cpu()}
    hist_lat = anchor_lat.unsqueeze(1)
    hist_prog = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    hist_mask = torch.ones((1, 1), dtype=torch.bool, device=dev)

    cur_state = anchor_lat.clone()
    prev_state = anchor_lat.clone()
    prev_ord = int(ords[0])
    step_telemetry: list[dict[str, Any]] = []

    with torch.no_grad():
        for idx, t_ord in enumerate(ords[1:], start=1):
            fb = t053.apply_anchored_geometric_text_feedback(
                th_step,
                tm,
                prev_state,
                cur_state,
            )
            th_step = fb["text_hidden_states_out"].detach()
            gf_diag = {
                "variant": "causal_incremental_cumulative_cpu_only",
                "active_rotation_count": int(fb["active_rotation_count"]),
                "antipodal_fallback_count": int(fb["antipodal_fallback_count"]),
                "coincident_identity_count": int(fb["coincident_identity_count"]),
                "cos_u0_ui": float(fb["cos_u0_ui"].reshape(-1)[0].item()),
                "text_delta_max_abs": float((fb["text_hidden_states_out"] - th_step).abs().max().item()),
            }
            coord_5 = core_v1.schedule_coords_5tuple(int(ords[-1]) + 1, prev_ord, int(t_ord))
            coord_t = torch.tensor([coord_5], dtype=torch.float32, device=dev)
            pred_d = model(
                anchor_latent=anchor_lat,
                current_latent=cur_state,
                history_latents=hist_lat,
                history_progress=hist_prog,
                history_valid_mask=hist_mask,
                text_hidden_states=th_step,
                text_valid_mask=tm,
                transition=coord_t,
                mode="local",
            )["delta_local"]
            prev_state = cur_state.clone()
            cur_state = (cur_state + pred_d).detach()
            states[int(t_ord)] = cur_state.cpu()
            step_telemetry.append(
                {
                    "step_index": int(idx),
                    "from_ord": int(prev_ord),
                    "to_ord": int(t_ord),
                    "coord_5": [float(x) for x in coord_5],
                    "delta_norm": float(torch.linalg.vector_norm(pred_d).item()),
                    "state_norm": float(torch.linalg.vector_norm(cur_state).item()),
                    "geofeedback": gf_diag,
                }
            )
            p_next = torch.tensor([float(t_ord) / float(denom)], dtype=torch.float32, device=dev)
            hist_lat, hist_prog, hist_mask = t044._append_capped_history(
                hist_lat, hist_prog, hist_mask, cur_state, p_next, history_cap=history_cap
            )
            prev_ord = int(t_ord)

    return {
        "states_by_ordinal": states,
        "step_telemetry": step_telemetry,
    }


def compute_trajectory_diagnostics(
    *,
    anchor_lat: torch.Tensor,
    states_by_ord: Mapping[int, torch.Tensor],
    ords: Sequence[int] = ORDINALS,
) -> dict[str, Any]:
    """Compute anchor cosines, norms, cumulative path length, and net drift for 6-step trajectory."""
    a_flat = anchor_lat.reshape(-1).to(dtype=torch.float32)
    step_metrics: list[dict[str, Any]] = []
    cum_path_len = 0.0
    prev_vec: torch.Tensor | None = None

    for o in ords:
        src_t = anchor_lat if int(o) == 0 and 0 not in states_by_ord else states_by_ord[int(o)]
        vec = src_t.reshape(-1).to(dtype=torch.float32)
        step_dist = 0.0 if prev_vec is None else float(torch.linalg.vector_norm(vec - prev_vec).item())
        cum_path_len += step_dist
        step_metrics.append(
            {
                "ord": int(o),
                "p": round(float(o) / float(ords[-1]), 4),
                "norm": float(torch.linalg.vector_norm(vec).item()),
                "cos_vs_z0": t055_core._cosine_vec(a_flat, vec),
                "l2_from_z0": float(torch.linalg.vector_norm(vec - a_flat).item()),
                "step_l2": float(step_dist),
            }
        )
        prev_vec = vec

    final_vec = states_by_ord[int(ords[-1])].reshape(-1).to(dtype=torch.float32)
    net_disp = float(torch.linalg.vector_norm(final_vec - a_flat).item())
    return {
        "steps": step_metrics,
        "cumulative_path_l2": float(cum_path_len),
        "net_displacement_l2": float(net_disp),
        "straightness_ratio": (float(net_disp) / float(cum_path_len)) if cum_path_len > 1e-8 else None,
        "final_cos_vs_z0": t055_core._cosine_vec(a_flat, final_vec),
    }


def _assert_finite_tensor(name: str, arr: np.ndarray, expected_shape: tuple[int, ...]) -> torch.Tensor:
    t = torch.from_numpy(np.asarray(arr))
    if tuple(t.shape) != tuple(expected_shape):
        raise T055BError(f"Prior array {name} shape {tuple(t.shape)} != {expected_shape}")
    if not torch.all(torch.isfinite(t)):
        raise T055BError(f"Prior array {name} contains non-finite values")
    return t


def load_and_verify_prior_embeds(task_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, torch.Tensor]], torch.Tensor]:
    """Load `work/t055b_prior_embeds.npz` and verify `receipts/t055b_prior_embeds_receipt.json`."""
    task_dir = Path(task_dir).resolve()
    npz_path = task_dir / "work" / "t055b_prior_embeds.npz"
    rec_path = task_dir / "receipts" / "t055b_prior_embeds_receipt.json"
    if not npz_path.is_file() or not rec_path.is_file():
        raise T055BError(f"Missing Prior embeds outputs in {task_dir}; run prepare-prior first")

    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    if rec.get("schema") != T055B_PRIOR_RECEIPT_SCHEMA:
        raise T055BError(f"Unexpected prior receipt schema: {rec.get('schema')}")
    if str(rec.get("negative_prompt_sha256", "")) != sha256_bytes(HISTORICAL_NEGATIVE_PROMPT.encode("utf-8")):
        raise T055BError("Historical Cell 15 NEGATIVE_PROMPT SHA-256 mismatch")
    if str(rec.get("prior_embeds_npz_sha256", "")) != sha256_file(npz_path):
        raise T055BError("t055b_prior_embeds.npz SHA-256 mismatch")

    prompt_tensors: dict[str, dict[str, torch.Tensor]] = {}
    with np.load(npz_path, allow_pickle=False) as npz:
        if "negative_image_embeds" not in npz:
            raise T055BError("Missing negative_image_embeds in t055b_prior_embeds.npz")
        neg_emb = _assert_finite_tensor("negative_image_embeds", npz["negative_image_embeds"], (1, EMBED_DIM)).to(
            dtype=torch.float16
        )
        for pspec in HISTORICAL_PROMPTS:
            pid = str(pspec["prompt_id"])
            unclip = _assert_finite_tensor(f"unclip_emb_{pid}", npz[f"unclip_emb_{pid}"], (1, EMBED_DIM)).to(
                dtype=torch.float32
            )
            th = _assert_finite_tensor(f"text_hidden_{pid}", npz[f"text_hidden_{pid}"], (1, 77, EMBED_DIM)).to(
                dtype=torch.float32
            )
            te = _assert_finite_tensor(f"text_emb_{pid}", npz[f"text_emb_{pid}"], (1, EMBED_DIM)).to(
                dtype=torch.float32
            )
            prompt_tensors[pid] = {
                "unclip_emb": unclip,
                "text_hidden": th,
                "text_emb": te,
            }
    return rec, prompt_tensors, neg_emb


def build_t055b_prepare_and_plan(
    *,
    task_dir: Path,
    run_out_dir: Path = t055_core.DEFAULT_T053_RUN_OUT_DIR,
    config_path: Path = t055_core.DEFAULT_T053_CONFIG_PATH,
    adapter_dir: Path = t055_core.DEFAULT_ADAPTER_DIR,
    splits_dir: Path = t055_core.DEFAULT_SPLITS_DIR,
    exclusion_manifest_path: Path = t055_core.DEFAULT_EXCLUSION_MANIFEST,
    rem215_manifest_path: Path = t055_core.DEFAULT_REM215_MANIFEST,
    decoder_abi_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute CPU rollouts across all 5 historical prompts and freeze the 130-call T055-B render plan."""
    task_dir = Path(task_dir).resolve()
    work_dir = task_dir / "work"
    receipts_dir = task_dir / "receipts"
    work_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    custody = verify_split_custody_sealed(
        adapter_dir=adapter_dir,
        splits_dir=splits_dir,
        exclusion_manifest_path=exclusion_manifest_path,
        rem215_manifest_path=rem215_manifest_path,
    )
    prior_rec, prompt_tensors, neg_emb = load_and_verify_prior_embeds(task_dir)

    dev = torch.device("cpu")
    cfg, core_v1, endpoints, endpoint_receipts = load_t053_seed42_endpoints_and_verify(
        run_out_dir=run_out_dir,
        config_path=config_path,
        device=dev,
    )

    npz_arrays: dict[str, np.ndarray] = {
        "negative_image_embeds": neg_emb.detach().cpu().numpy().astype(np.float16),
    }
    render_jobs: list[dict[str, Any]] = []
    trajectory_manifests: dict[str, Any] = {}
    latent_diag_prompts: dict[str, Any] = {}
    geofeedback_semantic_prompts: dict[str, Any] = {}
    prompt_specs_out: list[dict[str, Any]] = []
    zero_errs: list[float] = []
    step1_dedup_errs: list[float] = []

    def _add_job(
        *,
        job_id: str,
        prompt_id: str,
        block: str,
        condition: str,
        ord_t: int,
        p_val: float,
        embed_tensor: torch.Tensor,
        embed_key: str,
        init_key: str,
        is_repeat_of: str | None = None,
    ) -> str:
        rel_png = f"frames/{prompt_id}/{job_id}.png"
        arr_f32 = embed_tensor.detach().cpu().reshape(1, EMBED_DIM).numpy().astype(np.float32)
        if not np.all(np.isfinite(arr_f32)):
            raise T055BError(f"Non-finite latent embedding for {job_id}")
        npz_arrays[embed_key] = arr_f32
        render_jobs.append(
            {
                "job_index": len(render_jobs),
                "job_id": job_id,
                "prompt_id": prompt_id,
                "block": block,
                "condition": condition,
                "ord": int(ord_t),
                "p": float(p_val),
                "seed": int(DECODER_SEED_MAIN),
                "checkpoint_seed": int(TRAIN_CHECKPOINT_SEED),
                "embed_npz_key": embed_key,
                "init_latent_npz_key": init_key,
                "output_png_relpath": rel_png,
                "is_repeat_of": is_repeat_of,
            }
        )
        return rel_png

    tm = torch.ones((1, 77), dtype=torch.bool, device=dev)

    for pspec in HISTORICAL_PROMPTS:
        pid = str(pspec["prompt_id"])
        pt = prompt_tensors[pid]
        anchor_lat = pt["unclip_emb"].to(dtype=torch.float32)
        th = pt["text_hidden"].to(dtype=torch.float32)
        init_lat = make_deterministic_initial_latent(pid, DECODER_SEED_MAIN)
        init_key = f"init_{pid}_s{DECODER_SEED_MAIN}"
        npz_arrays[init_key] = init_lat.detach().cpu().numpy().astype(np.float16)

        # Rollouts across frozen seed=42 endpoints (`target_ordinals = 1..5`, `n_frames = 6`)
        target_ords = ORDINALS[1:]
        s1_indep = t055_core.rollout_independent_rise(
            model=endpoints[STAGE1_KEY],
            core_v1=core_v1,
            anchor_lat=anchor_lat,
            text_h=th,
            text_m=tm,
            n_frames=len(ORDINALS),
            target_ordinals=target_ords,
        )
        arm_a_indep = t055_core.rollout_independent_rise(
            model=endpoints[ARM_A_KEY],
            core_v1=core_v1,
            anchor_lat=anchor_lat,
            text_h=th,
            text_m=tm,
            n_frames=len(ORDINALS),
            target_ordinals=target_ords,
        )
        arm_b_indep = t055_core.rollout_independent_rise(
            model=endpoints[ARM_B_KEY],
            core_v1=core_v1,
            anchor_lat=anchor_lat,
            text_h=th,
            text_m=tm,
            n_frames=len(ORDINALS),
            target_ordinals=target_ords,
        )
        arm_a_rec_fixed = t055_core.rollout_recursive_closed_loop(
            model=endpoints[ARM_A_KEY],
            core_v1=core_v1,
            anchor_lat=anchor_lat,
            text_h=th,
            text_m=tm,
            n_frames=len(ORDINALS),
            target_ordinals=target_ords,
            apply_geofeedback=False,
            history_cap=int(cfg.history_cap),
        )
        arm_b_rec_fixed = t055_core.rollout_recursive_closed_loop(
            model=endpoints[ARM_B_KEY],
            core_v1=core_v1,
            anchor_lat=anchor_lat,
            text_h=th,
            text_m=tm,
            n_frames=len(ORDINALS),
            target_ordinals=target_ords,
            apply_geofeedback=False,
            history_cap=int(cfg.history_cap),
        )
        arm_a_rec_gf_anchor = t055_core.rollout_recursive_closed_loop(
            model=endpoints[ARM_A_KEY],
            core_v1=core_v1,
            anchor_lat=anchor_lat,
            text_h=th,
            text_m=tm,
            n_frames=len(ORDINALS),
            target_ordinals=target_ords,
            apply_geofeedback=True,
            history_cap=int(cfg.history_cap),
        )
        arm_b_rec_gf_anchor = t055_core.rollout_recursive_closed_loop(
            model=endpoints[ARM_B_KEY],
            core_v1=core_v1,
            anchor_lat=anchor_lat,
            text_h=th,
            text_m=tm,
            n_frames=len(ORDINALS),
            target_ordinals=target_ords,
            apply_geofeedback=True,
            history_cap=int(cfg.history_cap),
        )
        arm_a_rec_gf_cumul = rollout_causal_incremental_cumulative_geofeedback(
            model=endpoints[ARM_A_KEY],
            core_v1=core_v1,
            anchor_lat=anchor_lat,
            text_hidden_states=th,
            text_valid_mask=tm,
            ords=ORDINALS,
            history_cap=int(cfg.history_cap),
            device=dev,
        )
        arm_b_rec_gf_cumul = rollout_causal_incremental_cumulative_geofeedback(
            model=endpoints[ARM_B_KEY],
            core_v1=core_v1,
            anchor_lat=anchor_lat,
            text_hidden_states=th,
            text_valid_mask=tm,
            ords=ORDINALS,
            history_cap=int(cfg.history_cap),
            device=dev,
        )

        # Invariant checks: step0 == 0.0 & step1 recursive == independent
        for res in (s1_indep, arm_a_indep, arm_b_indep, arm_a_rec_fixed, arm_b_rec_fixed, arm_a_rec_gf_anchor, arm_b_rec_gf_anchor):
            z_err = float(res["zero_step_max_abs_err"])
            zero_errs.append(z_err)
            if z_err > 1e-6:
                raise T055BError(f"Non-zero zero_step_max_abs_err={z_err} on {pid}")

        dedup_a_fixed = float(
            torch.max(torch.abs(arm_a_rec_fixed["states_by_ordinal"][1] - arm_a_indep["states_by_ordinal"][1])).item()
        )
        dedup_b_fixed = float(
            torch.max(torch.abs(arm_b_rec_fixed["states_by_ordinal"][1] - arm_b_indep["states_by_ordinal"][1])).item()
        )
        dedup_a_gf = float(
            torch.max(torch.abs(arm_a_rec_gf_anchor["states_by_ordinal"][1] - arm_a_indep["states_by_ordinal"][1])).item()
        )
        dedup_b_gf = float(
            torch.max(torch.abs(arm_b_rec_gf_anchor["states_by_ordinal"][1] - arm_b_indep["states_by_ordinal"][1])).item()
        )
        step1_dedup_errs.extend([dedup_a_fixed, dedup_b_fixed, dedup_a_gf, dedup_b_gf])
        if max(dedup_a_fixed, dedup_b_fixed, dedup_a_gf, dedup_b_gf) > 1e-6:
            raise T055BError(
                f"Step1 dedup drift on {pid}: a_fixed={dedup_a_fixed}, b_fixed={dedup_b_fixed}, "
                f"a_gf={dedup_a_gf}, b_gf={dedup_b_gf}"
            )

        # 1) Shared z0 anchor decode (1 call per prompt)
        anchor_job_id = f"{pid}_s{DECODER_SEED_MAIN}_anchor_z0_p00"
        anchor_rel = _add_job(
            job_id=anchor_job_id,
            prompt_id=pid,
            block="main",
            condition="anchor_z0",
            ord_t=0,
            p_val=0.0,
            embed_tensor=anchor_lat,
            embed_key=f"emb_{anchor_job_id}",
            init_key=init_key,
        )

        # Build canonical slot map for manifest reuse across regimes
        p_manifest: dict[str, dict[str, Any]] = {
            "s1_s42_indep": {
                "sequence_mode": "contiguous_gif",
                "frames": [{"ord": 0, "p": 0.0, "png_relpath": anchor_rel, "reused_from": anchor_job_id}],
            },
            "arm_a_s42_indep": {
                "sequence_mode": "contiguous_gif",
                "frames": [{"ord": 0, "p": 0.0, "png_relpath": anchor_rel, "reused_from": anchor_job_id}],
            },
            "arm_a_s42_rec_fixed": {
                "sequence_mode": "contiguous_gif",
                "frames": [{"ord": 0, "p": 0.0, "png_relpath": anchor_rel, "reused_from": anchor_job_id}],
            },
            "arm_b_s42_indep": {
                "sequence_mode": "contiguous_gif",
                "frames": [{"ord": 0, "p": 0.0, "png_relpath": anchor_rel, "reused_from": anchor_job_id}],
            },
            "arm_b_s42_rec_fixed": {
                "sequence_mode": "contiguous_gif",
                "frames": [{"ord": 0, "p": 0.0, "png_relpath": anchor_rel, "reused_from": anchor_job_id}],
            },
        }

        indep_map = {
            "s1_s42_indep": s1_indep["states_by_ordinal"],
            "arm_a_s42_indep": arm_a_indep["states_by_ordinal"],
            "arm_b_s42_indep": arm_b_indep["states_by_ordinal"],
        }
        indep_rels_by_arm_ord: dict[tuple[str, int], tuple[str, str]] = {}
        for cname, s_map in indep_map.items():
            for ord_t in ORDINALS[1:]:
                p_val = P_GRID[ord_t]
                jid = f"{pid}_s{DECODER_SEED_MAIN}_{cname}_p{int(round(p_val * 10)):02d}"
                rel_p = _add_job(
                    job_id=jid,
                    prompt_id=pid,
                    block="main",
                    condition=cname,
                    ord_t=ord_t,
                    p_val=p_val,
                    embed_tensor=s_map[ord_t],
                    embed_key=f"emb_{jid}",
                    init_key=init_key,
                )
                indep_rels_by_arm_ord[(cname, ord_t)] = (jid, rel_p)
                p_manifest[cname]["frames"].append(
                    {"ord": int(ord_t), "p": float(p_val), "png_relpath": rel_p, "reused_from": None}
                )

        # Recursive fixed text reuses ord=1 from indep[ord=1] via manifest; decodes ord=2..5 (4 calls)
        rec_fixed_pairs = (
            ("arm_a_s42_rec_fixed", "arm_a_s42_indep", arm_a_rec_fixed["states_by_ordinal"]),
            ("arm_b_s42_rec_fixed", "arm_b_s42_indep", arm_b_rec_fixed["states_by_ordinal"]),
        )
        for rec_name, indep_name, s_map in rec_fixed_pairs:
            step1_jid, step1_rel = indep_rels_by_arm_ord[(indep_name, 1)]
            p_manifest[rec_name]["frames"].append(
                {"ord": 1, "p": 0.2, "png_relpath": step1_rel, "reused_from": step1_jid}
            )
            for ord_t in ORDINALS[2:]:
                p_val = P_GRID[ord_t]
                jid = f"{pid}_s{DECODER_SEED_MAIN}_{rec_name}_p{int(round(p_val * 10)):02d}"
                rel_p = _add_job(
                    job_id=jid,
                    prompt_id=pid,
                    block="main",
                    condition=rec_name,
                    ord_t=ord_t,
                    p_val=p_val,
                    embed_tensor=s_map[ord_t],
                    embed_key=f"emb_{jid}",
                    init_key=init_key,
                )
                p_manifest[rec_name]["frames"].append(
                    {"ord": int(ord_t), "p": float(p_val), "png_relpath": rel_p, "reused_from": None}
                )

        # Sparse GeoFeedback calls only on dog_grass & phoenix_monet (ord=3, ord=5 -> 4 calls each)
        if bool(pspec["sparse_geofeedback"]):
            gf_pairs = (
                ("arm_a_s42_rec_geofeedback", "arm_a_s42_indep", arm_a_rec_gf_anchor["states_by_ordinal"]),
                ("arm_b_s42_rec_geofeedback", "arm_b_s42_indep", arm_b_rec_gf_anchor["states_by_ordinal"]),
            )
            for gf_name, indep_name, s_map in gf_pairs:
                step1_jid, step1_rel = indep_rels_by_arm_ord[(indep_name, 1)]
                p_manifest[gf_name] = {
                    "sequence_mode": "sparse_panel_only",
                    "frames": [
                        {"ord": 0, "p": 0.0, "png_relpath": anchor_rel, "reused_from": anchor_job_id},
                        {"ord": 1, "p": 0.2, "png_relpath": step1_rel, "reused_from": step1_jid},
                    ],
                }
                for ord_t in SPARSE_GEOFEEDBACK_ORDS:
                    p_val = P_GRID[ord_t]
                    jid = f"{pid}_s{DECODER_SEED_MAIN}_{gf_name}_p{int(round(p_val * 10)):02d}"
                    rel_p = _add_job(
                        job_id=jid,
                        prompt_id=pid,
                        block="sparse_geofeedback",
                        condition=gf_name,
                        ord_t=ord_t,
                        p_val=p_val,
                        embed_tensor=s_map[ord_t],
                        embed_key=f"emb_{jid}",
                        init_key=init_key,
                    )
                    p_manifest[gf_name]["frames"].append(
                        {"ord": int(ord_t), "p": float(p_val), "png_relpath": rel_p, "reused_from": None}
                    )

        # Explicit repeatability verification calls (2 total across suite)
        rep_cond = pspec["repeat_target_condition"]
        if rep_cond == "anchor_z0":
            rep_jid = f"{anchor_job_id}_REPEAT"
            _add_job(
                job_id=rep_jid,
                prompt_id=pid,
                block="repeatability",
                condition="repeat_anchor_z0",
                ord_t=0,
                p_val=0.0,
                embed_tensor=anchor_lat,
                embed_key=f"emb_{rep_jid}",
                init_key=init_key,
                is_repeat_of=anchor_job_id,
            )
        elif rep_cond == "arm_b_s42_indep":
            target_jid, _ = indep_rels_by_arm_ord[("arm_b_s42_indep", 5)]
            rep_jid = f"{target_jid}_REPEAT"
            _add_job(
                job_id=rep_jid,
                prompt_id=pid,
                block="repeatability",
                condition="repeat_arm_b_s42_indep_p10",
                ord_t=5,
                p_val=1.0,
                embed_tensor=arm_b_indep["states_by_ordinal"][5],
                embed_key=f"emb_{rep_jid}",
                init_key=init_key,
                is_repeat_of=target_jid,
            )

        trajectory_manifests[pid] = p_manifest

        # Record full CPU latent diagnostics + semantic GeoFB vs cumulative comparison
        diag_conds = {
            "s1_s42_indep": compute_trajectory_diagnostics(anchor_lat=anchor_lat, states_by_ord=s1_indep["states_by_ordinal"]),
            "arm_a_s42_indep": compute_trajectory_diagnostics(anchor_lat=anchor_lat, states_by_ord=arm_a_indep["states_by_ordinal"]),
            "arm_a_s42_rec_fixed": {
                **compute_trajectory_diagnostics(anchor_lat=anchor_lat, states_by_ord=arm_a_rec_fixed["states_by_ordinal"]),
                "step1_dedup_max_abs_err": dedup_a_fixed,
            },
            "arm_a_s42_rec_geofeedback_anchor_relative": {
                **compute_trajectory_diagnostics(anchor_lat=anchor_lat, states_by_ord=arm_a_rec_gf_anchor["states_by_ordinal"]),
                "step1_dedup_max_abs_err": dedup_a_gf,
                "step_telemetry": arm_a_rec_gf_anchor["step_telemetry"],
            },
            "arm_a_s42_rec_geofeedback_cumulative_cpu_only": {
                **compute_trajectory_diagnostics(anchor_lat=anchor_lat, states_by_ord=arm_a_rec_gf_cumul["states_by_ordinal"]),
                "step_telemetry": arm_a_rec_gf_cumul["step_telemetry"],
            },
            "arm_b_s42_indep": compute_trajectory_diagnostics(anchor_lat=anchor_lat, states_by_ord=arm_b_indep["states_by_ordinal"]),
            "arm_b_s42_rec_fixed": {
                **compute_trajectory_diagnostics(anchor_lat=anchor_lat, states_by_ord=arm_b_rec_fixed["states_by_ordinal"]),
                "step1_dedup_max_abs_err": dedup_b_fixed,
            },
            "arm_b_s42_rec_geofeedback_anchor_relative": {
                **compute_trajectory_diagnostics(anchor_lat=anchor_lat, states_by_ord=arm_b_rec_gf_anchor["states_by_ordinal"]),
                "step1_dedup_max_abs_err": dedup_b_gf,
                "step_telemetry": arm_b_rec_gf_anchor["step_telemetry"],
            },
            "arm_b_s42_rec_geofeedback_cumulative_cpu_only": {
                **compute_trajectory_diagnostics(anchor_lat=anchor_lat, states_by_ord=arm_b_rec_gf_cumul["states_by_ordinal"]),
                "step_telemetry": arm_b_rec_gf_cumul["step_telemetry"],
            },
        }
        latent_diag_prompts[pid] = {
            "prompt": str(pspec["prompt"]),
            "unclip_emb_norm": float(torch.linalg.vector_norm(anchor_lat).item()),
            "text_emb_norm": float(torch.linalg.vector_norm(pt["text_emb"]).item()),
            "text_hidden_norm": float(torch.linalg.vector_norm(th).item()),
            "conditions": diag_conds,
        }

        def _pair_diff(s_one: Mapping[int, torch.Tensor], s_two: Mapping[int, torch.Tensor]) -> dict[str, Any]:
            per_ord = {}
            for o in ORDINALS[1:]:
                v1 = s_one[o].reshape(-1).to(dtype=torch.float32)
                v2 = s_two[o].reshape(-1).to(dtype=torch.float32)
                per_ord[f"ord_{o}_p{int(round(P_GRID[o] * 10)):02d}"] = {
                    "l2_diff": float(torch.linalg.vector_norm(v1 - v2).item()),
                    "cos_between": t055_core._cosine_vec(v1, v2),
                }
            return per_ord

        geofeedback_semantic_prompts[pid] = {
            "arm_a": {
                "anchor_rel_vs_fixed": _pair_diff(arm_a_rec_gf_anchor["states_by_ordinal"], arm_a_rec_fixed["states_by_ordinal"]),
                "cumulative_cpu_only_vs_fixed": _pair_diff(arm_a_rec_gf_cumul["states_by_ordinal"], arm_a_rec_fixed["states_by_ordinal"]),
                "anchor_rel_vs_cumulative_cpu_only": _pair_diff(arm_a_rec_gf_anchor["states_by_ordinal"], arm_a_rec_gf_cumul["states_by_ordinal"]),
            },
            "arm_b": {
                "anchor_rel_vs_fixed": _pair_diff(arm_b_rec_gf_anchor["states_by_ordinal"], arm_b_rec_fixed["states_by_ordinal"]),
                "cumulative_cpu_only_vs_fixed": _pair_diff(arm_b_rec_gf_cumul["states_by_ordinal"], arm_b_rec_fixed["states_by_ordinal"]),
                "anchor_rel_vs_cumulative_cpu_only": _pair_diff(arm_b_rec_gf_anchor["states_by_ordinal"], arm_b_rec_gf_cumul["states_by_ordinal"]),
            },
        }
        p_jobs = [j for j in render_jobs if j["prompt_id"] == pid]
        prompt_specs_out.append(
            {
                **pspec,
                "planned_calls_total": len(p_jobs),
                "planned_calls_by_block": {
                    b: sum(1 for j in p_jobs if j["block"] == b)
                    for b in ("main", "sparse_geofeedback", "repeatability")
                },
                "step1_dedup_max_abs_err": max(dedup_a_fixed, dedup_b_fixed, dedup_a_gf, dedup_b_gf),
            }
        )

    if len(render_jobs) != MAX_DECODER_CALLS_CEILING:
        raise T055BError(f"Expected exactly {MAX_DECODER_CALLS_CEILING} planned calls, got {len(render_jobs)}")

    npz_path = work_dir / "t055b_precomputed_latents_768.npz"
    npz_tmp = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez(npz_tmp, **{k: npz_arrays[k] for k in sorted(npz_arrays.keys())})
    npz_tmp.replace(npz_path)
    npz_sha = sha256_file(npz_path)

    if decoder_abi_override is not None:
        t055b_abi = dict(decoder_abi_override)
    else:
        abi = t051_core.audit_decoder_abi(verify_files_exist=True)
        hf_cache = t051_core.default_hf_transformers_cache_dir()
        dec_snap = (
            hf_cache
            / f"models--{t051_core.EXPECTED_DECODER_REPO.replace('/', '--')}"
            / "snapshots"
            / t051_core.EXPECTED_DECODER_REV
        )
        movq_cfg = json.loads((dec_snap / "movq" / "config.json").read_text(encoding="utf-8"))
        unet_cfg = json.loads((dec_snap / "unet" / "config.json").read_text(encoding="utf-8"))
        movq_blocks = len(movq_cfg.get("down_block_types", []))
        computed_movq_scale = 2 ** max(0, movq_blocks - 1) if movq_blocks else MOVQ_SCALE_FACTOR
        if computed_movq_scale != MOVQ_SCALE_FACTOR:
            raise T055BError(f"Unexpected MoVQ scale factor {computed_movq_scale} != {MOVQ_SCALE_FACTOR}")
        t055b_abi = {
            **abi,
            "schema_version": "stage-a-t055b-decoder-abi-768-v1",
            "height": DECODER_HEIGHT,
            "width": DECODER_WIDTH,
            "latent_shape": [1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH],
            "movq_scale_factor_from_config": int(computed_movq_scale),
            "unet_in_channels": int(unet_cfg.get("in_channels", 4)),
            "unet_sample_size_native": int(unet_cfg.get("sample_size", 64)),
            "num_inference_steps": DECODER_NUM_INFERENCE_STEPS,
            "guidance_scale": DECODER_GUIDANCE_SCALE,
            "decoder_seed_main": DECODER_SEED_MAIN,
            "prior_calls_expected": PRIOR_CALLS_EXPECTED,
            "decoder_calls_ceiling": MAX_DECODER_CALLS_CEILING,
            "negative_prompt_semantics": "historical_encoders_k22_get_unclip_embeds_prompt_image_embeds",
            "negative_prompt_sha256": sha256_bytes(HISTORICAL_NEGATIVE_PROMPT.encode("utf-8")),
            "local_files_only": True,
        }

    abi_path = receipts_dir / "t055b_decoder_abi_768_audit.json"
    atomic_write_json(abi_path, t055b_abi)

    plan_doc = {
        "schema": T055B_PLAN_SCHEMA,
        "zero_training_updates": True,
        "custody": custody,
        "decoder_calls_ceiling": MAX_DECODER_CALLS_CEILING,
        "planned_decoder_calls": len(render_jobs),
        "block_counts": {
            b: sum(1 for j in render_jobs if j["block"] == b)
            for b in ("main", "sparse_geofeedback", "repeatability")
        },
        "prior_calls_in_prepare_prior": PRIOR_CALLS_EXPECTED,
        "prior_calls_in_run_visual": 0,
        "historical_reference_metadata": HISTORICAL_REFERENCE_METADATA,
        "negative_prompt_sha256": sha256_bytes(HISTORICAL_NEGATIVE_PROMPT.encode("utf-8")),
        "prior_embeds_receipt_sha256": sha256_file(receipts_dir / "t055b_prior_embeds_receipt.json"),
        "precomputed_latents_npz_relpath": "work/t055b_precomputed_latents_768.npz",
        "precomputed_latents_npz_sha256": npz_sha,
        "decoder_abi_sha256": sha256_file(abi_path),
        "endpoint_receipts": endpoint_receipts,
        "prompts": prompt_specs_out,
        "trajectory_manifests": trajectory_manifests,
        "render_jobs": render_jobs,
        "visual_artifact_economy_policy": {
            "single_copy_raw_pngs": True,
            "gif_only_for_contiguous_sequences": True,
            "auto_mp4_enabled": False,
            "manifest_reuse_p0_and_p02": True,
            "sparse_geofeedback_panel_only_no_fake_gif": True,
        },
        "all_fixtures_ok": True,
    }
    plan_path = receipts_dir / "t055b_render_plan.json"
    atomic_write_json(plan_path, plan_doc)

    diag_path = receipts_dir / "t055b_latent_diagnostics.json"
    atomic_write_json(
        diag_path,
        {
            "schema": "stage-a-t055b-latent-diagnostics-v1",
            "zero_training_updates": True,
            "zero_step_max_abs_err_global": max(zero_errs) if zero_errs else 0.0,
            "step1_dedup_max_abs_err_global": max(step1_dedup_errs) if step1_dedup_errs else 0.0,
            "prompts": latent_diag_prompts,
        },
    )

    gf_path = receipts_dir / "t055b_geofeedback_semantic_comparison.json"
    atomic_write_json(
        gf_path,
        {
            "schema": "stage-a-t055b-geofeedback-semantic-comparison-v1",
            "note": (
                "Explicitly separates causal non-mutating anchor-relative GeoFeedback (T053 training/eval rule, "
                "decoded sparsely at p=0.6 & p=1.0 on dog_grass & phoenix_monet) from causal incremental cumulative "
                "GeoFeedback (CPU-only latent diagnostic, 0 decoder calls)."
            ),
            "prompts": geofeedback_semantic_prompts,
        },
    )

    return {
        "ok": True,
        "all_fixtures_ok": True,
        "planned_decoder_calls": len(render_jobs),
        "block_counts": plan_doc["block_counts"],
        "zero_step_max_abs_err_global": max(zero_errs) if zero_errs else 0.0,
        "step1_dedup_max_abs_err_global": max(step1_dedup_errs) if step1_dedup_errs else 0.0,
        "render_plan_sha256": sha256_file(plan_path),
        "npz_sha256": npz_sha,
    }
