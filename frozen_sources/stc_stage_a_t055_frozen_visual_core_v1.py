#!/usr/bin/env python3
"""STC-T055 Frozen Historical Visual Validation Core (v1).

Strict scientific & custody rules:
- Zero optimizer / training updates; zero modification of T032..T053 immutable files.
- Reserve23, HELDOUT50, and EXCLUDED13 remain strictly sealed at every step.
- DEV50 cases are selected deterministically from metadata ONLY (quartiles of eligible TGIF-matched videos).
- Corrected T032 5-tuple coordinates (`core_v1.schedule_coords_5tuple`) everywhere.
- Exact K22 Decoder ABI target: 768x768, 50 steps, guidance 4.0, DDPMScheduler, float16, local cache only.
- Hard physical decoder call ceiling: 250 calls (126 main + 80 recursive + 30 cross-seed + 12 native E0/Ef + 2 repeat).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageSequence
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _resolve_repo_root() -> Path:
    abs_root = Path(os.path.abspath(__file__)).parent.parent.parent
    for cand in (Path.cwd(), abs_root, CONTROL_ROOT.parent):
        if (cand / "data" / "embeddings_500_1" / "manifest.json").is_file():
            return cand
    return abs_root


REPO_ROOT = _resolve_repo_root()

import stc_stage_a_t044_unified_trainer_core_v2_2 as t044  # noqa: E402
import stc_stage_a_t053_full_trainer_core_v2 as t053  # noqa: E402
import stc_stage_a_t053_v2_frozen_dev50_diagnostics_v1 as diag_v1  # noqa: E402
import stc_track_b_t051_core_v1 as t051_core  # noqa: E402

T055_CORE_SCHEMA = "stage-a-t055-frozen-visual-core-v1"
T055_PLAN_SCHEMA = "stage-a-t055-render-plan-v1"
T055_ERRATUM_REPRO_SCHEMA = "stage-a-t053-v2-dev50-paired-bootstrap-repro-v1"

DECODER_HEIGHT = 768
DECODER_WIDTH = 768
LATENT_CHANNELS = 4
LATENT_HEIGHT = 96  # 768 // 8 (MoVQ factor 8)
LATENT_WIDTH = 96
MOVQ_SCALE_FACTOR = 8
DECODER_NUM_INFERENCE_STEPS = 50
DECODER_GUIDANCE_SCALE = 4.0
DECODER_DTYPE = "float16"
DECODER_NOISE_SEEDS: tuple[int, ...] = (17, 42)
NEGATIVE_PRIOR_SEED = int(t051_core.NEGATIVE_PRIOR_SEED)
NEGATIVE_PRIOR_STEPS = int(t051_core.NEGATIVE_PRIOR_STEPS)
NEGATIVE_PROMPT_STANDARD = str(t051_core.NEGATIVE_PROMPT_STANDARD)
PRIOR_CALLS_CAP = 1
MAX_DECODER_CALLS_CEILING = 250
EMBED_DIM = 1280

DEFAULT_T053_RUN_OUT_DIR = CONTROL_ROOT / "tasks" / "T053_V2_LIVE_RUN" / "run_out"
DEFAULT_T053_CONFIG_PATH = SCRIPT_DIR / "stage_a_t053_full_trainer_train364_v2.template.json"
DEFAULT_ADAPTER_DIR = CONTROL_ROOT / "architect-workspace" / "500_1_safetensors_adapter"
DEFAULT_SPLITS_DIR = (
    CONTROL_ROOT
    / os.environ.get("STC_REPORTS_ROOT", "reports")
    / "03_coordination"
    / "architect_reports"
    / "R002_reconstructed_legacy_dual_design"
    / "R002_SPLIT_IDS"
)
DEFAULT_EXCLUSION_MANIFEST = (
    CONTROL_ROOT
    / os.environ.get("STC_REPORTS_ROOT", "reports")
    / "03_coordination"
    / "architect_reports"
    / "PHASE_1A_PREPARED_EMBEDDINGS"
    / "PHASE1A_500_1"
    / "STC_STAGE_A_TRAIN387_EXCLUSION_PACKAGE_20261125"
    / "stage_a_historical_train_exclusion_manifest_v1.json"
)
DEFAULT_REM215_MANIFEST = SCRIPT_DIR / "stage_a_v3_rem215_split_manifest_v1.json"


def _resolve_tgif_dir() -> Path:
    rel = Path("gateways") / "@_datasets" / "datasets" / "github" / "raingo" / "TGIF-Release"
    for base in (CONTROL_ROOT.parent.parent, CONTROL_ROOT, REPO_ROOT):
        cand = base / rel
        if cand.is_dir():
            return cand
    return CONTROL_ROOT.parent.parent / rel


DEFAULT_TGIF_DIR = _resolve_tgif_dir()

PREDECLARED_DEV50_CASES: tuple[dict[str, Any], ...] = (
    {
        "case_id": "c01",
        "id_movi": "17858",
        "quartile_index": 8,
        "selection_role": "quartile_p25_short",
    },
    {
        "case_id": "c02",
        "id_movi": "30122",
        "quartile_index": 17,
        "selection_role": "quartile_p50_median",
    },
    {
        "case_id": "c03",
        "id_movi": "11647",
        "quartile_index": 26,
        "selection_role": "quartile_p75_long",
    },
)

SEED_42 = 42
ALL_SEEDS: tuple[int, ...] = (17, 42, 101)
STAGE1_KEY = "shared_stage1"
ARM_A_KEY = "arm_a_sl1_local"
ARM_B_KEY = "arm_b_sl1_dir_mag"


class T055Error(RuntimeError):
    """Fail-closed exception for STC-T055."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    t044.atomic_write_json(path, t044.sanitize_host_text_or_obj(payload))


def _deterministic_seed_int(tag: str) -> int:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def make_deterministic_initial_latent(case_id: str, noise_seed: int) -> torch.Tensor:
    """Create deterministic CPU float16 initial noise latent `(1, 4, 96, 96)` for 768x768 K22."""
    gen = torch.Generator(device="cpu").manual_seed(
        _deterministic_seed_int(f"t055_k22_768_init_latent:{case_id}:seed{int(noise_seed)}")
    )
    return torch.randn(
        (1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH),
        generator=gen,
        dtype=torch.float32,
    ).to(dtype=torch.float16)


def equispaced_six_ordinals(n_frames: int) -> list[int]:
    if int(n_frames) < 6:
        raise T055Error(f"Expected n_frames >= 6, got {n_frames}")
    step_ords = [int(round(i * (int(n_frames) - 1) / 5.0)) for i in range(6)]
    if step_ords[0] != 0 or step_ords[-1] != (int(n_frames) - 1) or len(set(step_ords)) != 6:
        raise T055Error(f"Invalid equispaced 6 ordinals for n_frames={n_frames}: {step_ords}")
    if any(step_ords[i] >= step_ords[i + 1] for i in range(5)):
        raise T055Error(f"Non-strictly increasing ordinals: {step_ords}")
    return step_ords


def resolve_tgif_tsv_path(tgif_dir: Path) -> Path:
    for rel in (Path("upstream") / "data" / "tgif-v1.0.tsv", Path("data") / "tgif-v1.0.tsv"):
        cand = Path(tgif_dir) / rel
        if cand.is_file():
            return cand
    raise T055Error(f"Missing TGIF metadata TSV under {tgif_dir}")


def load_tgif_metadata_index(tgif_dir: Path) -> list[tuple[str, str]]:
    """Read TGIF-Release `tgif-v1.0.tsv` keyed by 0-based row string."""
    tsv_path = resolve_tgif_tsv_path(tgif_dir)
    rows: list[tuple[str, str]] = []
    with tsv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for line_parts in reader:
            if len(line_parts) < 2:
                rows.append(("", ""))
                continue
            rows.append((str(line_parts[0]).strip(), str(line_parts[1]).strip()))
    return rows


def resolve_dev50_tgif_case_pool(
    *,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    exclusion_manifest_path: Path = DEFAULT_EXCLUSION_MANIFEST,
    rem215_manifest_path: Path = DEFAULT_REM215_MANIFEST,
    tgif_dir: Path = DEFAULT_TGIF_DIR,
) -> dict[str, Any]:
    """Deterministically verify & select the 3 predeclared DEV50 quartile cases from metadata only."""
    audit = t053.audit_500_1_metadata_only_v2(
        adapter_dir=adapter_dir,
        splits_dir=splits_dir,
        exclusion_manifest_path=exclusion_manifest_path,
        rem215_manifest_path=rem215_manifest_path,
        verify_canonical_shas=True,
    )
    tgif_rows = load_tgif_metadata_index(tgif_dir)

    dev50_ids = sorted(str(x) for x in audit["dev50_ids"])
    eligible: list[dict[str, Any]] = []
    for vid in dev50_ids:
        if not vid.isdigit():
            continue
        row_idx = int(vid)
        if row_idx < 0 or row_idx >= len(tgif_rows):
            continue
        frames_list = [int(x) for x in audit["frames_by_id"].get(vid, [])]
        n_frames = len(frames_list)
        if n_frames < 16 or frames_list != list(range(n_frames)):
            continue
        url, caption = tgif_rows[row_idx]
        if not url.endswith(".gif"):
            continue
        url_sha = hashlib.sha256(url.encode("utf-8")).hexdigest()
        gif_rel = Path("gifs") / url_sha[:2] / f"{url_sha}.gif"
        gif_path = Path(tgif_dir) / gif_rel
        if not gif_path.is_file():
            continue
        # Count actual GIF frames without touching Reserve23/HELDOUT50/EXCLUDED13 tensors
        with Image.open(gif_path) as im_gif:
            actual_gif_frames = sum(1 for _ in ImageSequence.Iterator(im_gif))
        if actual_gif_frames != n_frames:
            continue
        eligible.append(
            {
                "id_movi": vid,
                "n_frames": n_frames,
                "gif_relpath": str(gif_rel).replace("\\", "/"),
                "gif_sha256": sha256_file(gif_path),
                "caption": caption,
                "ords": equispaced_six_ordinals(n_frames),
            }
        )

    eligible.sort(key=lambda r: (int(r["n_frames"]), str(r["id_movi"])))
    if len(eligible) < 30:
        raise T055Error(f"Expected >= 30 eligible DEV50 TGIF matches, found {len(eligible)}")

    selected: list[dict[str, Any]] = []
    for spec in PREDECLARED_DEV50_CASES:
        q_idx = int(spec["quartile_index"])
        cand = dict(eligible[q_idx])
        if str(cand["id_movi"]) != str(spec["id_movi"]):
            raise T055Error(
                f"DEV50 metadata selection drift at index {q_idx}: expected {spec['id_movi']}, got {cand['id_movi']}"
            )
        cand["case_id"] = str(spec["case_id"])
        cand["quartile_index"] = q_idx
        cand["selection_role"] = str(spec["selection_role"])
        selected.append(cand)

    return {
        "audit": audit,
        "eligible_count": len(eligible),
        "dev50_total": len(dev50_ids),
        "selected_cases": selected,
    }


def extract_tgif_case_frames(
    selected_cases: Sequence[Mapping[str, Any]],
    *,
    tgif_dir: Path = DEFAULT_TGIF_DIR,
    out_real_dir: Path,
    target_size: tuple[int, int] = (DECODER_WIDTH, DECODER_HEIGHT),
) -> dict[tuple[str, int], Path]:
    """Extract the 6 ground-truth RGB frames per selected DEV50 TGIF GIF into PNGs at 768x768."""
    saved: dict[tuple[str, int], Path] = {}
    out_real_dir = Path(out_real_dir)
    for case in selected_cases:
        cid = str(case["case_id"])
        gif_path = Path(tgif_dir) / str(case["gif_relpath"])
        ords = [int(x) for x in case["ords"]]
        wanted = set(ords)
        c_dir = out_real_dir / cid
        c_dir.mkdir(parents=True, exist_ok=True)
        extracted: dict[int, Image.Image] = {}
        with Image.open(gif_path) as im_gif:
            for f_idx, frame in enumerate(ImageSequence.Iterator(im_gif)):
                if f_idx in wanted:
                    extracted[f_idx] = frame.convert("RGB").resize(target_size, resample=Image.BICUBIC)
        if set(extracted.keys()) != wanted:
            raise T055Error(f"Failed to extract all ordinals {ords} from {gif_path}")
        for ord_t in ords:
            out_p = c_dir / f"real_t{ord_t:02d}.png"
            extracted[ord_t].save(out_p, format="PNG")
            saved[(cid, ord_t)] = out_p
    return saved


def load_t053_endpoints_and_verify(
    *,
    run_out_dir: Path = DEFAULT_T053_RUN_OUT_DIR,
    config_path: Path = DEFAULT_T053_CONFIG_PATH,
    device: torch.device,
) -> tuple[t053.T053V2TrainerConfig, Any, dict[str, dict[int, Any]], list[dict[str, Any]]]:
    """Load and SHA-verify all 9 preserved T053 V2 endpoints (3 Stage1 + 6 Stage2)."""
    cfg_raw = t044.strict_json_loads(Path(config_path).read_bytes())
    cfg = t053.validate_t053_v2_config(cfg_raw, allow_synthetic_dim=False)
    core_v1 = t053.load_t032_core()
    summary_doc = t044.strict_json_loads((Path(run_out_dir) / "t053_v2_run_summary.json").read_bytes())

    models: dict[str, dict[int, Any]] = {STAGE1_KEY: {}, ARM_A_KEY: {}, ARM_B_KEY: {}}
    receipts: list[dict[str, Any]] = []
    final_step = int(cfg.stage1_updates) + int(cfg.stage2_updates)

    def _load_one(arm_key: str, step: int, seed: int, expect_param_digest: str | None = None) -> None:
        ep_dir = Path(run_out_dir) / "checkpoints" / arm_key / f"seed_{seed}" / f"u{step}"
        man_path = ep_dir / "checkpoint_manifest.json"
        ms_path = ep_dir / "model_state.pt"
        rng_path = ep_dir / "rng_and_schedule_state.json"
        for req in (man_path, ms_path, rng_path):
            if not req.is_file():
                raise T055Error(f"Missing preserved T053 endpoint file: {req}")
        man_doc = json.loads(man_path.read_text(encoding="utf-8"))
        ms_sha = sha256_file(ms_path)
        if ms_sha != str(man_doc["files"]["model_state.pt"]["sha256"]):
            raise T055Error(f"model_state.pt SHA mismatch at {ep_dir}")

        model = core_v1.build_v3_ladder_model(
            cfg.arch_variant,
            d_model=cfg.d_model,
            transition_hidden_dim=min(128, cfg.d_model),
        ).to(device)
        ms_dict = torch.load(ms_path, map_location=device, weights_only=False)
        nonfinite = sum(int((~torch.isfinite(t)).sum().item()) for t in ms_dict.values() if isinstance(t, torch.Tensor))
        if nonfinite != 0:
            raise T055Error(f"Non-finite weights detected in {ep_dir}")
        model.load_state_dict(ms_dict, strict=True)
        model.eval()
        blocks = core_v1.classify_ladder_param_blocks(model)
        p_digest = core_v1._params_digest_subset(blocks["all_params"], torch)
        if expect_param_digest is not None and p_digest != expect_param_digest:
            raise T055Error(f"Param digest mismatch for {arm_key} seed {seed}: {p_digest} != {expect_param_digest}")
        models[arm_key][int(seed)] = model
        receipts.append(
            {
                "arm_key": arm_key,
                "seed": int(seed),
                "step": int(step),
                "checkpoint_manifest_sha256": sha256_file(man_path),
                "model_state_sha256": ms_sha,
                "param_digest_sha256": p_digest,
                "nonfinite_elements": int(nonfinite),
            }
        )

    for s in ALL_SEEDS:
        _load_one(STAGE1_KEY, int(cfg.stage1_updates), s, None)
        for arm_key in (ARM_A_KEY, ARM_B_KEY):
            exp_dig = str(summary_doc["training_result"]["per_seed_arm_results"][str(s)][arm_key]["final_model_sha256"])
            _load_one(arm_key, final_step, s, exp_dig)

    return cfg, core_v1, models, receipts


def rollout_independent_rise(
    *,
    model: Any,
    core_v1: Any,
    anchor_lat: torch.Tensor,
    text_h: torch.Tensor,
    text_m: torch.Tensor,
    n_frames: int,
    target_ordinals: Sequence[int],
) -> dict[str, Any]:
    """Roll out independent-rise transitions from anchor z_0 using corrected T032 5-tuple coords."""
    dev = anchor_lat.device
    th = text_h.unsqueeze(0) if text_h.ndim == 2 else text_h
    tm = text_m.unsqueeze(0) if text_m.ndim == 1 else text_m
    hist_lat = anchor_lat.unsqueeze(1)
    hist_prog = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    hist_mask = torch.ones((1, 1), dtype=torch.bool, device=dev)

    with torch.no_grad():
        zero_out = model(
            anchor_latent=anchor_lat,
            current_latent=anchor_lat,
            history_latents=hist_lat,
            history_progress=hist_prog,
            history_valid_mask=hist_mask,
            text_hidden_states=th,
            text_valid_mask=tm,
            transition=torch.zeros((1, 5), dtype=torch.float32, device=dev),
            mode="local",
        )["delta_local"]
        zero_max_abs = float(zero_out.abs().max().item())
        if zero_max_abs != 0.0:
            raise T055Error(f"Zero-step identity violation in independent_rise: {zero_max_abs}")

        states: dict[int, torch.Tensor] = {}
        step_telemetry: list[dict[str, Any]] = []
        for t_ord in target_ordinals:
            coord_5 = core_v1.schedule_coords_5tuple(int(n_frames), 0, int(t_ord))
            if not (float(coord_5[0]) > 0.0 and float(coord_5[3]) > 0.0):
                raise T055Error(f"Invalid corrected T032 coord for 0->{t_ord} (N={n_frames}): {coord_5}")
            coord_t = torch.tensor([coord_5], dtype=torch.float32, device=dev)
            pred_d = model(
                anchor_latent=anchor_lat,
                current_latent=anchor_lat,
                history_latents=hist_lat,
                history_progress=hist_prog,
                history_valid_mask=hist_mask,
                text_hidden_states=th,
                text_valid_mask=tm,
                transition=coord_t,
                mode="local",
            )["delta_local"]
            pred_z = (anchor_lat + pred_d).detach()
            states[int(t_ord)] = pred_z.cpu()
            step_telemetry.append(
                {
                    "from_ord": 0,
                    "to_ord": int(t_ord),
                    "coord_5": [float(x) for x in coord_5],
                    "delta_norm": float(torch.linalg.vector_norm(pred_d).item()),
                    "state_norm": float(torch.linalg.vector_norm(pred_z).item()),
                }
            )
    return {
        "zero_step_max_abs_err": zero_max_abs,
        "states_by_ordinal": states,
        "step_telemetry": step_telemetry,
    }


def rollout_recursive_closed_loop(
    *,
    model: Any,
    core_v1: Any,
    anchor_lat: torch.Tensor,
    text_h: torch.Tensor,
    text_m: torch.Tensor,
    n_frames: int,
    target_ordinals: Sequence[int],
    apply_geofeedback: bool,
    history_cap: int = 16,
) -> dict[str, Any]:
    """Closed-loop causal recursive rollout over ordered target_ordinals (0 -> o1 -> o2 -> ... -> o5)."""
    dev = anchor_lat.device
    th = text_h.unsqueeze(0) if text_h.ndim == 2 else text_h
    tm = text_m.unsqueeze(0) if text_m.ndim == 1 else text_m
    denom = max(1, int(n_frames) - 1)

    cur_state = anchor_lat
    hist_lat = anchor_lat.unsqueeze(1)
    hist_prog = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    hist_mask = torch.ones((1, 1), dtype=torch.bool, device=dev)
    prev_ord = 0

    with torch.no_grad():
        zero_out = model(
            anchor_latent=anchor_lat,
            current_latent=cur_state,
            history_latents=hist_lat,
            history_progress=hist_prog,
            history_valid_mask=hist_mask,
            text_hidden_states=th,
            text_valid_mask=tm,
            transition=torch.zeros((1, 5), dtype=torch.float32, device=dev),
            mode="local",
        )["delta_local"]
        zero_max_abs = float(zero_out.abs().max().item())
        if zero_max_abs != 0.0:
            raise T055Error(f"Zero-step identity violation in recursive rollout: {zero_max_abs}")

        states: dict[int, torch.Tensor] = {}
        step_telemetry: list[dict[str, Any]] = []
        for idx, t_ord in enumerate(target_ordinals):
            if int(t_ord) <= prev_ord:
                raise T055Error(f"Non-monotonic target_ordinals in recursive rollout: {prev_ord} -> {t_ord}")
            coord_5 = core_v1.schedule_coords_5tuple(int(n_frames), int(prev_ord), int(t_ord))
            if not (float(coord_5[0]) > 0.0):
                raise T055Error(f"Zero local_step in recursive rollout {prev_ord}->{t_ord}: {coord_5}")
            coord_t = torch.tensor([coord_5], dtype=torch.float32, device=dev)

            if apply_geofeedback:
                gf = t053.apply_anchored_geometric_text_feedback(th, tm, anchor_lat, cur_state)
                th_step = gf["text_hidden_states_out"]
                gf_diag = {
                    "active_rotation_count": int(gf["active_rotation_count"]),
                    "antipodal_fallback_count": int(gf["antipodal_fallback_count"]),
                    "coincident_identity_count": int(gf["coincident_identity_count"]),
                    "cos_u0_ui": float(gf["cos_u0_ui"].reshape(-1)[0].item()),
                    "text_delta_max_abs": float((th_step - th).abs().max().item()),
                }
                if idx == 0 and gf_diag["text_delta_max_abs"] > 1e-6:
                    raise T055Error(
                        f"Expected coincident identity at step 0 (cur==anchor), got delta={gf_diag['text_delta_max_abs']}"
                    )
            else:
                th_step = th
                gf_diag = None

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
        "zero_step_max_abs_err": zero_max_abs,
        "states_by_ordinal": states,
        "step_telemetry": step_telemetry,
    }


def _cosine_vec(a: torch.Tensor, b: torch.Tensor) -> float | None:
    na = float(torch.linalg.vector_norm(a).item())
    nb = float(torch.linalg.vector_norm(b).item())
    if na <= 1e-8 or nb <= 1e-8:
        return None
    val = float(torch.dot(a.reshape(-1), b.reshape(-1)).item() / (na * nb))
    return max(-1.0, min(1.0, val))


def export_t053_dev50_paired_bootstrap_repro(
    *,
    run_out_dir: Path = DEFAULT_T053_RUN_OUT_DIR,
    diagnostics_json_path: Path | None = None,
    config_path: Path = DEFAULT_T053_CONFIG_PATH,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    exclusion_manifest_path: Path = DEFAULT_EXCLUSION_MANIFEST,
    rem215_manifest_path: Path = DEFAULT_REM215_MANIFEST,
    out_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Export sanitized DEV50 per-video paired values (50x3x2), common support masks & B=2000 repro."""
    cfg_raw = t044.strict_json_loads(Path(config_path).read_bytes())
    cfg = t053.validate_t053_v2_config(cfg_raw, allow_synthetic_dim=False)
    core_v1 = t053.load_t032_core()

    loaded = t053.load_500_1_legal_split_tensors_v2(
        adapter_dir=adapter_dir,
        splits_dir=splits_dir,
        exclusion_manifest_path=exclusion_manifest_path,
        rem215_manifest_path=rem215_manifest_path,
        open_dev50=True,
        open_reserve23=False,
        open_heldout50=False,
        open_excluded13=False,
    )
    audit = loaded["audit"]
    tensors_by_id = loaded["tensors"]
    train_ids = list(audit["train364_ids"])
    eval_ids = sorted(str(x) for x in audit["dev50_ids"])
    frames_by_id = dict(audit["frames_by_id"])

    train_deltas = []
    for vid in sorted(train_ids):
        px = tensors_by_id[str(vid)]["proxy"]
        if int(px.size(0)) >= 2:
            train_deltas.append((px[1:] - px[:-1]).reshape(-1, px.size(-1)).mean(dim=0))
    fit_mean_delta = torch.stack(train_deltas, dim=0).mean(dim=0)

    corr_items, wrong_map = diag_v1._build_eval_items_like_runner(
        eval_ids=eval_ids,
        frames_by_id=frames_by_id,
        tensors_by_id=tensors_by_id,
        history_cap=cfg.history_cap,
        core_v1=core_v1,
        fix_anchor_coords=True,
    )

    final_step = int(cfg.stage1_updates) + int(cfg.stage2_updates)
    indep_res: dict[str, dict[str, Any]] = {ARM_A_KEY: {}, ARM_B_KEY: {}}
    causal_res: dict[str, dict[str, Any]] = {ARM_A_KEY: {}, ARM_B_KEY: {}}
    for s in ALL_SEEDS:
        sk = str(s)
        for arm_key in (ARM_A_KEY, ARM_B_KEY):
            ep_dir = Path(run_out_dir) / "checkpoints" / arm_key / f"seed_{s}" / f"u{final_step}"
            model = core_v1.build_v3_ladder_model(
                cfg.arch_variant,
                d_model=cfg.d_model,
                transition_hidden_dim=min(128, cfg.d_model),
            ).to(device)
            ms = torch.load(ep_dir / "model_state.pt", map_location=device, weights_only=False)
            model.load_state_dict(ms, strict=True)
            model.eval()
            indep_res[arm_key][sk] = diag_v1._evaluate_frozen_diagnostics_for_model(
                model,
                corr_items,
                tensors_by_id=tensors_by_id,
                wrong_text_map=wrong_map,
                fit_mean_delta=fit_mean_delta,
                independent_rise_mode=True,
                core_v1=core_v1,
                device=device,
            )
            causal_res[arm_key][sk] = diag_v1._evaluate_frozen_diagnostics_for_model(
                model,
                corr_items,
                tensors_by_id=tensors_by_id,
                wrong_text_map=wrong_map,
                fit_mean_delta=fit_mean_delta,
                independent_rise_mode=False,
                core_v1=core_v1,
                device=device,
            )

    def _build_regime_section(res_map: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        metrics = ("sl1", "cos_1e4", "cos_1e6", "mag_1e4", "mag_1e6", "k1_sl1", "k1_cos_1e4", "k1_mag_1e4")
        per_video_rows: list[dict[str, Any]] = []
        for idx, vid in enumerate(eval_ids):
            row: dict[str, Any] = {
                "dev50_index": int(idx),
                "id_movi": vid,
                "n_frames": int(len(frames_by_id[vid])),
                "per_seed": {},
            }
            for s in ALL_SEEDS:
                sk = str(s)
                pa = res_map[ARM_A_KEY][sk]["per_video"]
                pb = res_map[ARM_B_KEY][sk]["per_video"]
                s_entry: dict[str, Any] = {}
                for m in metrics:
                    va = pa[m].get(vid)
                    vb = pb[m].get(vid)
                    s_entry[m] = {
                        "arm_a": float(va) if va is not None else None,
                        "arm_b": float(vb) if vb is not None else None,
                        "diff_b_minus_a": (float(vb) - float(va)) if (va is not None and vb is not None) else None,
                        "in_common_support": bool(va is not None and vb is not None),
                    }
                row["per_seed"][sk] = s_entry
            per_video_rows.append(row)

        boot = {
            m: diag_v1._paired_arm_bootstrap_across_seeds(
                {str(s): res_map[ARM_A_KEY][str(s)]["per_video"][m] for s in ALL_SEEDS},
                {str(s): res_map[ARM_B_KEY][str(s)]["per_video"][m] for s in ALL_SEEDS},
            )
            for m in metrics
        }
        common_support_counts = {
            m: {
                "per_seed": {
                    str(s): len(
                        set(res_map[ARM_A_KEY][str(s)]["per_video"][m].keys())
                        & set(res_map[ARM_B_KEY][str(s)]["per_video"][m].keys())
                    )
                    for s in ALL_SEEDS
                },
                "pooled_n": int(boot[m]["pooled_3seed_avg_per_video"]["n"]),
            }
            for m in metrics
        }
        transition_mask_counts = {
            str(s): {
                arm_key: dict(res_map[arm_key][str(s)]["support_and_coverage"])
                for arm_key in (ARM_A_KEY, ARM_B_KEY)
            }
            for s in ALL_SEEDS
        }
        return {
            "total_eval_items": len(corr_items),
            "common_support_counts": common_support_counts,
            "transition_mask_counts": transition_mask_counts,
            "paired_bootstrap_b2000_rng17": boot,
            "per_video_paired_values": per_video_rows,
        }

    repro_doc: dict[str, Any] = {
        "schema": T055_ERRATUM_REPRO_SCHEMA,
        "zero_training_updates": True,
        "dev50_videos_count": len(eval_ids),
        "bootstrap_params": {"n_boot": 2000, "rng_seed": 17, "percentile_method": "linear"},
        "metric_polarity_definitions": {
            "cos_gt_0": "higher is better; positive diff (ArmB - ArmA) favors ArmB",
            "sl1": "lower is better; positive diff (ArmB - ArmA) is ADVERSE SL1 regression for ArmB",
            "mag_log_err": "lower is better; negative diff (ArmB - ArmA) favors ArmB",
        },
        "independent_rise_corrected": _build_regime_section(indep_res),
        "causal_corrected": _build_regime_section(causal_res),
    }

    if diagnostics_json_path is None:
        cand = Path(run_out_dir).parent / "diagnostics" / "t053_v2_frozen_dev50_diagnostics.json"
        if cand.is_file():
            diagnostics_json_path = cand

    parity_checks: dict[str, Any] = {}
    if diagnostics_json_path is not None and diagnostics_json_path.is_file():
        orig = json.loads(diagnostics_json_path.read_text(encoding="utf-8"))
        map_pairs = (
            ("independent_rise_corrected", "primary_independent_rise_corrected_comparison"),
            ("causal_corrected", "causal_corrected_comparison"),
        )
        key_map = (("cos_1e4", "cos_1e4"), ("cos_1e6", "cos_1e6"), ("sl1", "sl1"), ("mag_1e4", "mag_log_err_1e4"))
        max_abs_err = 0.0
        for r_sec, o_sec in map_pairs:
            for r_k, o_k in key_map:
                rp = repro_doc[r_sec]["paired_bootstrap_b2000_rng17"][r_k]["pooled_3seed_avg_per_video"]
                op = orig[o_sec][o_k]["pooled_3seed_avg_per_video"]
                for fld in ("mean", "ci95_low", "ci95_high", "arm_a_3seed_mean", "arm_b_3seed_mean"):
                    diff = abs(float(rp[fld]) - float(op[fld]))
                    max_abs_err = max(max_abs_err, diff)
                    parity_checks[f"{r_sec}.{r_k}.{fld}_abs_diff"] = diff
        parity_checks["exact_repro_ok"] = bool(max_abs_err < 1e-6)
        parity_checks["max_abs_diff"] = max_abs_err
        parity_checks["parity_tolerance"] = 1e-6
        parity_checks["parity_device_mode"] = str(device)
    repro_doc["parity_vs_t053_v2_frozen_dev50_diagnostics"] = parity_checks

    atomic_write_json(out_path, repro_doc)
    return repro_doc


def build_t055_prepare_and_check(
    *,
    out_task_dir: Path,
    run_out_dir: Path = DEFAULT_T053_RUN_OUT_DIR,
    config_path: Path = DEFAULT_T053_CONFIG_PATH,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    exclusion_manifest_path: Path = DEFAULT_EXCLUSION_MANIFEST,
    rem215_manifest_path: Path = DEFAULT_REM215_MANIFEST,
    tgif_dir: Path = DEFAULT_TGIF_DIR,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Prepare deterministic 250-call K22 768x768 visual plan, NPZ latents, real GIF frames & T053 repro."""
    dev = device or torch.device("cpu")
    out_task_dir = Path(out_task_dir).resolve()
    receipts_dir = out_task_dir / "receipts"
    work_dir = out_task_dir / "work"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    pool = resolve_dev50_tgif_case_pool(
        adapter_dir=adapter_dir,
        splits_dir=splits_dir,
        exclusion_manifest_path=exclusion_manifest_path,
        rem215_manifest_path=rem215_manifest_path,
        tgif_dir=tgif_dir,
    )
    selected_cases = pool["selected_cases"]
    extract_tgif_case_frames(selected_cases, tgif_dir=tgif_dir, out_real_dir=work_dir / "real_frames")

    loaded = t053.load_500_1_legal_split_tensors_v2(
        adapter_dir=adapter_dir,
        splits_dir=splits_dir,
        exclusion_manifest_path=exclusion_manifest_path,
        rem215_manifest_path=rem215_manifest_path,
        open_dev50=True,
        open_reserve23=False,
        open_heldout50=False,
        open_excluded13=False,
    )
    tensors_by_id = loaded["tensors"]
    audit = loaded["audit"]
    id_to_rkey = audit["id_to_record_key"]

    # Read native img (E_0 / E_final) strictly for the 3 selected DEV50 cases ONLY
    from safetensors import safe_open  # noqa: E402

    native_img_by_case: dict[str, torch.Tensor] = {}
    with safe_open(str(Path(adapter_dir) / "records.safetensors"), framework="pt", device="cpu") as sf:
        for case in selected_cases:
            vid = str(case["id_movi"])
            rkey = str(id_to_rkey[vid])
            img_t = sf.get_tensor(f"{rkey}.img").float().contiguous()
            if img_t.ndim == 3 and int(img_t.size(1)) == 1:
                img_t = img_t.squeeze(1).contiguous()
            if tuple(img_t.shape) != (int(case["n_frames"]), EMBED_DIM):
                raise T055Error(f"Unexpected native img shape for {vid}: {tuple(img_t.shape)}")
            native_img_by_case[str(case["case_id"])] = img_t

    cfg, core_v1, models, endpoint_receipts = load_t053_endpoints_and_verify(
        run_out_dir=run_out_dir, config_path=config_path, device=dev
    )

    npz_arrays: dict[str, np.ndarray] = {}
    render_jobs: list[dict[str, Any]] = []
    latent_diag_cases: dict[str, Any] = {}
    case_specs_out: list[dict[str, Any]] = []

    def _store_embed(npz_key: str, vec: torch.Tensor) -> tuple[str, list[int], float]:
        arr = vec.detach().to("cpu", dtype=torch.float32).reshape(1, EMBED_DIM).numpy()
        if not np.all(np.isfinite(arr)):
            raise T055Error(f"Non-finite embedding for {npz_key}")
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-3:
            raise T055Error(f"Degenerate near-zero embedding norm for {npz_key}: {norm}")
        npz_arrays[npz_key] = arr
        return sha256_bytes(arr.tobytes()), [int(x) for x in arr.shape], norm

    # Track embeddings and initial noise latents
    cond_meta_by_case: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    init_meta_by_case: dict[str, dict[int, dict[str, Any]]] = {}

    for case in selected_cases:
        cid = str(case["case_id"])
        vid = str(case["id_movi"])
        n_frames = int(case["n_frames"])
        ords = [int(x) for x in case["ords"]]
        target_ords = ords[1:]

        rec = tensors_by_id[vid]
        proxy = rec["proxy"].to(dev)
        text_h = rec["text_hidden_states"].to(dev)
        text_m = rec["text_valid_mask"].to(dev)
        anchor_lat = proxy[0:1]

        init_meta_by_case[cid] = {}
        for d_seed in DECODER_NOISE_SEEDS:
            lat_t = make_deterministic_initial_latent(cid, d_seed)
            lat_arr = lat_t.numpy()
            if lat_arr.shape != (1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH) or lat_arr.dtype != np.float16:
                raise T055Error(f"Bad initial latent shape/dtype for {cid} seed {d_seed}")
            ikey = f"init_{cid}_s{d_seed}"
            npz_arrays[ikey] = lat_arr
            init_meta_by_case[cid][d_seed] = {
                "npz_key": ikey,
                "shape": [int(x) for x in lat_arr.shape],
                "dtype": "float16",
                "sha256": sha256_bytes(lat_arr.tobytes()),
            }

        cond_map: dict[str, dict[int, dict[str, Any]]] = {}
        diag_conds: dict[str, Any] = {}

        def _register_condition(cond_id: str, states_dict: Mapping[int, torch.Tensor], extra: Mapping[str, Any] | None = None) -> None:
            cond_map[cond_id] = {}
            steps_diag: list[dict[str, Any]] = []
            prev_z: torch.Tensor | None = anchor_lat.cpu() if 0 not in states_dict else None
            for t_ord, z_t in sorted(states_dict.items()):
                nkey = f"emb_{cid}_{cond_id}_t{int(t_ord):02d}"
                z_sha, z_shape, z_norm = _store_embed(nkey, z_t)
                gt_t = proxy[int(t_ord) : int(t_ord) + 1].cpu()
                anc_c = anchor_lat.cpu()
                cond_map[cond_id][int(t_ord)] = {
                    "npz_key": nkey,
                    "shape": z_shape,
                    "norm": z_norm,
                    "sha256": z_sha,
                }
                gt_delta_anc = gt_t - anc_c
                pred_delta_anc = z_t.cpu().reshape(1, EMBED_DIM) - anc_c
                entry: dict[str, Any] = {
                    "ordinal": int(t_ord),
                    "state_norm": z_norm,
                    "l2_dist_from_anchor": float(torch.linalg.vector_norm(pred_delta_anc).item()),
                    "cos_to_anchor": _cosine_vec(z_t.cpu(), anc_c),
                    "sl1_vs_own_proxy": float(F.smooth_l1_loss(z_t.cpu().reshape(1, EMBED_DIM), gt_t, beta=0.05).item()),
                    "dir_cos_from_anchor_vs_gt": _cosine_vec(pred_delta_anc, gt_delta_anc),
                }
                if prev_z is not None:
                    entry["step_l2_change"] = float(torch.linalg.vector_norm(z_t.cpu().reshape(1, EMBED_DIM) - prev_z).item())
                prev_z = z_t.cpu().reshape(1, EMBED_DIM)
                steps_diag.append(entry)
            diag_conds[cond_id] = {"steps": steps_diag, "extra": dict(extra or {})}

        # 1) Anchor z0 (reused for persistence across all ordinals -> 0 extra decoder calls)
        _register_condition("anchor_z0", {ords[0]: anchor_lat.cpu()})
        # 2) Own observed proxy at 5 target ordinals
        _register_condition("own_proxy", {o: proxy[o : o + 1].cpu() for o in target_ords})
        # 3) Native CLIP E_0 & E_final diagnostic controls (12 decoder calls total across 3 cases x 2 seeds)
        nat_img = native_img_by_case[cid]
        _register_condition("native_e0", {ords[0]: nat_img[ords[0] : ords[0] + 1]})
        _register_condition("native_efinal", {ords[-1]: nat_img[ords[-1] : ords[-1] + 1]})

        # 4) Main Stage1/ArmA/ArmB seed 42 independent-rise
        for cname, mkey in (("s1_s42_indep", STAGE1_KEY), ("arm_a_s42_indep", ARM_A_KEY), ("arm_b_s42_indep", ARM_B_KEY)):
            ro = rollout_independent_rise(
                model=models[mkey][SEED_42],
                core_v1=core_v1,
                anchor_lat=anchor_lat,
                text_h=text_h,
                text_m=text_m,
                n_frames=n_frames,
                target_ordinals=target_ords,
            )
            _register_condition(cname, ro["states_by_ordinal"], {"zero_step_max_abs_err": ro["zero_step_max_abs_err"], "step_telemetry": ro["step_telemetry"]})

        # 5) Recursive fixed-text and GeoFeedback comparison on predeclared cases c01 and c03 (Arm A & Arm B seed 42)
        if cid in ("c01", "c03"):
            for arm_prefix, mkey in (("arm_a_s42", ARM_A_KEY), ("arm_b_s42", ARM_B_KEY)):
                ro_fix = rollout_recursive_closed_loop(
                    model=models[mkey][SEED_42],
                    core_v1=core_v1,
                    anchor_lat=anchor_lat,
                    text_h=text_h,
                    text_m=text_m,
                    n_frames=n_frames,
                    target_ordinals=target_ords,
                    apply_geofeedback=False,
                    history_cap=cfg.history_cap,
                )
                ro_gf = rollout_recursive_closed_loop(
                    model=models[mkey][SEED_42],
                    core_v1=core_v1,
                    anchor_lat=anchor_lat,
                    text_h=text_h,
                    text_m=text_m,
                    n_frames=n_frames,
                    target_ordinals=target_ords,
                    apply_geofeedback=True,
                    history_cap=cfg.history_cap,
                )
                # Record recursive vs independent divergence & geofeedback vs fixed divergence
                indep_states = cond_map[f"{arm_prefix}_indep"]
                _ = indep_states
                _register_condition(
                    f"{arm_prefix}_rec_fixed",
                    ro_fix["states_by_ordinal"],
                    {"zero_step_max_abs_err": ro_fix["zero_step_max_abs_err"], "step_telemetry": ro_fix["step_telemetry"]},
                )
                _register_condition(
                    f"{arm_prefix}_rec_geofeedback",
                    ro_gf["states_by_ordinal"],
                    {"zero_step_max_abs_err": ro_gf["zero_step_max_abs_err"], "step_telemetry": ro_gf["step_telemetry"]},
                )
                rec_diffs = []
                gf_diffs = []
                for o in target_ords:
                    arr_ind = torch.from_numpy(npz_arrays[cond_map[f"{arm_prefix}_indep"][o]["npz_key"]])
                    arr_fix = ro_fix["states_by_ordinal"][o].reshape(1, EMBED_DIM)
                    arr_gf = ro_gf["states_by_ordinal"][o].reshape(1, EMBED_DIM)
                    rec_diffs.append(
                        {
                            "ordinal": int(o),
                            "l2_rec_fixed_vs_indep": float(torch.linalg.vector_norm(arr_fix - arr_ind).item()),
                            "cos_rec_fixed_vs_indep": _cosine_vec(arr_fix - anchor_lat.cpu(), arr_ind - anchor_lat.cpu()),
                        }
                    )
                    gf_diffs.append(
                        {
                            "ordinal": int(o),
                            "l2_rec_gf_vs_fixed": float(torch.linalg.vector_norm(arr_gf - arr_fix).item()),
                            "cos_rec_gf_vs_fixed": _cosine_vec(arr_gf - anchor_lat.cpu(), arr_fix - anchor_lat.cpu()),
                        }
                    )
                diag_conds[f"{arm_prefix}_rec_fixed"]["extra"]["vs_independent_rise"] = rec_diffs
                diag_conds[f"{arm_prefix}_rec_geofeedback"]["extra"]["vs_rec_fixed"] = gf_diffs

        # 6) Cross-seed generalization on predeclared case c02 (seed 17 & 101 for S1, ArmA, ArmB)
        if cid == "c02":
            for ep_seed in (17, 101):
                for cname_p, mkey in ((f"s1_s{ep_seed}_indep", STAGE1_KEY), (f"arm_a_s{ep_seed}_indep", ARM_A_KEY), (f"arm_b_s{ep_seed}_indep", ARM_B_KEY)):
                    ro_cs = rollout_independent_rise(
                        model=models[mkey][ep_seed],
                        core_v1=core_v1,
                        anchor_lat=anchor_lat,
                        text_h=text_h,
                        text_m=text_m,
                        n_frames=n_frames,
                        target_ordinals=target_ords,
                    )
                    _register_condition(
                        cname_p,
                        ro_cs["states_by_ordinal"],
                        {"zero_step_max_abs_err": ro_cs["zero_step_max_abs_err"], "step_telemetry": ro_cs["step_telemetry"]},
                    )

        cond_meta_by_case[cid] = cond_map
        latent_diag_cases[cid] = {
            "id_movi": vid,
            "n_frames": n_frames,
            "ords": ords,
            "conditions": diag_conds,
        }
        case_specs_out.append(
            {
                **case,
                "conditions": cond_map,
                "initial_latents": {str(k): v for k, v in init_meta_by_case[cid].items()},
            }
        )

    # Assemble exact ordered 250 physical decoder jobs (126 main + 80 recursive + 30 cross-seed + 12 native + 2 repeat)
    def _add_job(
        *,
        case: Mapping[str, Any],
        d_seed: int,
        cond_id: str,
        ord_t: int,
        block: str,
        is_repeat: bool = False,
        repeat_of_job_id: str | None = None,
    ) -> None:
        cid = str(case["case_id"])
        cond_info = cond_meta_by_case[cid][cond_id][int(ord_t)]
        init_info = init_meta_by_case[cid][int(d_seed)]
        tag = f"{cid}_s{d_seed}_{cond_id}_t{int(ord_t):02d}"
        job_id = f"{tag}_REPEAT" if is_repeat else tag
        render_jobs.append(
            {
                "job_id": job_id,
                "block": block,
                "case_id": cid,
                "id_movi": str(case["id_movi"]),
                "decoder_seed": int(d_seed),
                "condition_id": cond_id,
                "target_ordinal": int(ord_t),
                "embed_npz_key": str(cond_info["npz_key"]),
                "embed_sha256": str(cond_info["sha256"]),
                "init_latent_npz_key": str(init_info["npz_key"]),
                "init_latent_sha256": str(init_info["sha256"]),
                "png_relpath": f"raw_renders/{cid}/{job_id}.png",
                "is_repeat_probe": bool(is_repeat),
                "repeat_of_job_id": repeat_of_job_id,
            }
        )

    for case in selected_cases:
        cid = str(case["case_id"])
        ords = [int(x) for x in case["ords"]]
        target_ords = ords[1:]
        # Block 1: Main set (3 cases x 2 seeds x (1 anchor + 5*4) = 126)
        for d_seed in DECODER_NOISE_SEEDS:
            _add_job(case=case, d_seed=d_seed, cond_id="anchor_z0", ord_t=ords[0], block="main")
            for cname in ("own_proxy", "s1_s42_indep", "arm_a_s42_indep", "arm_b_s42_indep"):
                for o in target_ords:
                    _add_job(case=case, d_seed=d_seed, cond_id=cname, ord_t=o, block="main")
        # Block 2: Recursive comparison (c01, c03 x 2 seeds x 2 arms x 2 modes x 5 = 80)
        if cid in ("c01", "c03"):
            for d_seed in DECODER_NOISE_SEEDS:
                for cname in (
                    "arm_a_s42_rec_fixed",
                    "arm_a_s42_rec_geofeedback",
                    "arm_b_s42_rec_fixed",
                    "arm_b_s42_rec_geofeedback",
                ):
                    for o in target_ords:
                        _add_job(case=case, d_seed=d_seed, cond_id=cname, ord_t=o, block="recursive")
        # Block 3: Cross-seed check (c02 x seed 17 x 6 endpoints x 5 = 30)
        if cid == "c02":
            for ep_seed in (17, 101):
                for cname in (
                    f"s1_s{ep_seed}_indep",
                    f"arm_a_s{ep_seed}_indep",
                    f"arm_b_s{ep_seed}_indep",
                ):
                    for o in target_ords:
                        _add_job(case=case, d_seed=17, cond_id=cname, ord_t=o, block="cross_seed")
        # Block 4: Native E0 / Efinal controls (3 cases x 2 seeds x 2 = 12)
        for d_seed in DECODER_NOISE_SEEDS:
            _add_job(case=case, d_seed=d_seed, cond_id="native_e0", ord_t=ords[0], block="native_control")
            _add_job(case=case, d_seed=d_seed, cond_id="native_efinal", ord_t=ords[-1], block="native_control")

    # Block 5: 2 repeatability probes
    c01 = selected_cases[0]
    c02 = selected_cases[1]
    _add_job(
        case=c01,
        d_seed=17,
        cond_id="anchor_z0",
        ord_t=int(c01["ords"][0]),
        block="repeatability",
        is_repeat=True,
        repeat_of_job_id=f"c01_s17_anchor_z0_t{int(c01['ords'][0]):02d}",
    )
    _add_job(
        case=c02,
        d_seed=42,
        cond_id="arm_b_s42_indep",
        ord_t=int(c02["ords"][-1]),
        block="repeatability",
        is_repeat=True,
        repeat_of_job_id=f"c02_s42_arm_b_s42_indep_t{int(c02['ords'][-1]):02d}",
    )

    if len(render_jobs) != MAX_DECODER_CALLS_CEILING:
        raise T055Error(f"Expected exact 250 planned decoder calls, got {len(render_jobs)}")

    # Save precomputed NPZ deterministically (sorted keys)
    npz_path = work_dir / "t055_precomputed_latents_768.npz"
    npz_tmp = npz_path.with_name(npz_path.name + ".tmp.npz")
    np.savez(npz_tmp, **{k: npz_arrays[k] for k in sorted(npz_arrays.keys())})
    npz_tmp.replace(npz_path)
    npz_sha = sha256_file(npz_path)

    # Audit local K22 ABI & 768x768 UNet/MoVQ config without loading weights onto GPU
    abi = t051_core.audit_decoder_abi(verify_files_exist=True)
    hf_cache = t051_core.default_hf_transformers_cache_dir()
    dec_snap = hf_cache / f"models--{t051_core.EXPECTED_DECODER_REPO.replace('/', '--')}" / "snapshots" / t051_core.EXPECTED_DECODER_REV
    movq_cfg = json.loads((dec_snap / "movq" / "config.json").read_text(encoding="utf-8"))
    unet_cfg = json.loads((dec_snap / "unet" / "config.json").read_text(encoding="utf-8"))
    movq_blocks = len(movq_cfg.get("down_block_types", []))
    computed_movq_scale = 2 ** max(0, movq_blocks - 1) if movq_blocks else MOVQ_SCALE_FACTOR
    if computed_movq_scale != MOVQ_SCALE_FACTOR:
        raise T055Error(f"Unexpected MoVQ scale factor {computed_movq_scale} != {MOVQ_SCALE_FACTOR}")

    t055_abi = {
        **abi,
        "schema_version": "stage-a-t055-decoder-abi-768-v1",
        "height": DECODER_HEIGHT,
        "width": DECODER_WIDTH,
        "latent_shape": [1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH],
        "movq_scale_factor_from_config": int(computed_movq_scale),
        "unet_in_channels": int(unet_cfg.get("in_channels", 4)),
        "unet_sample_size_native": int(unet_cfg.get("sample_size", 64)),
        "num_inference_steps": DECODER_NUM_INFERENCE_STEPS,
        "guidance_scale": DECODER_GUIDANCE_SCALE,
        "prior_calls_cap": PRIOR_CALLS_CAP,
        "decoder_calls_ceiling": MAX_DECODER_CALLS_CEILING,
        "noise_seeds": list(DECODER_NOISE_SEEDS),
        "local_files_only": True,
    }
    abi_path = receipts_dir / "t055_decoder_abi_768_audit.json"
    atomic_write_json(abi_path, t055_abi)

    plan_doc = {
        "schema": T055_PLAN_SCHEMA,
        "zero_training_updates": True,
        "custody": {
            "legal_eval_partition": "DEV50",
            "eligible_tgif_matched_count": int(pool["eligible_count"]),
            "dev50_total": int(pool["dev50_total"]),
            "reserve23_opened": False,
            "heldout50_opened": False,
            "excluded13_opened": False,
        },
        "decoder_calls_ceiling": MAX_DECODER_CALLS_CEILING,
        "planned_decoder_calls": len(render_jobs),
        "block_counts": {
            b: sum(1 for j in render_jobs if j["block"] == b)
            for b in ("main", "recursive", "cross_seed", "native_control", "repeatability")
        },
        "prior_calls_cap": PRIOR_CALLS_CAP,
        "precomputed_latents_npz_relpath": "work/t055_precomputed_latents_768.npz",
        "precomputed_latents_npz_sha256": npz_sha,
        "decoder_abi_sha256": sha256_file(abi_path),
        "endpoint_receipts": endpoint_receipts,
        "cases": case_specs_out,
        "render_jobs": render_jobs,
        "all_fixtures_ok": True,
    }
    plan_path = receipts_dir / "t055_render_plan.json"
    atomic_write_json(plan_path, plan_doc)

    diag_path = receipts_dir / "t055_latent_diagnostics.json"
    atomic_write_json(
        diag_path,
        {
            "schema": "stage-a-t055-latent-diagnostics-v1",
            "zero_training_updates": True,
            "zero_step_max_abs_err_global": max(
                float(c_info["extra"]["zero_step_max_abs_err"])
                for case_d in latent_diag_cases.values()
                for c_info in case_d["conditions"].values()
                if "zero_step_max_abs_err" in c_info.get("extra", {})
            ),
            "cases": latent_diag_cases,
        },
    )

    repro_path = receipts_dir / "t053_v2_dev50_paired_bootstrap_repro.json"
    repro_doc = export_t053_dev50_paired_bootstrap_repro(
        run_out_dir=run_out_dir,
        config_path=config_path,
        adapter_dir=adapter_dir,
        splits_dir=splits_dir,
        exclusion_manifest_path=exclusion_manifest_path,
        rem215_manifest_path=rem215_manifest_path,
        out_path=repro_path,
        device=dev,
    )

    return {
        "ok": True,
        "all_fixtures_ok": True,
        "planned_decoder_calls": len(render_jobs),
        "block_counts": plan_doc["block_counts"],
        "render_plan_sha256": sha256_file(plan_path),
        "npz_sha256": npz_sha,
        "t053_bootstrap_repro_ok": bool(repro_doc.get("parity_vs_t053_v2_frozen_dev50_diagnostics", {}).get("exact_repro_ok", False)),
    }
