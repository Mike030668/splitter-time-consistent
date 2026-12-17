#!/usr/bin/env python3
"""STC-T056 Bounded CPU-Only Cross-Seed Confirmation (seeds 17 & 101 vs frozen seed 42).

Strict scientific & custody invariants:
- Executes CPU-only (`0` GPU calls, `0` K22 Prior calls, `0` decoder calls, `0` optimizer updates).
- Evaluates already-preserved frozen `T053 V2` `u4096` endpoints for `seed=17` and `seed=101`
  (`Arm A` & `Arm B`) across all 5 historical prompts and `N in {5, 15, 30}` only (`no ExtAlpha`).
- Exact forward budget ceiling: `2 * 2 * 5 * (5 + 15 + 30) = 1,000` core forwards +
  `20` zero-step identity probes + `20` deterministic repeatability probes = `1,040 <= 1,040`.
- Reads frozen `seed=42` arrays & metrics read-only from the accepted `T056 CPU` release package
  without re-running `seed=42`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_unified_trainer_core_v2_2 as t044  # noqa: E402
import stc_stage_a_t053_full_trainer_core_v2 as t053  # noqa: E402
import stc_stage_a_t055_frozen_visual_core_v1 as t055_core  # noqa: E402
import stc_stage_a_t055b_historical_prompts_core_v1 as t055b  # noqa: E402
import stc_stage_a_t056_cpu_operator_dynamics_v1 as t056_cpu  # noqa: E402

CROSS_SEED_SCHEMA = "stage-a-t056-cross-seed-cpu-v1"
CROSS_SEED_LEDGER_SCHEMA = "stage-a-t056-cross-seed-ledger-v1"
CROSS_SEED_SUMMARY_SCHEMA = "stage-a-t056-cross-seed-summary-v1"
REPLICATION_SEEDS: tuple[int, ...] = (17, 101)
ALL_REPORTED_SEEDS: tuple[int, ...] = (17, 42, 101)
MAX_CORE_FORWARDS = 1000
MAX_FIXTURE_FORWARDS = 40
MAX_TOTAL_FORWARDS = 1040

CROSS_REGIME_SPECS: tuple[dict[str, Any], ...] = (
    {
        "regime_id": "internal_n5",
        "n_steps": 5,
        "common_ords": (0, 1, 2, 3, 4, 5),
    },
    {
        "regime_id": "internal_n15",
        "n_steps": 15,
        "common_ords": (0, 3, 6, 9, 12, 15),
    },
    {
        "regime_id": "internal_n30",
        "n_steps": 30,
        "common_ords": (0, 6, 12, 18, 24, 30),
    },
)


def _sha256_file(path: Path) -> str:
    return t055b.sha256_file(path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    t055b.atomic_write_json(path, payload)


def _npz_array_digest(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as d:
        entries = {}
        for k in sorted(d.files):
            arr = d[k]
            entries[k] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "all_finite": bool(np.all(np.isfinite(arr))),
                "sha256": hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest(),
            }
    return entries


def load_t053_seed_arms_cpu(
    *,
    seeds: Sequence[int],
    run_out_dir: Path,
    config_path: Path,
) -> tuple[Any, dict[tuple[int, str], torch.nn.Module], list[dict[str, Any]]]:
    """Load and SHA-verify frozen T053 V2 Arm A & Arm B endpoints strictly on CPU."""
    dev = torch.device("cpu")
    cfg_raw = t044.strict_json_loads(Path(config_path).read_bytes())
    cfg = t053.validate_t053_v2_config(cfg_raw, allow_synthetic_dim=False)
    core_v1 = t053.load_t032_core()
    summary_doc = t044.strict_json_loads((Path(run_out_dir) / "t053_v2_run_summary.json").read_bytes())
    final_step = int(cfg.stage1_updates) + int(cfg.stage2_updates)

    per_seed_arm = summary_doc["training_result"]["per_seed_arm_results"]
    models: dict[tuple[int, str], torch.nn.Module] = {}
    receipts: list[dict[str, Any]] = []

    for seed in seeds:
        s_key = str(int(seed))
        if s_key not in per_seed_arm:
            raise t056_cpu.T056Error(f"Seed {seed} missing in t053_v2_run_summary.json")
        for arm_key in (t055b.ARM_A_KEY, t055b.ARM_B_KEY):
            ep_dir = Path(run_out_dir) / "checkpoints" / arm_key / f"seed_{int(seed)}" / f"u{final_step}"
            man_path = ep_dir / "checkpoint_manifest.json"
            ms_path = ep_dir / "model_state.pt"
            rng_path = ep_dir / "rng_and_schedule_state.json"
            for req in (man_path, ms_path, rng_path):
                if not req.is_file():
                    raise t056_cpu.T056Error(f"Missing checkpoint file: {req.name} for seed={seed} arm={arm_key}")
            man_doc = json.loads(man_path.read_text(encoding="utf-8"))
            ms_sha = _sha256_file(ms_path)
            if ms_sha != str(man_doc["files"]["model_state.pt"]["sha256"]):
                raise t056_cpu.T056Error(f"model_state.pt SHA mismatch for seed={seed} arm={arm_key}")

            expect_digest = str(per_seed_arm[s_key][arm_key]["final_model_sha256"])
            model = core_v1.build_v3_ladder_model(
                cfg.arch_variant,
                d_model=cfg.d_model,
                transition_hidden_dim=min(128, cfg.d_model),
            ).to(dev)
            ms_dict = torch.load(ms_path, map_location=dev, weights_only=False)
            nonfinite = sum(
                int((~torch.isfinite(t)).sum().item())
                for t in ms_dict.values()
                if isinstance(t, torch.Tensor)
            )
            if nonfinite != 0:
                raise t056_cpu.T056Error(f"Non-finite weights for seed={seed} arm={arm_key}: {nonfinite}")
            model.load_state_dict(ms_dict, strict=True)
            model.eval()
            blocks = core_v1.classify_ladder_param_blocks(model)
            p_digest = core_v1._params_digest_subset(blocks["all_params"], torch)
            if p_digest != expect_digest:
                raise t056_cpu.T056Error(
                    f"Param digest mismatch for seed={seed} arm={arm_key}: {p_digest} != {expect_digest}"
                )
            models[(int(seed), arm_key)] = model
            receipts.append(
                {
                    "seed": int(seed),
                    "arm_key": arm_key,
                    "step": int(final_step),
                    "checkpoint_manifest_sha256": _sha256_file(man_path),
                    "model_state_sha256": ms_sha,
                    "param_digest_sha256": p_digest,
                    "nonfinite_elements": int(nonfinite),
                }
            )
    return core_v1, models, receipts


def _compute_seed_primary_contrasts(
    seed_metrics_by_prompt: Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]],
    prompt_ids: Sequence[str],
) -> dict[str, Any]:
    """Compute DS-specified descriptive contrasts within a single training seed."""
    per_prompt_rows: dict[str, dict[str, Any]] = {}
    diff_in_diff_vals: list[float] = []
    b_n30_list: list[float] = []
    b_n5_list: list[float] = []
    a_n30_list: list[float] = []
    a_n5_list: list[float] = []
    b_n15_list: list[float] = []
    a_n15_list: list[float] = []

    for pid in prompt_ids:
        ma = seed_metrics_by_prompt[pid][t055b.ARM_A_KEY]
        mb = seed_metrics_by_prompt[pid][t055b.ARM_B_KEY]
        a5 = float(ma["internal_n5"]["net_displacement_l2"])
        a15 = float(ma["internal_n15"]["net_displacement_l2"])
        a30 = float(ma["internal_n30"]["net_displacement_l2"])
        b5 = float(mb["internal_n5"]["net_displacement_l2"])
        b15 = float(mb["internal_n15"]["net_displacement_l2"])
        b30 = float(mb["internal_n30"]["net_displacement_l2"])

        da = a30 - a5
        db = b30 - b5
        did = db - da
        ref_ratio = (db / da) if da > 1e-12 else None

        a_n5_list.append(a5)
        a_n15_list.append(a15)
        a_n30_list.append(a30)
        b_n5_list.append(b5)
        b_n15_list.append(b15)
        b_n30_list.append(b30)
        diff_in_diff_vals.append(did)

        per_prompt_rows[pid] = {
            "a_n5_net": a5,
            "a_n15_net": a15,
            "a_n30_net": a30,
            "b_n5_net": b5,
            "b_n15_net": b15,
            "b_n30_net": b30,
            "a_n30_minus_n5": da,
            "b_n30_minus_n5": db,
            "diff_in_diff_b_minus_a_net": did,
            "sign_did_positive": bool(did > 0.0),
            "sign_b_n30_gt_b_n5": bool(db > 0.0),
            "sign_a_n30_gt_a_n5": bool(da > 0.0),
            "b_n30_over_n5": float(b30 / max(1e-12, b5)),
            "a_n30_over_n5": float(a30 / max(1e-12, a5)),
            "b_over_a_refinement_diff_ratio": ref_ratio,
            "b_over_a_n5_net": float(b5 / max(1e-12, a5)),
            "b_over_a_n15_net": float(b15 / max(1e-12, a15)),
            "b_over_a_n30_net": float(b30 / max(1e-12, a30)),
        }

    mean_a5 = float(np.mean(a_n5_list))
    mean_a15 = float(np.mean(a_n15_list))
    mean_a30 = float(np.mean(a_n30_list))
    mean_b5 = float(np.mean(b_n5_list))
    mean_b15 = float(np.mean(b_n15_list))
    mean_b30 = float(np.mean(b_n30_list))
    mean_da = mean_a30 - mean_a5
    mean_db = mean_b30 - mean_b5
    mean_did = float(np.mean(diff_in_diff_vals))

    return {
        "aggregates": {
            "arm_a_mean_net": {"internal_n5": mean_a5, "internal_n15": mean_a15, "internal_n30": mean_a30},
            "arm_b_mean_net": {"internal_n5": mean_b5, "internal_n15": mean_b15, "internal_n30": mean_b30},
            "arm_a_mean_path_native": {
                "internal_n5": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_A_KEY]["internal_n5"]["cumulative_path_l2_native"] for p in prompt_ids])),
                "internal_n15": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_A_KEY]["internal_n15"]["cumulative_path_l2_native"] for p in prompt_ids])),
                "internal_n30": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_A_KEY]["internal_n30"]["cumulative_path_l2_native"] for p in prompt_ids])),
            },
            "arm_b_mean_path_native": {
                "internal_n5": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_B_KEY]["internal_n5"]["cumulative_path_l2_native"] for p in prompt_ids])),
                "internal_n15": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_B_KEY]["internal_n15"]["cumulative_path_l2_native"] for p in prompt_ids])),
                "internal_n30": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_B_KEY]["internal_n30"]["cumulative_path_l2_native"] for p in prompt_ids])),
            },
            "arm_a_mean_endpoint_norm": {
                "internal_n5": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_A_KEY]["internal_n5"]["endpoint_norm_l2"] for p in prompt_ids])),
                "internal_n15": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_A_KEY]["internal_n15"]["endpoint_norm_l2"] for p in prompt_ids])),
                "internal_n30": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_A_KEY]["internal_n30"]["endpoint_norm_l2"] for p in prompt_ids])),
            },
            "arm_b_mean_endpoint_norm": {
                "internal_n5": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_B_KEY]["internal_n5"]["endpoint_norm_l2"] for p in prompt_ids])),
                "internal_n15": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_B_KEY]["internal_n15"]["endpoint_norm_l2"] for p in prompt_ids])),
                "internal_n30": float(np.mean([seed_metrics_by_prompt[p][t055b.ARM_B_KEY]["internal_n30"]["endpoint_norm_l2"] for p in prompt_ids])),
            },
        },
        "primary_descriptive_contrasts": {
            "mean_diff_in_diff_b_n30_n5_minus_a_n30_n5": mean_did,
            "mean_b_n30_minus_b_n5": mean_db,
            "mean_a_n30_minus_a_n5": mean_da,
            "b_n30_over_b_n5_mean_ratio": float(mean_b30 / max(1e-12, mean_b5)),
            "a_n30_over_a_n5_mean_ratio": float(mean_a30 / max(1e-12, mean_a5)),
            "mean_refinement_diff_ratio_b_over_a": (mean_db / mean_da) if mean_da > 1e-12 else None,
            "b_over_a_mean_net_ratio": {
                "internal_n5": float(mean_b5 / max(1e-12, mean_a5)),
                "internal_n15": float(mean_b15 / max(1e-12, mean_a15)),
                "internal_n30": float(mean_b30 / max(1e-12, mean_a30)),
            },
            "positive_diff_in_diff_prompts_count": sum(1 for v in diff_in_diff_vals if v > 0.0),
            "positive_b_refinement_prompts_count": sum(1 for r in per_prompt_rows.values() if r["sign_b_n30_gt_b_n5"]),
            "positive_a_refinement_prompts_count": sum(1 for r in per_prompt_rows.values() if r["sign_a_n30_gt_a_n5"]),
        },
        "per_prompt_contrasts": per_prompt_rows,
    }


def render_phase2_figures(
    *,
    figures_dir: Path,
    seed42_summary: Mapping[str, Any],
    seed42_arrays_npz: Path,
    cross_seed_summary: Mapping[str, Any],
    prompt_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Render reproducible F5 and F6 PNG figures strictly from verified receipts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    f_title = t056_cpu._load_font(26)
    f_sub = t056_cpu._load_font(17)
    f_lbl = t056_cpu._load_font(14)
    f_sm = t056_cpu._load_font(12)

    bg = (252, 252, 253)
    ink = (28, 32, 40)
    muted = (100, 108, 122)
    grid_col = (224, 228, 235)
    c_a = (37, 99, 235)
    c_b = (220, 38, 38)
    c_ext_a = (14, 116, 144)
    c_ext_b = (217, 119, 6)
    seed_cols = {17: (16, 185, 129), 42: (37, 99, 235), 101: (124, 58, 237)}
    short_p = {
        "dog_grass": "dog",
        "green_suit": "woman",
        "colossal_dragon": "dragon",
        "battement_frappe": "ballerina",
        "phoenix_monet": "phoenix",
    }

    specs: list[dict[str, Any]] = []

    # Read exact seed=42 arrays for endpoint norms & ExtAlpha
    with np.load(seed42_arrays_npz, allow_pickle=False) as d42:
        ep_norms_42: dict[tuple[str, str], list[float]] = {}
        for ak in (t055b.ARM_A_KEY, t055b.ARM_B_KEY):
            ashort = t056_cpu.ARM_SHORT_MAP[ak]
            for rid in ("internal_n5", "internal_n15", "internal_n30", "ext_alpha_m15_dt02_a1_3"):
                ep_norms_42[(ak, rid)] = [
                    float(np.linalg.norm(d42[f"traj_{pid}_{ashort}_{rid}"][-1]))
                    for pid in prompt_ids
                ]

    # ------------------------------------------------------------------
    # F5: DS exact spec — seed42 mean net (x=5,15,30 + ExtAlpha at 15),
    # native path vs net + endpoint norm, and explicitly labeled conceptual sketch
    # ------------------------------------------------------------------
    w5, h5 = 1660, 880
    im5 = Image.new("RGB", (w5, h5), bg)
    d5 = ImageDraw.Draw(im5)
    d5.text(
        (44, 24),
        "F5. Seed-42 Finite-Grid Discretization Sensitivity (Arm A vs Arm B) & Off-Contract ExtAlpha",
        fill=ink,
        font=f_title,
    )
    d5.text(
        (44, 58),
        "5 historical prompts | Left: Mean Net Disp ||z_T-z0|| & prompts (ExtAlpha labeled off-contract at x=15) | Mid: Path & Endpoint ||z_T|| | Right: Conceptual Sketch",
        fill=muted,
        font=f_sub,
    )

    s42_pp = seed42_summary["per_prompt"]
    s42_agg = seed42_summary["aggregates_by_arm"]

    # Panel A (Left): x = 5, 15, 30; y = mean net displacement + per-prompt dots + ExtAlpha at x=15
    ax0, ay0, aw, ah = 88, 130, 490, 620
    d5.text((ax0, ay0 - 28), "Panel A: Net Displacement ||z_T - z0|| vs N (seed=42)", fill=ink, font=f_sub)
    d5.rectangle([ax0, ay0, ax0 + aw, ay0 + ah], outline=(160, 166, 178), width=2)
    y_ceil_a = 270.0
    for tick in (0, 50, 100, 150, 200, 250):
        yt = ay0 + ah - int(round((tick / y_ceil_a) * ah))
        d5.line([(ax0, yt), (ax0 + aw, yt)], fill=grid_col, width=1)
        d5.text((ax0 - 44, yt - 7), str(tick), fill=muted, font=f_sm)

    x_map = {5: ax0 + 70, 15: ax0 + 230, 30: ax0 + 420}
    for n_val, xv in x_map.items():
        d5.line([(xv, ay0), (xv, ay0 + ah)], fill=(238, 240, 244), width=1)
        d5.text((xv - 16, ay0 + ah + 10), f"N={n_val}", fill=ink, font=f_lbl)

    for ak, col, lbl, jit in (
        (t055b.ARM_A_KEY, c_a, "Arm A", -8),
        (t055b.ARM_B_KEY, c_b, "Arm B", 8),
    ):
        pts = []
        for n_val, rid in ((5, "internal_n5"), (15, "internal_n15"), (30, "internal_n30")):
            m_val = float(s42_agg[ak]["regimes"][rid]["net_displacement_l2_mean"])
            px = x_map[n_val]
            py = ay0 + ah - int(round((m_val / y_ceil_a) * ah))
            pts.append((px, py))
            # per-prompt scatter
            for p_i, pid in enumerate(prompt_ids):
                pval = float(s42_pp[pid]["arms"][ak]["regimes"][rid]["net_displacement_l2"])
                spx = px + jit + (p_i - 2) * 3
                spy = ay0 + ah - int(round((pval / y_ceil_a) * ah))
                d5.ellipse([spx - 3, spy - 3, spx + 3, spy + 3], fill=col)
        d5.line(pts, fill=col, width=4)
        for px, py in pts:
            d5.ellipse([px - 6, py - 6, px + 6, py + 6], fill=col, outline=(255, 255, 255), width=2)
        d5.text((pts[-1][0] - 58, pts[-1][1] - 24), f"{lbl}: {s42_agg[ak]['regimes']['internal_n30']['net_displacement_l2_mean']:.1f}", fill=col, font=f_sm)

    # Separate ExtAlpha markers at x=15 (OFF-CONTRACT)
    for ak, ecol, elbl, off_y in (
        (t055b.ARM_B_KEY, c_ext_b, "Arm B ExtAlpha (OFF-CONTRACT): 59.4", -8),
        (t055b.ARM_A_KEY, c_ext_a, "Arm A ExtAlpha (OFF-CONTRACT): 9.2", -28),
    ):
        m_ext = float(s42_agg[ak]["regimes"]["ext_alpha_m15_dt02_a1_3"]["net_displacement_l2_mean"])
        px = x_map[15] + (16 if ak == t055b.ARM_B_KEY else -16)
        py = ay0 + ah - int(round((m_ext / y_ceil_a) * ah))
        d5.polygon([(px, py - 8), (px + 8, py), (px, py + 8), (px - 8, py)], fill=ecol, outline=(20, 20, 20))
        d5.text((px + 12, py + off_y - 6), elbl, fill=ecol, font=f_sm)

    # Panel B (Middle): Grouped bars for Net Disp, Native Path, Endpoint Norm ||z_T||
    bx0, by0, bw, bh = 655, 130, 500, 620
    d5.text((bx0, by0 - 28), "Panel B: Net Disp vs Native Path vs Endpoint ||z_T||", fill=ink, font=f_sub)
    d5.rectangle([bx0, by0, bx0 + bw, by0 + bh], outline=(160, 166, 178), width=2)
    for tick in (0, 50, 100, 150, 200, 250):
        yt = by0 + bh - int(round((tick / y_ceil_a) * bh))
        d5.line([(bx0, yt), (bx0 + bw, yt)], fill=grid_col, width=1)
        d5.text((bx0 - 44, yt - 7), str(tick), fill=muted, font=f_sm)

    groups = (
        ("A N5", t055b.ARM_A_KEY, "internal_n5"),
        ("A N15", t055b.ARM_A_KEY, "internal_n15"),
        ("A N30", t055b.ARM_A_KEY, "internal_n30"),
        ("A Ext*", t055b.ARM_A_KEY, "ext_alpha_m15_dt02_a1_3"),
        ("B N5", t055b.ARM_B_KEY, "internal_n5"),
        ("B N15", t055b.ARM_B_KEY, "internal_n15"),
        ("B N30", t055b.ARM_B_KEY, "internal_n30"),
        ("B Ext*", t055b.ARM_B_KEY, "ext_alpha_m15_dt02_a1_3"),
    )
    gw = bw / len(groups)
    m_cols = ((59, 130, 246), (16, 185, 129), (107, 114, 128))  # Net, Path, Endpoint ||z_T||
    for gi, (glbl, ak, rid) in enumerate(groups):
        gx = bx0 + gi * gw + 8
        net_v = float(s42_agg[ak]["regimes"][rid]["net_displacement_l2_mean"])
        path_v = float(s42_agg[ak]["regimes"][rid]["cumulative_path_l2_native_mean"])
        ep_v = float(np.mean(ep_norms_42[(ak, rid)]))
        for mi, val in enumerate((net_v, path_v, ep_v)):
            bx_bar = int(gx + mi * 15)
            bh_bar = int(round((val / y_ceil_a) * bh))
            d5.rectangle([bx_bar, by0 + bh - bh_bar, bx_bar + 12, by0 + bh], fill=m_cols[mi])
        d5.text((int(gx) + 2, by0 + bh + 10), glbl, fill=ink, font=f_sm)

    # Legend for Panel B
    for mi, mlbl in enumerate(("Mean Net Disp ||z_T-z0||", "Mean Native Path", "Mean Endpoint Norm ||z_T||")):
        d5.rectangle([bx0 + 14, by0 + 14 + mi * 22, bx0 + 28, by0 + 26 + mi * 22], fill=m_cols[mi])
        d5.text((bx0 + 34, by0 + 12 + mi * 22), mlbl, fill=ink, font=f_sm)
    d5.text((bx0 + 14, by0 + 84), "*Ext = ExtAlpha (OFF-CONTRACT)", fill=c_ext_b, font=f_sm)

    # Panel C (Right): Explicitly labeled conceptual straightness & excursion sketch (NOT actual projection)
    cx0, cy0, cw, ch = 1210, 130, 405, 620
    d5.text((cx0, cy0 - 28), "Panel C: Conceptual Straightness Sketch", fill=ink, font=f_sub)
    d5.rectangle([cx0, cy0, cx0 + cw, cy0 + ch], outline=(160, 166, 178), width=2)
    d5.text((cx0 + 14, cy0 + 12), "ILLUSTRATIVE SKETCH ONLY — NOT ACTUAL PROJECTION", fill=(160, 40, 40), font=f_sm)

    z0_pt = (cx0 + 65, cy0 + ch - 110)
    d5.ellipse([z0_pt[0] - 8, z0_pt[1] - 8, z0_pt[0] + 8, z0_pt[1] + 8], fill=(30, 30, 30))
    d5.text((z0_pt[0] - 28, z0_pt[1] + 12), "z0 (~40-46)", fill=ink, font=f_sm)
    # Conceptual dashed z0-norm circle arc
    d5.arc([z0_pt[0] - 110, z0_pt[1] - 110, z0_pt[0] + 110, z0_pt[1] + 110], start=250, end=20, fill=(190, 196, 208), width=2)

    # Arm A schematic curved bounded residual
    a_pts = [(z0_pt[0], z0_pt[1]), (z0_pt[0] + 35, z0_pt[1] - 42), (z0_pt[0] + 72, z0_pt[1] - 68), (z0_pt[0] + 95, z0_pt[1] - 78)]
    d5.line(a_pts, fill=c_a, width=4)
    d5.ellipse([a_pts[-1][0] - 6, a_pts[-1][1] - 6, a_pts[-1][0] + 6, a_pts[-1][1] + 6], fill=c_a)
    d5.text((a_pts[-1][0] + 10, a_pts[-1][1] - 8), "Arm A N5..N30 (bounded net 8.9-10.3)", fill=c_a, font=f_sm)

    # Arm B N=5 schematic zigzag vs N=30 near-collinear outward excursion
    b5_pts = [(z0_pt[0], z0_pt[1]), (z0_pt[0] + 48, z0_pt[1] - 18), (z0_pt[0] + 22, z0_pt[1] - 92), (z0_pt[0] + 90, z0_pt[1] - 115), (z0_pt[0] + 62, z0_pt[1] - 165), (z0_pt[0] + 125, z0_pt[1] - 185)]
    t056_cpu._draw_dashed_line(d5, b5_pts[0][0], b5_pts[0][1], b5_pts[1][0], b5_pts[1][1], (235, 110, 110), width=3)
    for k_i in range(1, len(b5_pts) - 1):
        d5.line([b5_pts[k_i], b5_pts[k_i + 1]], fill=(235, 110, 110), width=3)
    d5.text((b5_pts[-1][0] + 8, b5_pts[-1][1] - 8), "Arm B N5 (net 28.2, path 62.9)", fill=(180, 60, 60), font=f_sm)

    b30_end = (z0_pt[0] + 285, z0_pt[1] - 405)
    d5.line([z0_pt, b30_end], fill=c_b, width=5)
    d5.ellipse([b30_end[0] - 7, b30_end[1] - 7, b30_end[0] + 7, b30_end[1] + 7], fill=c_b)
    d5.text((b30_end[0] - 210, b30_end[1] - 26), "Arm B N30 near-collinear (str ~0.998, net 220.0)", fill=c_b, font=f_sm)

    b_ext_end = (z0_pt[0] + 150, z0_pt[1] - 245)
    d5.polygon([(b_ext_end[0], b_ext_end[1] - 7), (b_ext_end[0] + 7, b_ext_end[1]), (b_ext_end[0], b_ext_end[1] + 7), (b_ext_end[0] - 7, b_ext_end[1])], fill=c_ext_b)
    d5.text((b_ext_end[0] + 10, b_ext_end[1] - 6), "ExtAlpha off-contract (59.4)", fill=c_ext_b, font=f_sm)

    d5.text(
        (cx0 + 14, cy0 + ch - 52),
        "Note: Near-collinear excursion describes\nstep alignment only, not motion accuracy.",
        fill=muted,
        font=f_sm,
    )
    d5.text(
        (44, 825),
        "Bounded seed=42 finite-grid evaluation across 5 prompts (T056 CPU V1). Ratios: A N30/N5=1.16x, B N30/N5=7.79x, B N15/ExtAlpha=2.77x.",
        fill=muted,
        font=f_lbl,
    )

    p_f5 = figures_dir / "F5_seed42_refinement_scaling_and_ext_alpha.png"
    im5.save(p_f5)
    specs.append({"figure_id": "F5", "filename": p_f5.name, "width": w5, "height": h5, "source": "seed42_cpu_v1_metrics_and_npz"})

    # ------------------------------------------------------------------
    # F6: Cross-Seed 17 / 42 / 101 Replication Across N=5, 15, 30
    # ------------------------------------------------------------------
    w6, h6 = 1660, 880
    im6 = Image.new("RGB", (w6, h6), bg)
    d6 = ImageDraw.Draw(im6)
    d6.text(
        (44, 24),
        "F6. STC-T056 Cross-Seed Confirmation (Seeds 17, 42, 101): Finite-Grid Scaling Across N = 5, 15, 30",
        fill=ink,
        font=f_title,
    )
    d6.text(
        (44, 58),
        "All 3 seeds evaluated across identical 5 historical prompts & cached inputs | Zero GPU/Prior/decoder calls in replication | All cells & signs preserved",
        fill=muted,
        font=f_sub,
    )

    per_seed_doc = cross_seed_summary["per_seed"]
    max_y6 = 10.0
    for s in ALL_REPORTED_SEEDS:
        for pid in prompt_ids:
            for ak in (t055b.ARM_A_KEY, t055b.ARM_B_KEY):
                for rid in ("internal_n5", "internal_n15", "internal_n30"):
                    max_y6 = max(max_y6, float(per_seed_doc[str(s)]["per_prompt"][pid][ak][rid]["net_displacement_l2"]))
    y_ceil_6 = max(50.0, math.ceil(max_y6 / 50.0) * 50.0)

    # Left: Arm A vs N across seeds; Middle: Arm B vs N across seeds; Right: Primary contrast Diff-in-Diff per seed
    panel_boxes = [
        ("Panel A: Arm A (sl1_local)", 88, 490),
        ("Panel B: Arm B (sl1_dir_mag)", 645, 490),
    ]
    for idx_p, (ptitle, px0, pw) in enumerate(panel_boxes):
        py0, ph = 130, 620
        ak = t055b.ARM_A_KEY if idx_p == 0 else t055b.ARM_B_KEY
        sub_ceil = y_ceil_6 if idx_p == 1 else max(25.0, math.ceil(max(
            float(per_seed_doc[str(s)]["per_prompt"][pid][ak][rid]["net_displacement_l2"])
            for s in ALL_REPORTED_SEEDS for pid in prompt_ids for rid in ("internal_n5", "internal_n15", "internal_n30")
        ) / 5.0) * 5.0)
        d6.text((px0, py0 - 28), f"{ptitle} (y_max={sub_ceil:.0f})", fill=ink, font=f_sub)
        d6.rectangle([px0, py0, px0 + pw, py0 + ph], outline=(160, 166, 178), width=2)
        for t_i in range(6):
            yv = sub_ceil * t_i / 5.0
            yt = py0 + ph - int(round((yv / sub_ceil) * ph))
            d6.line([(px0, yt), (px0 + pw, yt)], fill=grid_col, width=1)
            d6.text((px0 - 46, yt - 7), f"{yv:.0f}", fill=muted, font=f_sm)

        x_n = {5: px0 + 80, 15: px0 + 245, 30: px0 + 410}
        for nv, xv in x_n.items():
            d6.line([(xv, py0), (xv, py0 + ph)], fill=(238, 240, 244), width=1)
            d6.text((xv - 16, py0 + ph + 10), f"N={nv}", fill=ink, font=f_lbl)

        for s_idx, seed in enumerate(ALL_REPORTED_SEEDS):
            col = seed_cols[seed]
            arm_agg = per_seed_doc[str(seed)]["aggregates"]["arm_a_mean_net" if idx_p == 0 else "arm_b_mean_net"]
            pts = []
            jit = (s_idx - 1) * 10
            for nv, rid in ((5, "internal_n5"), (15, "internal_n15"), (30, "internal_n30")):
                mv = float(arm_agg[rid])
                px = x_n[nv] + jit
                py = py0 + ph - int(round((mv / sub_ceil) * ph))
                pts.append((px, py))
                for pid in prompt_ids:
                    pv = float(per_seed_doc[str(seed)]["per_prompt"][pid][ak][rid]["net_displacement_l2"])
                    spy = py0 + ph - int(round((pv / sub_ceil) * ph))
                    d6.ellipse([px - 3, spy - 3, px + 3, spy + 3], fill=col)
            d6.line(pts, fill=col, width=4)
            for px, py in pts:
                d6.ellipse([px - 6, py - 6, px + 6, py + 6], fill=col, outline=(255, 255, 255), width=2)
            d6.text((px0 + 14, py0 + 14 + s_idx * 22), f"seed {seed}: N5={arm_agg['internal_n5']:.1f}, N15={arm_agg['internal_n15']:.1f}, N30={arm_agg['internal_n30']:.1f}", fill=col, font=f_sm)

    # Right Panel C: Per-seed Primary Descriptive Contrast (B_N30-B_N5)-(A_N30-A_N5) per prompt & mean
    cx0, cy0, cw, ch = 1210, 130, 405, 620
    d6.text((cx0, cy0 - 28), "Panel C: Contrast (B_N30-B_N5)-(A_N30-A_N5)", fill=ink, font=f_sub)
    d6.rectangle([cx0, cy0, cx0 + cw, cy0 + ch], outline=(160, 166, 178), width=2)
    dids = [
        float(per_seed_doc[str(s)]["per_prompt_contrasts"][pid]["diff_in_diff_b_minus_a_net"])
        for s in ALL_REPORTED_SEEDS for pid in prompt_ids
    ]
    did_min = min(0.0, min(dids))
    did_max = max(50.0, max(dids))
    span = max(1e-6, math.ceil((did_max - did_min) / 50.0) * 50.0)
    did_floor = math.floor(did_min / 50.0) * 50.0
    did_top = did_floor + span
    y_zero = cy0 + ch - int(round(((0.0 - did_floor) / span) * ch))
    d6.line([(cx0, y_zero), (cx0 + cw, y_zero)], fill=(80, 80, 90), width=2)
    for t_i in range(6):
        yv = did_floor + span * t_i / 5.0
        yt = cy0 + ch - int(round(((yv - did_floor) / span) * ch))
        d6.line([(cx0, yt), (cx0 + cw, yt)], fill=grid_col, width=1)
        d6.text((cx0 - 44, yt - 7), f"{yv:.0f}", fill=muted, font=f_sm)

    for s_idx, seed in enumerate(ALL_REPORTED_SEEDS):
        sx = cx0 + 75 + s_idx * 125
        col = seed_cols[seed]
        pc = per_seed_doc[str(seed)]["primary_descriptive_contrasts"]
        m_did = float(pc["mean_diff_in_diff_b_n30_n5_minus_a_n30_n5"])
        ym = cy0 + ch - int(round(((m_did - did_floor) / span) * ch))
        if ym < y_zero:
            d6.rectangle([sx - 24, ym, sx + 24, y_zero], fill=col)
        else:
            d6.rectangle([sx - 24, y_zero, sx + 24, ym], fill=col)
        for p_i, pid in enumerate(prompt_ids):
            pv = float(per_seed_doc[str(seed)]["per_prompt_contrasts"][pid]["diff_in_diff_b_minus_a_net"])
            py_dot = cy0 + ch - int(round(((pv - did_floor) / span) * ch))
            px_dot = sx + (p_i - 2) * 8
            d6.ellipse([px_dot - 4, py_dot - 4, px_dot + 4, py_dot + 4], fill=(20, 20, 20), outline=(255, 255, 255))
        d6.text((sx - 30, cy0 + ch + 10), f"seed {seed}", fill=ink, font=f_lbl)
        d6.text((sx - 38, max(cy0 + 8, min(ym, y_zero) - 22)), f"{m_did:.1f}", fill=col, font=f_sm)

    d6.text(
        (44, 825),
        "Primary descriptive contrast across 5 prompts & sign counts reported per seed; dots show individual prompts (dog, woman, dragon, ballerina, phoenix).",
        fill=muted,
        font=f_lbl,
    )
    p_f6 = figures_dir / "F6_cross_seed_17_42_101_replication.png"
    im6.save(p_f6)
    specs.append({"figure_id": "F6", "filename": p_f6.name, "width": w6, "height": h6, "source": "t056_cross_seed_metrics_summary.json"})

    return specs


def run_cross_seed_confirmation(
    *,
    t055b_task_dir: Path,
    t056_cpu_release_dir: Path,
    t053_run_out_dir: Path,
    t053_config_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Execute bounded CPU-only cross-seed confirmation on seeds 17 & 101 and merge with frozen seed 42."""
    dev = torch.device("cpu")
    out_dir = Path(out_dir).resolve()
    receipts_dir = out_dir / "receipts"
    arrays_dir = out_dir / "arrays"
    figures_dir = out_dir / "figures"
    for d in (receipts_dir, arrays_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Verify cached prior embeds & seed=42 reference artifacts (read-only)
    prior_rec, prompt_tensors, _ = t055b.load_and_verify_prior_embeds(Path(t055b_task_dir))
    s42_npz_path = Path(t056_cpu_release_dir) / "arrays" / "t056_cpu_trajectories_compact.npz"
    s42_summary_path = Path(t056_cpu_release_dir) / "receipts" / "t056_cpu_metrics_summary.json"
    if not s42_npz_path.is_file() or not s42_summary_path.is_file():
        raise t056_cpu.T056Error("Missing seed=42 reference arrays or summary in accepted T056 CPU package")
    s42_npz_sha = _sha256_file(s42_npz_path)
    s42_summary = json.loads(s42_summary_path.read_text(encoding="utf-8"))

    # 2. Load & verify frozen seed=17 and seed=101 Arm A/B endpoints strictly on CPU
    core_v1, models, ep_receipts = load_t053_seed_arms_cpu(
        seeds=REPLICATION_SEEDS,
        run_out_dir=Path(t053_run_out_dir),
        config_path=Path(t053_config_path),
    )

    prompt_ids = [str(p["prompt_id"]) for p in t055b.HISTORICAL_PROMPTS]
    tm = torch.ones((1, 77), dtype=torch.bool, device=dev)
    call_ledger: list[dict[str, Any]] = []
    wrapped = {
        (s, ak): t056_cpu.CountingModelWrapper(models[(s, ak)], f"seed{s}_{ak}", call_ledger)
        for s in REPLICATION_SEEDS
        for ak in (t055b.ARM_A_KEY, t055b.ARM_B_KEY)
    }

    zero_step_checks: list[dict[str, Any]] = []
    repeat_checks: list[dict[str, Any]] = []
    npz_payload: dict[str, np.ndarray] = {}
    metrics_by_seed: dict[int, dict[str, dict[str, dict[str, Any]]]] = {s: {p: {} for p in prompt_ids} for s in ALL_REPORTED_SEEDS}
    comparisons_by_seed: dict[int, dict[str, dict[str, dict[str, Any]]]] = {s: {p: {} for p in prompt_ids} for s in ALL_REPORTED_SEEDS}
    all_csv_rows: list[dict[str, Any]] = []

    # 3. Execute seed 17 & 101 trajectories on CPU
    for seed in REPLICATION_SEEDS:
        for pid in prompt_ids:
            anchor_lat = prompt_tensors[pid]["unclip_emb"].to(device=dev, dtype=torch.float32)
            th = prompt_tensors[pid]["text_hidden"].to(device=dev, dtype=torch.float32)
            for ak in (t055b.ARM_A_KEY, t055b.ARM_B_KEY):
                wmodel = wrapped[(seed, ak)]
                ashort = t056_cpu.ARM_SHORT_MAP[ak]

                # Fixture 1: Zero-step identity check (20 total across 2*2*5)
                wmodel.current_tag = f"seed{seed}_zero_step_identity"
                wmodel.current_prompt_id = pid
                with torch.no_grad():
                    z_coord = torch.zeros((1, 5), dtype=torch.float32, device=dev)
                    h_lat0 = anchor_lat.unsqueeze(1)
                    h_prog0 = torch.zeros((1, 1), dtype=torch.float32, device=dev)
                    h_mask0 = torch.ones((1, 1), dtype=torch.bool, device=dev)
                    z_out = wmodel(
                        anchor_latent=anchor_lat,
                        current_latent=anchor_lat,
                        history_latents=h_lat0,
                        history_progress=h_prog0,
                        history_valid_mask=h_mask0,
                        text_hidden_states=th,
                        text_valid_mask=tm,
                        transition=z_coord,
                        mode="local",
                    )["delta_local"]
                z_err = float(torch.max(torch.abs(z_out)).item())
                if z_err != 0.0:
                    raise t056_cpu.T056Error(f"Non-zero zero-step delta for seed={seed} {pid} {ak}: {z_err}")
                zero_step_checks.append(
                    {"seed": int(seed), "prompt_id": pid, "arm_key": ak, "max_abs_err": z_err, "pass": True}
                )

                states_by_reg: dict[str, tuple[list[torch.Tensor], Sequence[int]]] = {}
                metrics_by_reg: dict[str, dict[str, Any]] = {}
                n15_res: dict[str, Any] | None = None

                for rspec in CROSS_REGIME_SPECS:
                    rid = str(rspec["regime_id"])
                    n_steps = int(rspec["n_steps"])
                    c_ords = rspec["common_ords"]
                    wmodel.current_tag = f"seed{seed}_{rid}"
                    wmodel.current_prompt_id = pid
                    res = t056_cpu.rollout_internal_with_trace(
                        model=wmodel,
                        core_v1=core_v1,
                        anchor_lat=anchor_lat,
                        text_h=th,
                        text_m=tm,
                        n_steps=n_steps,
                        history_cap=16,
                    )
                    if rid == "internal_n15":
                        n15_res = res

                    states = res["states_list"]
                    arr = np.stack([s.reshape(-1).numpy().astype(np.float32) for s in states], axis=0)
                    if arr.shape != (n_steps + 1, 1280) or not np.all(np.isfinite(arr)):
                        raise t056_cpu.T056Error(f"Non-finite or invalid shape trajectory seed={seed} {pid} {ak} {rid}")
                    npz_payload[f"traj_s{seed}_{pid}_{ashort}_{rid}"] = arr

                    rmet = t056_cpu.compute_regime_metrics(
                        anchor_lat=anchor_lat,
                        native_states=states,
                        native_progs=res["progs_list"],
                        common_ords=c_ords,
                    )
                    rmet["endpoint_norm_l2"] = float(torch.linalg.vector_norm(states[-1].reshape(-1).to(torch.float32)).item())
                    rmet["z0_norm_l2"] = float(torch.linalg.vector_norm(anchor_lat.reshape(-1).to(torch.float32)).item())
                    # Trim heavy per-step cosine lists from JSON if desired, keep summary fields
                    metrics_by_reg[rid] = {
                        k: v
                        for k, v in rmet.items()
                        if k not in ("adjacent_cos_native", "adjacent_cos_common", "native_step_norms", "step_norm_over_dt", "common_grid_points")
                    }
                    states_by_reg[rid] = (states, c_ords)

                    all_csv_rows.append(
                        {
                            "seed": int(seed),
                            "source_package": "T056_CROSS_SEED_NEW",
                            "prompt_id": pid,
                            "arm_key": ak,
                            "regime_id": rid,
                            "n_steps": n_steps,
                            "all_finite": rmet["all_finite"],
                            "z0_norm_l2": round(rmet["z0_norm_l2"], 6),
                            "endpoint_norm_l2": round(rmet["endpoint_norm_l2"], 6),
                            "net_displacement_l2": round(rmet["net_displacement_l2"], 6),
                            "cumulative_path_l2_native": round(rmet["cumulative_path_l2_native"], 6),
                            "cumulative_path_l2_common": round(rmet["cumulative_path_l2_common"], 6),
                            "straightness_native": round(rmet["straightness_native"], 6) if rmet["straightness_native"] is not None else "",
                            "straightness_common": round(rmet["straightness_common"], 6) if rmet["straightness_common"] is not None else "",
                            "final_cos_vs_z0": round(rmet["final_cos_vs_z0"], 6) if rmet["final_cos_vs_z0"] is not None else "",
                            "adj_cos_native_mean": round(rmet["adjacent_cos_native_mean"], 6) if rmet["adjacent_cos_native_mean"] is not None else "",
                        }
                    )

                # Fixture 2: Deterministic repeatability probe on N=15 step 15 (20 total)
                assert n15_res is not None
                rec15 = n15_res["step_records"][-1]
                wmodel.current_tag = f"seed{seed}_repeatability_probe"
                wmodel.current_prompt_id = pid
                with torch.no_grad():
                    s_before = n15_res["states_list"][14].to(device=dev, dtype=torch.float32)
                    c15 = torch.tensor([rec15["coord_5"]], dtype=torch.float32, device=dev)
                    h_ords = rec15["retained_ords_at_query"]
                    h_lat = torch.stack([n15_res["states_list"][o].reshape(-1) for o in h_ords], dim=0).unsqueeze(0).to(dev)
                    h_prog = torch.tensor([[float(o) / 15.0 for o in h_ords]], dtype=torch.float32, device=dev)
                    h_mask = torch.ones((1, len(h_ords)), dtype=torch.bool, device=dev)
                    d_rep = wmodel(
                        anchor_latent=anchor_lat,
                        current_latent=s_before,
                        history_latents=h_lat,
                        history_progress=h_prog,
                        history_valid_mask=h_mask,
                        text_hidden_states=th,
                        text_valid_mask=tm,
                        transition=c15,
                        mode="local",
                    )["delta_local"]
                s_rep = (s_before + d_rep).cpu()
                rep_diff = float(torch.max(torch.abs(s_rep - n15_res["states_list"][15].cpu())).item())
                if rep_diff != 0.0:
                    raise t056_cpu.T056Error(f"Repeatability diff != 0 for seed={seed} {pid} {ak}: {rep_diff}")
                repeat_checks.append(
                    {"seed": int(seed), "prompt_id": pid, "arm_key": ak, "max_abs_diff": rep_diff, "exact_parity": True}
                )

                metrics_by_seed[seed][pid][ak] = metrics_by_reg
                comparisons_by_seed[seed][pid][ak] = {
                    "internal_n15_vs_internal_n5": t056_cpu.compute_paired_common_grid_comparison(
                        states_by_reg["internal_n15"][0], states_by_reg["internal_n15"][1],
                        states_by_reg["internal_n5"][0], states_by_reg["internal_n5"][1],
                    ),
                    "internal_n30_vs_internal_n5": t056_cpu.compute_paired_common_grid_comparison(
                        states_by_reg["internal_n30"][0], states_by_reg["internal_n30"][1],
                        states_by_reg["internal_n5"][0], states_by_reg["internal_n5"][1],
                    ),
                    "internal_n30_vs_internal_n15": t056_cpu.compute_paired_common_grid_comparison(
                        states_by_reg["internal_n30"][0], states_by_reg["internal_n30"][1],
                        states_by_reg["internal_n15"][0], states_by_reg["internal_n15"][1],
                    ),
                }

    # 4. Merge frozen seed=42 from accepted T056 CPU package (read-only, zero forwards!)
    with np.load(s42_npz_path, allow_pickle=False) as d42:
        for pid in prompt_ids:
            z0_42 = prompt_tensors[pid]["unclip_emb"].reshape(-1).numpy().astype(np.float32)
            z0_norm_42 = float(np.linalg.norm(z0_42))
            for ak in (t055b.ARM_A_KEY, t055b.ARM_B_KEY):
                ashort = t056_cpu.ARM_SHORT_MAP[ak]
                p_doc = s42_summary["per_prompt"][pid]["arms"][ak]
                for rid, n_steps in (("internal_n5", 5), ("internal_n15", 15), ("internal_n30", 30)):
                    rm = dict(p_doc["regimes"][rid])
                    traj42 = d42[f"traj_{pid}_{ashort}_{rid}"]
                    ep_norm_42 = float(np.linalg.norm(traj42[-1]))
                    rm["endpoint_norm_l2"] = ep_norm_42
                    rm["z0_norm_l2"] = z0_norm_42
                    metrics_by_seed[42][pid][ak] = metrics_by_seed[42][pid].get(ak, {})
                    metrics_by_seed[42][pid][ak][rid] = {
                        k: v
                        for k, v in rm.items()
                        if k not in ("adjacent_cos_native", "adjacent_cos_common", "native_step_norms", "step_norm_over_dt", "common_grid_points")
                    }
                    all_csv_rows.append(
                        {
                            "seed": 42,
                            "source_package": "STC_STAGE_A_T056_CPU_OPERATOR_DYNAMICS_V1_20261211",
                            "prompt_id": pid,
                            "arm_key": ak,
                            "regime_id": rid,
                            "n_steps": n_steps,
                            "all_finite": bool(rm["all_finite"]),
                            "z0_norm_l2": round(z0_norm_42, 6),
                            "endpoint_norm_l2": round(ep_norm_42, 6),
                            "net_displacement_l2": round(float(rm["net_displacement_l2"]), 6),
                            "cumulative_path_l2_native": round(float(rm["cumulative_path_l2_native"]), 6),
                            "cumulative_path_l2_common": round(float(rm["cumulative_path_l2_common"]), 6),
                            "straightness_native": round(float(rm["straightness_native"]), 6),
                            "straightness_common": round(float(rm["straightness_common"]), 6),
                            "final_cos_vs_z0": round(float(rm["final_cos_vs_z0"]), 6),
                            "adj_cos_native_mean": round(float(rm["adjacent_cos_native_mean"]), 6),
                        }
                    )
                comparisons_by_seed[42][pid][ak] = {
                    k: p_doc["comparisons"][k]
                    for k in ("internal_n15_vs_internal_n5", "internal_n30_vs_internal_n5", "internal_n30_vs_internal_n15")
                }

    # 5. Enforce call budget invariants
    counts_by_category: dict[str, int] = {}
    core_calls = 0
    fixture_calls = 0
    for rec in call_ledger:
        cat = str(rec["category"])
        counts_by_category[cat] = counts_by_category.get(cat, 0) + 1
        if "zero_step" in cat or "repeatability" in cat:
            fixture_calls += 1
        else:
            core_calls += 1

    total_calls = len(call_ledger)
    if core_calls != MAX_CORE_FORWARDS or fixture_calls > MAX_FIXTURE_FORWARDS or total_calls > MAX_TOTAL_FORWARDS:
        raise t056_cpu.T056Error(
            f"Budget invariant failed: core={core_calls}, fixture={fixture_calls}, total={total_calls}"
        )

    # 6. Write compact NPZ for seeds 17 & 101
    npz_out = arrays_dir / "t056_cross_seed_17_101_trajectories_compact.npz"
    tmp_npz = npz_out.with_suffix(".npz.tmp")
    with tmp_npz.open("wb") as fh:
        np.savez_compressed(fh, **npz_payload)
    tmp_npz.replace(npz_out)
    npz_sha = _sha256_file(npz_out)

    # 7. Write 90-row CSV
    csv_out = receipts_dir / "t056_cross_seed_per_prompt_metrics.csv"
    csv_fields = (
        "seed", "source_package", "prompt_id", "arm_key", "regime_id", "n_steps", "all_finite",
        "z0_norm_l2", "endpoint_norm_l2", "net_displacement_l2",
        "cumulative_path_l2_native", "cumulative_path_l2_common",
        "straightness_native", "straightness_common", "final_cos_vs_z0", "adj_cos_native_mean",
    )
    tmp_csv = csv_out.with_name(csv_out.name + ".tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for r in sorted(all_csv_rows, key=lambda x: (int(x["seed"]), prompt_ids.index(x["prompt_id"]), x["arm_key"], int(x["n_steps"]))):
            w.writerow(r)
    tmp_csv.replace(csv_out)

    # 8. Build per-seed descriptive summaries & paired refinement means
    per_seed_summary: dict[str, Any] = {}
    for seed in ALL_REPORTED_SEEDS:
        contr = _compute_seed_primary_contrasts(metrics_by_seed[seed], prompt_ids)
        paired_agg: dict[str, Any] = {}
        for ak in (t055b.ARM_A_KEY, t055b.ARM_B_KEY):
            paired_agg[ak] = {}
            for c_key in ("internal_n15_vs_internal_n5", "internal_n30_vs_internal_n5", "internal_n30_vs_internal_n15"):
                gaps = [float(comparisons_by_seed[seed][pid][ak][c_key]["endpoint_l2_gap"]) for pid in prompt_ids]
                coss = [float(comparisons_by_seed[seed][pid][ak][c_key]["endpoint_cosine"]) for pid in prompt_ids]
                paired_agg[ak][c_key] = {
                    "endpoint_l2_gap_mean": float(np.mean(gaps)),
                    "endpoint_l2_gap_min": float(np.min(gaps)),
                    "endpoint_l2_gap_max": float(np.max(gaps)),
                    "endpoint_cosine_mean": float(np.mean(coss)),
                }
        per_seed_summary[str(seed)] = {
            "source_package": "STC_STAGE_A_T056_CPU_OPERATOR_DYNAMICS_V1_20261211" if seed == 42 else "T056_CROSS_SEED_NEW",
            "per_prompt": metrics_by_seed[seed],
            "paired_refinement_gaps_by_prompt": comparisons_by_seed[seed],
            "paired_refinement_gaps_mean": paired_agg,
            **contr,
        }

    summary_doc = {
        "schema": CROSS_SEED_SUMMARY_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "CPU_ONLY",
        "replication_seeds": list(REPLICATION_SEEDS),
        "reference_seed": 42,
        "reference_seed_source_package": "STC_STAGE_A_T056_CPU_OPERATOR_DYNAMICS_V1_20261211",
        "prompts": prompt_ids,
        "regimes": [r["regime_id"] for r in CROSS_REGIME_SPECS],
        "ext_alpha_replicated": False,
        "per_seed": per_seed_summary,
    }
    _atomic_write_json(receipts_dir / "t056_cross_seed_metrics_summary.json", summary_doc)

    ledger_doc = {
        "schema": CROSS_SEED_LEDGER_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "CPU_ONLY",
        "gpu_calls": 0,
        "prior_calls": 0,
        "decoder_calls": 0,
        "optimizer_updates": 0,
        "historical_replay_calls": 0,
        "reserve23_opened": False,
        "heldout50_opened": False,
        "excluded13_opened": False,
        "core_model_forwards": core_calls,
        "fixture_model_forwards": fixture_calls,
        "total_model_forwards": total_calls,
        "max_core_forwards": MAX_CORE_FORWARDS,
        "max_fixture_forwards": MAX_FIXTURE_FORWARDS,
        "max_total_forwards": MAX_TOTAL_FORWARDS,
        "counts_by_category": counts_by_category,
        "zero_step_identity_checks": zero_step_checks,
        "deterministic_repeatability_checks": repeat_checks,
        "input_hashes": {
            "script_sha256": _sha256_file(Path(__file__).resolve()),
            "t055b_prior_embeds_npz_sha256": str(prior_rec["prior_embeds_npz_sha256"]),
            "seed42_reference_arrays_npz_sha256": s42_npz_sha,
            "seed42_reference_summary_json_sha256": _sha256_file(s42_summary_path),
            "replicated_endpoints_17_101": ep_receipts,
        },
        "output_hashes": {
            "t056_cross_seed_17_101_trajectories_compact_npz_sha256": npz_sha,
            "array_count": len(npz_payload),
        },
    }
    _atomic_write_json(receipts_dir / "t056_cross_seed_ledger.json", ledger_doc)

    # 9. Render F5 & F6 figures
    fig_specs = render_phase2_figures(
        figures_dir=figures_dir,
        seed42_summary=s42_summary,
        seed42_arrays_npz=s42_npz_path,
        cross_seed_summary=summary_doc,
        prompt_ids=prompt_ids,
    )
    _atomic_write_json(
        receipts_dir / "t056_phase2_figure_specs.json",
        {
            "schema": "stage-a-t056-phase2-figure-specs-v1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "figures": fig_specs,
        },
    )

    return {
        "ok": True,
        "core_model_forwards": core_calls,
        "fixture_model_forwards": fixture_calls,
        "total_model_forwards": total_calls,
        "npz_sha256": npz_sha,
        "array_count": len(npz_payload),
        "figures": [f["filename"] for f in fig_specs],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="STC-T056 CPU-Only Cross-Seed Confirmation (seeds 17 & 101)")
    parser.add_argument(
        "--t055b-task-dir",
        type=Path,
        default=CONTROL_ROOT / "tasks" / "T055B_HISTORICAL_PROMPTS",
    )
    parser.add_argument(
        "--t056-cpu-release-dir",
        type=Path,
        default=CONTROL_ROOT / os.environ.get("STC_REPORTS_ROOT", "reports") / "03_coordination" / "architect_reports" / "STC_STAGE_A_T056_CPU_OPERATOR_DYNAMICS_V1_20261211",
    )
    parser.add_argument(
        "--t053-run-out-dir",
        type=Path,
        default=t055_core.DEFAULT_T053_RUN_OUT_DIR,
    )
    parser.add_argument(
        "--t053-config-path",
        type=Path,
        default=t055_core.DEFAULT_T053_CONFIG_PATH,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=CONTROL_ROOT / "tasks" / "T056_VISUAL_AND_CROSS_SEED",
    )
    args = parser.parse_args(argv)

    res = run_cross_seed_confirmation(
        t055b_task_dir=args.t055b_task_dir,
        t056_cpu_release_dir=args.t056_cpu_release_dir,
        t053_run_out_dir=args.t053_run_out_dir,
        t053_config_path=args.t053_config_path,
        out_dir=args.out_dir,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
