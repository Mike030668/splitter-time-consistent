#!/usr/bin/env python3
"""Offline pixel-drift, background-border, landmark/face-color, and pure-PIL figure analysis for STC-T061-B (0 model calls)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_stage_a_t059_gain_core_v1 import atomic_write_json, sha256_file, utc_now_iso  # noqa: E402
from analyze_stc_t061_results_v1 import (  # noqa: E402
    ARMS_ALL,
    _draw_legend,
    _draw_line_panel,
    _frame_path,
    _load_rgb,
    _mask_stats,
)


def _bg_border_mask(h: int = 768, w: int = 768) -> np.ndarray:
    yy = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], (h, w))
    xx = np.broadcast_to(np.arange(w, dtype=np.int32)[None, :], (h, w))
    return (yy < 96) | (((xx < 48) | (xx >= w - 48)) & (yy < 480))


def _sphere_silhouette_mask(rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    yy = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], (h, w))
    xx = np.broadcast_to(np.arange(w, dtype=np.int32)[None, :], (h, w))
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    is_white = (r > 135.0) & (g > 135.0) & (b > 135.0)
    is_red = (r > 120.0) & ((r - g) > 55.0) & ((r - b) > 55.0)
    return (yy >= 140) & (yy <= 640) & (xx >= 100) & (xx <= 670) & (is_white | is_red)


def _sphere_red_landmark_mask(rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    yy = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], (h, w))
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 130.0) & ((r - g) > 65.0) & ((r - b) > 65.0) & (yy <= 640)


def _cube_yellow_face_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 160.0) & (g > 150.0) & (b < 95.0) & ((r - b) > 100.0)


def _cube_blue_face_mask(rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    yy = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], (h, w))
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (b > 140.0) & (r < 65.0) & (g < 85.0) & ((b - g) > 80.0) & (yy >= 160) & (yy <= 705)


def _bbox_center(mask: np.ndarray) -> dict[str, Any]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return {"cx": None, "cy": None, "w": 0, "h": 0, "area_pct": 0.0}
    xmin, xmax = int(np.min(xs)), int(np.max(xs))
    ymin, ymax = int(np.min(ys)), int(np.max(ys))
    return {
        "cx": round(0.5 * (xmin + xmax), 3),
        "cy": round(0.5 * (ymin + ymax), 3),
        "w": int(xmax - xmin + 1),
        "h": int(ymax - ymin + 1),
        "area_pct": round(100.0 * float(xs.size) / float(mask.size), 4),
    }


def run_analysis(task_dir: Path, out_dir: Path) -> dict[str, Any]:
    task_dir = Path(task_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cpu_diag = json.loads((task_dir / "receipts/t061_b_cpu_diagnostics_v1.json").read_text(encoding="utf-8"))
    trajs = np.load(task_dir / "work/t061_b_cpu_trajectories_v1.npz", allow_pickle=False)
    bg_mask = _bg_border_mask(768, 768)

    # 1. CPU latent displacement curves
    cpu_curves: dict[str, dict[str, list[float]]] = {}
    for sid in ("patterned_sphere", "colored_cube"):
        cpu_curves[sid] = {"static_hold": [0.0] * 31}
        for arm in ("frozen_a42", "ft_42", "scratch_42"):
            z = np.asarray(trajs[f"traj_{sid}_{arm}_n30"], dtype=np.float64)
            d = np.linalg.norm(z - z[0:1], axis=-1)
            cpu_curves[sid][arm] = [round(float(v), 5) for v in d]

    # 2. patterned_sphere (ord 0..30)
    s1_anc = _load_rgb(_frame_path(task_dir, "patterned_sphere", "static_hold", 0))
    s1_anc_sil = _bbox_center(_sphere_silhouette_mask(s1_anc))
    s1_anc_red = _mask_stats(_sphere_red_landmark_mask(s1_anc))
    s1_anc_rel_rx = (s1_anc_red["centroid_x_px"] - s1_anc_sil["cx"]) if (s1_anc_red["centroid_x_px"] is not None and s1_anc_sil["cx"] is not None) else None
    s1_anc_rel_ry = (s1_anc_red["centroid_y_px"] - s1_anc_sil["cy"]) if (s1_anc_red["centroid_y_px"] is not None and s1_anc_sil["cy"] is not None) else None

    s1_arms: dict[str, Any] = {}
    for arm in ARMS_ALL:
        frames_rec: list[dict[str, Any]] = []
        prev = None
        for ord_i in range(31):
            rgb = _load_rgb(_frame_path(task_dir, "patterned_sphere", arm, ord_i))
            mae0 = float(np.mean(np.abs(rgb - s1_anc)))
            bg_mae0 = float(np.mean(np.abs(rgb[bg_mask] - s1_anc[bg_mask])))
            step_mae = 0.0 if prev is None else float(np.mean(np.abs(rgb - prev)))
            prev = rgb
            sil = _bbox_center(_sphere_silhouette_mask(rgb))
            red = _mask_stats(_sphere_red_landmark_mask(rgb))
            sil_dx = (sil["cx"] - s1_anc_sil["cx"]) if (sil["cx"] is not None and s1_anc_sil["cx"] is not None) else None
            sil_dy = (sil["cy"] - s1_anc_sil["cy"]) if (sil["cy"] is not None and s1_anc_sil["cy"] is not None) else None
            rel_rx = ((red["centroid_x_px"] - sil["cx"]) - s1_anc_rel_rx) if (red["centroid_x_px"] is not None and sil["cx"] is not None and s1_anc_rel_rx is not None) else None
            rel_ry = ((red["centroid_y_px"] - sil["cy"]) - s1_anc_rel_ry) if (red["centroid_y_px"] is not None and sil["cy"] is not None and s1_anc_rel_ry is not None) else None
            frames_rec.append({
                "ord": ord_i,
                "mae_vs_ord0": round(mae0, 4),
                "bg_border_mae_vs_ord0": round(bg_mae0, 4),
                "step_mae": round(step_mae, 4),
                "silhouette": sil,
                "red_landmark": red,
                "sil_dx_px": round(sil_dx, 3) if sil_dx is not None else None,
                "sil_dy_px": round(sil_dy, 3) if sil_dy is not None else None,
                "rel_red_dx_px": round(rel_rx, 3) if rel_rx is not None else None,
                "rel_red_dy_px": round(rel_ry, 3) if rel_ry is not None else None,
            })
        valid_rel = [f["rel_red_dx_px"] for f in frames_rec if f["rel_red_dx_px"] is not None]
        s1_arms[arm] = {
            "final_mae_vs_ord0": frames_rec[-1]["mae_vs_ord0"],
            "max_mae_vs_ord0": round(max(f["mae_vs_ord0"] for f in frames_rec), 4),
            "final_bg_border_mae": frames_rec[-1]["bg_border_mae_vs_ord0"],
            "mean_step_mae": round(float(np.mean([f["step_mae"] for f in frames_rec[1:]])), 4),
            "anchor_sil_w_px": s1_anc_sil["w"],
            "final_sil_w_px": frames_rec[-1]["silhouette"]["w"],
            "final_sil_dx_px": frames_rec[-1]["sil_dx_px"],
            "final_rel_red_dx_px": frames_rec[-1]["rel_red_dx_px"],
            "max_abs_rel_red_dx_px": round(max(abs(v) for v in valid_rel), 3) if valid_rel else None,
            "red_area_range_pct": [
                round(min(f["red_landmark"]["area_pct"] for f in frames_rec), 4),
                round(max(f["red_landmark"]["area_pct"] for f in frames_rec), 4),
            ],
            "frames": frames_rec,
        }

    # 3. colored_cube (ord 0..30)
    s2_anc = _load_rgb(_frame_path(task_dir, "colored_cube", "static_hold", 0))
    s2_ay = _mask_stats(_cube_yellow_face_mask(s2_anc))
    s2_ab = _mask_stats(_cube_blue_face_mask(s2_anc))
    s2_acube = _bbox_center(_cube_yellow_face_mask(s2_anc) | _cube_blue_face_mask(s2_anc))

    s2_arms: dict[str, Any] = {}
    for arm in ARMS_ALL:
        frames_rec = []
        prev = None
        for ord_i in range(31):
            rgb = _load_rgb(_frame_path(task_dir, "colored_cube", arm, ord_i))
            mae0 = float(np.mean(np.abs(rgb - s2_anc)))
            bg_mae0 = float(np.mean(np.abs(rgb[bg_mask] - s2_anc[bg_mask])))
            step_mae = 0.0 if prev is None else float(np.mean(np.abs(rgb - prev)))
            prev = rgb
            ym_bool = _cube_yellow_face_mask(rgb)
            bm_bool = _cube_blue_face_mask(rgb)
            ym = _mask_stats(ym_bool)
            bm = _mask_stats(bm_bool)
            cb = _bbox_center(ym_bool | bm_bool)
            yb_ratio = round(ym["area_pct"] / bm["area_pct"], 4) if bm["area_pct"] > 0.05 else None
            cdx = (cb["cx"] - s2_acube["cx"]) if (cb["cx"] is not None and s2_acube["cx"] is not None) else None
            aspect = round(cb["w"] / cb["h"], 4) if cb["h"] > 0 else None
            frames_rec.append({
                "ord": ord_i,
                "mae_vs_ord0": round(mae0, 4),
                "bg_border_mae_vs_ord0": round(bg_mae0, 4),
                "step_mae": round(step_mae, 4),
                "cube_bbox": cb,
                "cube_dx_px": round(cdx, 3) if cdx is not None else None,
                "cube_aspect_w_over_h": aspect,
                "yellow_face": ym,
                "blue_face": bm,
                "yellow_to_blue_area_ratio": yb_ratio,
            })
        ratios = [f["yellow_to_blue_area_ratio"] for f in frames_rec if f["yellow_to_blue_area_ratio"] is not None]
        s2_arms[arm] = {
            "final_mae_vs_ord0": frames_rec[-1]["mae_vs_ord0"],
            "max_mae_vs_ord0": round(max(f["mae_vs_ord0"] for f in frames_rec), 4),
            "final_bg_border_mae": frames_rec[-1]["bg_border_mae_vs_ord0"],
            "mean_step_mae": round(float(np.mean([f["step_mae"] for f in frames_rec[1:]])), 4),
            "anchor_cube_w_px": s2_acube["w"],
            "final_cube_w_px": frames_rec[-1]["cube_bbox"]["w"],
            "final_cube_dx_px": frames_rec[-1]["cube_dx_px"],
            "yellow_area_range_pct": [
                round(min(f["yellow_face"]["area_pct"] for f in frames_rec), 4),
                round(max(f["yellow_face"]["area_pct"] for f in frames_rec), 4),
            ],
            "blue_area_range_pct": [
                round(min(f["blue_face"]["area_pct"] for f in frames_rec), 4),
                round(max(f["blue_face"]["area_pct"] for f in frames_rec), 4),
            ],
            "yellow_to_blue_ratio_range": [min(ratios), max(ratios)] if ratios else None,
            "frames": frames_rec,
        }

    # 4. Figure 1: CPU latent dynamics
    f1_path = out_dir / "t061_b_f01_cpu_latent_dynamics.png"
    im1 = Image.new("RGB", (1280, 520), (245, 247, 250))
    d1 = ImageDraw.Draw(im1)
    d1.text((24, 14), "STC-T061-B Phase 2 CPU Latent Displacement ||z_t - z_0||_2 (alpha=1.0, N30, seed42)", fill=(15, 20, 28))
    _draw_legend(d1, 24, 38)
    _draw_line_panel(
        d1,
        (20, 64, 630, 496),
        f"patterned_sphere (cross-arm E_common={cpu_diag['cross_arm_descriptive']['patterned_sphere']['cross_arm_e_common']})",
        "Ordinal (0..30)",
        "||z_t - z_0||_2",
        list(range(31)),
        cpu_curves["patterned_sphere"],
        y_min=0.0,
    )
    _draw_line_panel(
        d1,
        (650, 64, 1260, 496),
        f"colored_cube (cross-arm E_common={cpu_diag['cross_arm_descriptive']['colored_cube']['cross_arm_e_common']})",
        "Ordinal (0..30)",
        "||z_t - z_0||_2",
        list(range(31)),
        cpu_curves["colored_cube"],
        y_min=0.0,
    )
    im1.save(f1_path, format="PNG")

    # 5. Figure 2: Pixel MAE & Landmark Diagnostics
    f2_path = out_dir / "t061_b_f02_pixel_and_landmark_diagnostics.png"
    im2 = Image.new("RGB", (1280, 880), (245, 247, 250))
    d2 = ImageDraw.Draw(im2)
    d2.text((24, 14), "STC-T061-B Decoded Pixel Drift & Heuristic Landmark Diagnostics (768x768, 0 extra model calls)", fill=(15, 20, 28))
    _draw_legend(d2, 24, 38)
    _draw_line_panel(
        d2,
        (20, 64, 630, 458),
        "patterned_sphere: Pixel MAE vs ord 0 (native ord 0..30)",
        "Ordinal (0..30)",
        "MAE [0..255]",
        list(range(31)),
        {a: [f["mae_vs_ord0"] for f in s1_arms[a]["frames"]] for a in ARMS_ALL},
        y_min=0.0,
    )
    _draw_line_panel(
        d2,
        (650, 64, 1260, 458),
        "patterned_sphere: Sphere-Relative Red-Check Landmark Shift rel_red_dx (px)",
        "Ordinal (0..30)",
        "rel_red_dx (px)",
        list(range(31)),
        {a: [f["rel_red_dx_px"] for f in s1_arms[a]["frames"]] for a in ARMS_ALL},
    )
    _draw_line_panel(
        d2,
        (20, 474, 630, 864),
        "colored_cube: Pixel MAE vs ord 0 (native ord 0..30)",
        "Ordinal (0..30)",
        "MAE [0..255]",
        list(range(31)),
        {a: [f["mae_vs_ord0"] for f in s2_arms[a]["frames"]] for a in ARMS_ALL},
        y_min=0.0,
    )
    _draw_line_panel(
        d2,
        (650, 474, 1260, 864),
        "colored_cube: Yellow-to-Blue Visible Face Area Ratio (ord 0..30)",
        "Ordinal (0..30)",
        "Yellow/Blue Ratio",
        list(range(31)),
        {a: [f["yellow_to_blue_area_ratio"] for f in s2_arms[a]["frames"]] for a in ARMS_ALL},
    )
    im2.save(f2_path, format="PNG")

    summary = {
        "schema": "stc-t061-b-landmark-analysis-v1",
        "generated_at_utc": utc_now_iso(),
        "extra_model_calls": 0,
        "heuristic_disclosures": {
            "bg_border_mask": "top 96px strip (y<96) + outer 48px side strips (y<480); diagnostic of camera/background drift.",
            "patterned_sphere_masks": "Silhouette=(white|red) in central band (140<=y<=640, 100<=x<=670); red_landmark=(R>130, R-G>65, R-B>65, y<=640). Heuristic only, not physical ground truth.",
            "colored_cube_masks": "Yellow face=(R>160, G>150, B<95, R-B>100); saturated blue right face=(B>140, R<65, G<85, B-G>80, 160<=y<=705). Reflects actual ord 0 anchor (yellow top/left, blue right; red top omitted by Prior).",
        },
        "patterned_sphere": {
            "anchor_silhouette": s1_anc_sil,
            "anchor_red_landmark": s1_anc_red,
            "arms": s1_arms,
        },
        "colored_cube": {
            "anchor_cube_bbox": s2_acube,
            "anchor_yellow_face": s2_ay,
            "anchor_blue_face": s2_ab,
            "arms": s2_arms,
        },
        "figures": {
            "t061_b_f01_cpu_latent_dynamics.png": sha256_file(f1_path),
            "t061_b_f02_pixel_and_landmark_diagnostics.png": sha256_file(f2_path),
        },
    }
    atomic_write_json(out_dir / "t061_b_landmark_analysis_v1.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="STC-T061-B Offline Landmark & Pixel Analysis")
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    rec = run_analysis(Path(args.task_dir), Path(args.out_dir))
    compact = {
        "schema": rec["schema"],
        "extra_model_calls": rec["extra_model_calls"],
        "patterned_sphere_summary": {a: {k: v for k, v in rec["patterned_sphere"]["arms"][a].items() if k != "frames"} for a in ARMS_ALL},
        "colored_cube_summary": {a: {k: v for k, v in rec["colored_cube"]["arms"][a].items() if k != "frames"} for a in ARMS_ALL},
        "figures": rec["figures"],
    }
    print(json.dumps(compact, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
