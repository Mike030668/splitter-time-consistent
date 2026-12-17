#!/usr/bin/env python3
"""Offline pixel-drift, color-centroid, and pure-PIL figure analysis for STC-T061 (0 model calls)."""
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

ARMS_ALL: tuple[str, ...] = ("frozen_a42", "ft_42", "scratch_42", "static_hold")
SPARSE_ORDS: tuple[int, ...] = (0, 6, 12, 18, 24, 30)
ARM_COLORS: dict[str, tuple[int, int, int]] = {
    "frozen_a42": (30, 100, 210),
    "ft_42": (215, 45, 45),
    "scratch_42": (30, 155, 65),
    "static_hold": (120, 120, 120),
}
ARM_LABELS: dict[str, str] = {
    "frozen_a42": "Frozen A42",
    "ft_42": "Fine-tune 42",
    "scratch_42": "Scratch 42",
    "static_hold": "Static/Hold",
}


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def _frame_path(task_dir: Path, scenario_id: str, arm: str, ord_i: int) -> Path:
    if ord_i == 0 or arm == "static_hold":
        return task_dir / "frames" / scenario_id / "anchor_ord00.png"
    return task_dir / "frames" / scenario_id / f"{arm}_ord{ord_i:02d}.png"


def _mask_stats(mask: np.ndarray) -> dict[str, Any]:
    total = int(mask.size)
    ys, xs = np.nonzero(mask)
    cnt = int(xs.size)
    if cnt == 0:
        return {
            "pixel_count": 0,
            "area_pct": 0.0,
            "centroid_x_px": None,
            "centroid_y_px": None,
            "bbox_w_px": 0,
            "bbox_h_px": 0,
        }
    return {
        "pixel_count": cnt,
        "area_pct": round(100.0 * cnt / float(total), 4),
        "centroid_x_px": round(float(np.mean(xs)), 3),
        "centroid_y_px": round(float(np.mean(ys)), 3),
        "bbox_w_px": int(np.max(xs) - np.min(xs) + 1),
        "bbox_h_px": int(np.max(ys) - np.min(ys) + 1),
    }


def _red_sphere_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 120.0) & ((r - g) > 55.0) & ((r - b) > 55.0)


def _red_sphere_geom_mask(rgb: np.ndarray) -> np.ndarray:
    """Shadow-inclusive red sphere body mask excluding lower tabletop reflection (y <= 685)."""
    h, w, _ = rgb.shape
    yy = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], (h, w))
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 45.0) & ((r - g) > 25.0) & ((r - b) > 25.0) & (yy <= 685)


def _geom_bbox_stats(mask: np.ndarray) -> dict[str, Any]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return {"geom_center_x_px": None, "geom_center_y_px": None, "geom_bbox_w_px": 0, "geom_bbox_h_px": 0}
    xmin, xmax = int(np.min(xs)), int(np.max(xs))
    ymin, ymax = int(np.min(ys)), int(np.max(ys))
    return {
        "geom_center_x_px": round(0.5 * (xmin + xmax), 3),
        "geom_center_y_px": round(0.5 * (ymin + ymax), 3),
        "geom_bbox_w_px": int(xmax - xmin + 1),
        "geom_bbox_h_px": int(ymax - ymin + 1),
    }


def _yellow_sphere_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 150.0) & (g > 140.0) & (b < 110.0) & ((r - b) > 80.0) & ((g - b) > 70.0)


def _cyan_blue_sphere_mask(rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    yy = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], (h, w))
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (b > 150.0) & (g > 110.0) & (r < 115.0) & ((b - r) > 75.0) & (yy >= 320) & (yy <= 700)


def _draw_line_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    xlabel: str,
    ylabel: str,
    xs: Sequence[float],
    series: Mapping[str, Sequence[float | None]],
    y_min: float | None = None,
    y_max: float | None = None,
) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(252, 252, 254), outline=(180, 185, 195), width=1)
    draw.text((x0 + 10, y0 + 6), title, fill=(20, 24, 30))

    px0, py0, px1, py1 = x0 + 64, y0 + 40, x1 - 20, y1 - 36
    draw.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(210, 214, 220), width=1)

    vals: list[float] = []
    for ys in series.values():
        for v in ys:
            if v is not None and math.isfinite(v):
                vals.append(float(v))
    if not vals:
        vals = [0.0, 1.0]
    lo = float(min(vals)) if y_min is None else float(y_min)
    hi = float(max(vals)) if y_max is None else float(y_max)
    if abs(hi - lo) < 1e-6:
        lo -= 1.0
        hi += 1.0
    else:
        pad = 0.08 * (hi - lo)
        if y_min is None:
            lo -= pad
        if y_max is None:
            hi += pad

    # Horizontal grid + y labels
    for k in range(5):
        frac = k / 4.0
        yv = lo + frac * (hi - lo)
        py = int(round(py1 - frac * (py1 - py0)))
        draw.line([(px0, py), (px1, py)], fill=(235, 238, 242), width=1)
        draw.text((x0 + 6, py - 6), f"{yv:6.1f}", fill=(70, 75, 85))

    # X ticks
    xmin, xmax = float(min(xs)), float(max(xs))
    if abs(xmax - xmin) < 1e-6:
        xmax = xmin + 1.0
    for xv in (0, 6, 12, 18, 24, 30):
        if xmin <= xv <= xmax:
            px = int(round(px0 + (xv - xmin) / (xmax - xmin) * (px1 - px0)))
            draw.line([(px, py0), (px, py1)], fill=(242, 244, 248), width=1)
            draw.text((px - 6, py1 + 4), str(xv), fill=(70, 75, 85))
    draw.text(((px0 + px1) // 2 - 36, y1 - 16), xlabel, fill=(40, 45, 55))
    draw.text((x0 + 10, y0 + 22), ylabel, fill=(55, 60, 72))

    # Zero line if within range
    if lo < 0.0 < hi:
        zy = int(round(py1 - (0.0 - lo) / (hi - lo) * (py1 - py0)))
        draw.line([(px0, zy), (px1, zy)], fill=(170, 175, 185), width=1)

    for arm in ARMS_ALL:
        if arm not in series:
            continue
        ys = series[arm]
        color = ARM_COLORS[arm]
        pts: list[tuple[int, int]] = []
        for xv, yv in zip(xs, ys):
            if yv is None or not math.isfinite(yv):
                continue
            px = int(round(px0 + (float(xv) - xmin) / (xmax - xmin) * (px1 - px0)))
            py = int(round(py1 - (float(yv) - lo) / (hi - lo) * (py1 - py0)))
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=3)
        for px, py in pts:
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=color)


def _draw_legend(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    cur = x
    for arm in ARMS_ALL:
        c = ARM_COLORS[arm]
        draw.rectangle([cur, y + 2, cur + 16, y + 12], fill=c)
        lbl = ARM_LABELS[arm]
        draw.text((cur + 22, y), lbl, fill=(25, 28, 35))
        cur += 22 + len(lbl) * 7 + 22


def run_analysis(task_dir: Path, out_dir: Path) -> dict[str, Any]:
    task_dir = Path(task_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cpu_diag = json.loads((task_dir / "receipts/t061_cpu_diagnostics_v1.json").read_text(encoding="utf-8"))
    trajs = np.load(task_dir / "work/t061_cpu_trajectories_v1.npz", allow_pickle=False)

    # 1. CPU latent displacement curves
    cpu_curves: dict[str, dict[str, list[float]]] = {}
    for sid in ("sphere_translate", "sphere_interact"):
        cpu_curves[sid] = {"static_hold": [0.0] * 31}
        for arm in ("frozen_a42", "ft_42", "scratch_42"):
            z = np.asarray(trajs[f"traj_{sid}_{arm}_n30"], dtype=np.float64)
            d = np.linalg.norm(z - z[0:1], axis=-1)
            cpu_curves[sid][arm] = [round(float(v), 5) for v in d]

    # 2. sphere_translate pixel + red centroid + shadow-inclusive geometric bbox analysis (ord 0..30)
    t1_anchor_rgb = _load_rgb(_frame_path(task_dir, "sphere_translate", "static_hold", 0))
    t1_anchor_red = _mask_stats(_red_sphere_mask(t1_anchor_rgb))
    t1_anchor_geom = _geom_bbox_stats(_red_sphere_geom_mask(t1_anchor_rgb))
    t1_ax = t1_anchor_red["centroid_x_px"]
    t1_ay = t1_anchor_red["centroid_y_px"]
    t1_gx = t1_anchor_geom["geom_center_x_px"]

    t1_arms: dict[str, Any] = {}
    for arm in ARMS_ALL:
        frames_rec: list[dict[str, Any]] = []
        prev_rgb = None
        for ord_i in range(31):
            rgb = _load_rgb(_frame_path(task_dir, "sphere_translate", arm, ord_i))
            mae0 = float(np.mean(np.abs(rgb - t1_anchor_rgb)))
            l2_0 = float(np.sqrt(np.mean((rgb - t1_anchor_rgb) ** 2)))
            step_mae = 0.0 if prev_rgb is None else float(np.mean(np.abs(rgb - prev_rgb)))
            prev_rgb = rgb
            ms = _mask_stats(_red_sphere_mask(rgb))
            gm = _geom_bbox_stats(_red_sphere_geom_mask(rgb))
            dx = (ms["centroid_x_px"] - t1_ax) if (ms["centroid_x_px"] is not None and t1_ax is not None) else None
            dy = (ms["centroid_y_px"] - t1_ay) if (ms["centroid_y_px"] is not None and t1_ay is not None) else None
            disp = math.hypot(dx, dy) if (dx is not None and dy is not None) else None
            gdx = (gm["geom_center_x_px"] - t1_gx) if (gm["geom_center_x_px"] is not None and t1_gx is not None) else None
            frames_rec.append(
                {
                    "ord": ord_i,
                    "mae_vs_ord0": round(mae0, 4),
                    "rmse_vs_ord0": round(l2_0, 4),
                    "step_mae": round(step_mae, 4),
                    "red_mask": ms,
                    "geom_bbox": gm,
                    "dx_vs_ord0_px": round(dx, 3) if dx is not None else None,
                    "dy_vs_ord0_px": round(dy, 3) if dy is not None else None,
                    "disp_vs_ord0_px": round(disp, 3) if disp is not None else None,
                    "geom_dx_px": round(gdx, 3) if gdx is not None else None,
                }
            )
        valid_dx = [f["dx_vs_ord0_px"] for f in frames_rec if f["dx_vs_ord0_px"] is not None]
        valid_disp = [f["disp_vs_ord0_px"] for f in frames_rec if f["disp_vs_ord0_px"] is not None]
        valid_gdx = [f["geom_dx_px"] for f in frames_rec if f["geom_dx_px"] is not None]
        t1_arms[arm] = {
            "final_mae_vs_ord0": frames_rec[-1]["mae_vs_ord0"],
            "max_mae_vs_ord0": round(max(f["mae_vs_ord0"] for f in frames_rec), 4),
            "mean_step_mae": round(float(np.mean([f["step_mae"] for f in frames_rec[1:]])), 4),
            "final_dx_px": frames_rec[-1]["dx_vs_ord0_px"],
            "final_dy_px": frames_rec[-1]["dy_vs_ord0_px"],
            "final_disp_px": frames_rec[-1]["disp_vs_ord0_px"],
            "max_abs_dx_px": round(max(abs(v) for v in valid_dx), 3) if valid_dx else None,
            "max_disp_px": round(max(valid_disp), 3) if valid_disp else None,
            "final_geom_dx_px": frames_rec[-1]["geom_dx_px"],
            "max_abs_geom_dx_px": round(max(abs(v) for v in valid_gdx), 3) if valid_gdx else None,
            "anchor_geom_bbox_w_px": t1_anchor_geom["geom_bbox_w_px"],
            "final_geom_bbox_w_px": frames_rec[-1]["geom_bbox"]["geom_bbox_w_px"],
            "min_geom_bbox_w_px": min(f["geom_bbox"]["geom_bbox_w_px"] for f in frames_rec),
            "min_red_area_pct": round(min(f["red_mask"]["area_pct"] for f in frames_rec), 4),
            "max_red_area_pct": round(max(f["red_mask"]["area_pct"] for f in frames_rec), 4),
            "frames": frames_rec,
        }

    # 3. sphere_interact sparse pixel + yellow/cyan-blue centroid analysis (ord 0,6,12,18,24,30)
    t2_anchor_rgb = _load_rgb(_frame_path(task_dir, "sphere_interact", "static_hold", 0))
    t2_ayel = _mask_stats(_yellow_sphere_mask(t2_anchor_rgb))
    t2_ablu = _mask_stats(_cyan_blue_sphere_mask(t2_anchor_rgb))
    t2_adist = (
        math.hypot(t2_ayel["centroid_x_px"] - t2_ablu["centroid_x_px"], t2_ayel["centroid_y_px"] - t2_ablu["centroid_y_px"])
        if (t2_ayel["centroid_x_px"] is not None and t2_ablu["centroid_x_px"] is not None)
        else None
    )

    t2_arms: dict[str, Any] = {}
    for arm in ARMS_ALL:
        frames_rec = []
        prev_rgb = None
        for ord_i in SPARSE_ORDS:
            rgb = _load_rgb(_frame_path(task_dir, "sphere_interact", arm, ord_i))
            mae0 = float(np.mean(np.abs(rgb - t2_anchor_rgb)))
            l2_0 = float(np.sqrt(np.mean((rgb - t2_anchor_rgb) ** 2)))
            step_mae = 0.0 if prev_rgb is None else float(np.mean(np.abs(rgb - prev_rgb)))
            prev_rgb = rgb
            ym = _mask_stats(_yellow_sphere_mask(rgb))
            bm = _mask_stats(_cyan_blue_sphere_mask(rgb))
            dist = (
                math.hypot(ym["centroid_x_px"] - bm["centroid_x_px"], ym["centroid_y_px"] - bm["centroid_y_px"])
                if (ym["centroid_x_px"] is not None and bm["centroid_x_px"] is not None)
                else None
            )
            ddist = (dist - t2_adist) if (dist is not None and t2_adist is not None) else None
            ydisp = (
                math.hypot(ym["centroid_x_px"] - t2_ayel["centroid_x_px"], ym["centroid_y_px"] - t2_ayel["centroid_y_px"])
                if (ym["centroid_x_px"] is not None and t2_ayel["centroid_x_px"] is not None)
                else None
            )
            bdisp = (
                math.hypot(bm["centroid_x_px"] - t2_ablu["centroid_x_px"], bm["centroid_y_px"] - t2_ablu["centroid_y_px"])
                if (bm["centroid_x_px"] is not None and t2_ablu["centroid_x_px"] is not None)
                else None
            )
            frames_rec.append(
                {
                    "ord": ord_i,
                    "mae_vs_ord0": round(mae0, 4),
                    "rmse_vs_ord0": round(l2_0, 4),
                    "sparse_step_mae": round(step_mae, 4),
                    "yellow_mask": ym,
                    "cyan_blue_mask": bm,
                    "inter_sphere_dist_px": round(dist, 3) if dist is not None else None,
                    "delta_dist_vs_ord0_px": round(ddist, 3) if ddist is not None else None,
                    "yellow_disp_px": round(ydisp, 3) if ydisp is not None else None,
                    "cyan_blue_disp_px": round(bdisp, 3) if bdisp is not None else None,
                }
            )
        t2_arms[arm] = {
            "final_mae_vs_ord0": frames_rec[-1]["mae_vs_ord0"],
            "max_mae_vs_ord0": round(max(f["mae_vs_ord0"] for f in frames_rec), 4),
            "final_inter_sphere_dist_px": frames_rec[-1]["inter_sphere_dist_px"],
            "final_delta_dist_px": frames_rec[-1]["delta_dist_vs_ord0_px"],
            "final_yellow_disp_px": frames_rec[-1]["yellow_disp_px"],
            "final_cyan_blue_disp_px": frames_rec[-1]["cyan_blue_disp_px"],
            "frames": frames_rec,
        }

    # 4. Figure 1: CPU latent dynamics
    f1_path = out_dir / "t061_f01_cpu_latent_dynamics.png"
    im1 = Image.new("RGB", (1280, 520), (245, 247, 250))
    d1 = ImageDraw.Draw(im1)
    d1.text((24, 14), "STC-T061 Phase 3 CPU Latent Displacement ||z_t - z_0||_2 (alpha=1.0, N30, seed42)", fill=(15, 20, 28))
    _draw_legend(d1, 24, 38)
    _draw_line_panel(
        d1,
        (20, 64, 630, 496),
        f"sphere_translate (cross-arm E_common={cpu_diag['cross_arm_descriptive']['sphere_translate']['cross_arm_e_common']})",
        "Ordinal (0..30)",
        "||z_t - z_0||_2",
        list(range(31)),
        cpu_curves["sphere_translate"],
        y_min=0.0,
    )
    _draw_line_panel(
        d1,
        (650, 64, 1260, 496),
        f"sphere_interact (cross-arm E_common={cpu_diag['cross_arm_descriptive']['sphere_interact']['cross_arm_e_common']})",
        "Ordinal (0..30)",
        "||z_t - z_0||_2",
        list(range(31)),
        cpu_curves["sphere_interact"],
        y_min=0.0,
    )
    im1.save(f1_path, format="PNG")

    # 5. Figure 2: Pixel MAE & Color-Centroid Diagnostics
    f2_path = out_dir / "t061_f02_pixel_and_centroid_drift.png"
    im2 = Image.new("RGB", (1280, 880), (245, 247, 250))
    d2 = ImageDraw.Draw(im2)
    d2.text((24, 14), "STC-T061 Decoded Pixel Drift & Heuristic Color-Centroid Diagnostics (768x768, 0 extra model calls)", fill=(15, 20, 28))
    _draw_legend(d2, 24, 38)
    _draw_line_panel(
        d2,
        (20, 64, 630, 458),
        "sphere_translate: Pixel MAE vs ord 0 (native ord 0..30)",
        "Ordinal (0..30)",
        "MAE [0..255]",
        list(range(31)),
        {a: [f["mae_vs_ord0"] for f in t1_arms[a]["frames"]] for a in ARMS_ALL},
        y_min=0.0,
    )
    _draw_line_panel(
        d2,
        (650, 64, 1260, 458),
        "sphere_translate: Shadow-Inclusive Sphere BBox Center dx (+right px)",
        "Ordinal (0..30)",
        "geom_dx (px)",
        list(range(31)),
        {a: [f["geom_dx_px"] for f in t1_arms[a]["frames"]] for a in ARMS_ALL},
    )
    _draw_line_panel(
        d2,
        (20, 474, 630, 864),
        "sphere_interact: Sparse Pixel MAE vs ord 0 (ord 0,6,12,18,24,30)",
        "Sparse Ordinal",
        "MAE [0..255]",
        list(SPARSE_ORDS),
        {a: [f["mae_vs_ord0"] for f in t2_arms[a]["frames"]] for a in ARMS_ALL},
        y_min=0.0,
    )
    _draw_line_panel(
        d2,
        (650, 474, 1260, 864),
        "sphere_interact: Heuristic Yellow-to-Cyan Sphere Distance (px)",
        "Sparse Ordinal",
        "Distance (px)",
        list(SPARSE_ORDS),
        {a: [f["inter_sphere_dist_px"] for f in t2_arms[a]["frames"]] for a in ARMS_ALL},
    )
    im2.save(f2_path, format="PNG")

    summary = {
        "schema": "stc-t061-pixel-and-centroid-analysis-v1",
        "generated_at_utc": utc_now_iso(),
        "extra_model_calls": 0,
        "segmentation_disclosures": {
            "sphere_translate_red_mask": "R>120 & (R-G)>55 & (R-B)>55; bright-red photometric mask on 768x768 RGB (sensitive to left-side shadow & tabletop specular reflections).",
            "sphere_translate_geom_mask": "R>45 & (R-G)>25 & (R-B)>25 & y<=685; shadow-inclusive sphere-body bounding box excluding lower tabletop reflection.",
            "sphere_interact_yellow_mask": "R>150 & G>140 & B<110 & (R-B)>80 & (G-B)>70.",
            "sphere_interact_cyan_blue_mask": "B>150 & G>110 & R<115 & (B-R)>75 & 320<=y<=700; lower-half y-band separates cyan-blue foreground sphere from darker blue background; heuristic only, not physical ground truth.",
        },
        "sphere_translate": {
            "anchor_red_mask": t1_anchor_red,
            "anchor_geom_bbox": t1_anchor_geom,
            "arms": t1_arms,
        },
        "sphere_interact": {
            "anchor_yellow_mask": t2_ayel,
            "anchor_cyan_blue_mask": t2_ablu,
            "anchor_inter_sphere_dist_px": round(t2_adist, 3) if t2_adist is not None else None,
            "arms": t2_arms,
        },
        "figures": {
            "t061_f01_cpu_latent_dynamics.png": sha256_file(f1_path),
            "t061_f02_pixel_and_centroid_drift.png": sha256_file(f2_path),
        },
    }
    atomic_write_json(out_dir / "t061_pixel_centroid_analysis_v1.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="STC-T061 Offline Pixel/Centroid Analysis & Figures")
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    rec = run_analysis(Path(args.task_dir), Path(args.out_dir))
    compact = {
        "schema": rec["schema"],
        "extra_model_calls": rec["extra_model_calls"],
        "sphere_translate_summary": {
            a: {k: v for k, v in rec["sphere_translate"]["arms"][a].items() if k != "frames"}
            for a in ARMS_ALL
        },
        "sphere_interact_summary": {
            a: {k: v for k, v in rec["sphere_interact"]["arms"][a].items() if k != "frames"}
            for a in ARMS_ALL
        },
        "figures": rec["figures"],
    }
    print(json.dumps(compact, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
