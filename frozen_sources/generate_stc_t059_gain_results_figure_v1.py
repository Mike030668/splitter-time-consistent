#!/usr/bin/env python3
"""Offline deterministic generator for T059-GAIN V2 CPU tables and figure T059-GAIN-F01.{svg,png}.

Zero model calls; reads only frozen T056 trajectories NPZ, T059-GAIN alpha=2 trajectories NPZ,
and T059-GAIN Phase 1 CPU results JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _load_data(t056_npz: Path, t059_npz: Path, phase1_json: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    p1 = json.loads(phase1_json.read_text(encoding="utf-8"))
    z56 = np.load(t056_npz, allow_pickle=False)
    z59 = np.load(t059_npz, allow_pickle=False)

    prompts = ("dog_grass", "phoenix_monet")
    a1 = {p: np.asarray(z56[f"traj_{p}_arm_a_internal_n30"], dtype=np.float64) for p in prompts}
    a2 = {p: np.asarray(z59[f"traj_{p}_arm_a_alpha2_n30"], dtype=np.float64) for p in prompts}

    per_step: list[dict[str, Any]] = []
    for k in range(31):
        p = k / 30.0
        cos_a1 = _cos(a1["dog_grass"][k], a1["phoenix_monet"][k])
        cos_a2 = _cos(a2["dog_grass"][k], a2["phoenix_monet"][k])
        l2_pair_a1 = float(np.linalg.norm(a1["dog_grass"][k] - a1["phoenix_monet"][k]))
        l2_pair_a2 = float(np.linalg.norm(a2["dog_grass"][k] - a2["phoenix_monet"][k]))
        row: dict[str, Any] = {
            "ord": k,
            "progress_p": round(p, 6),
            "cross_prompt_cos_alpha1": round(cos_a1, 6),
            "cross_prompt_cos_alpha2": round(cos_a2, 6),
            "cross_prompt_l2_alpha1": round(l2_pair_a1, 6),
            "cross_prompt_l2_alpha2": round(l2_pair_a2, 6),
        }
        for pid in prompts:
            for tag, arr in (("alpha1", a1[pid]), ("alpha2", a2[pid])):
                net = float(np.linalg.norm(arr[k] - arr[0]))
                nrm = float(np.linalg.norm(arr[k]))
                step = 0.0 if k == 0 else float(np.linalg.norm(arr[k] - arr[k - 1]))
                row[f"{pid}_{tag}_net_l2"] = round(net, 6)
                row[f"{pid}_{tag}_state_norm"] = round(nrm, 6)
                row[f"{pid}_{tag}_step_l2"] = round(step, 6)
        per_step.append(row)

    crit = p1["criteria"]
    summary_rows: list[dict[str, Any]] = []
    for pid in prompts:
        pp = crit["per_prompt"][pid]
        cum_a1 = float(np.sum(np.linalg.norm(np.diff(a1[pid], axis=0), axis=1)))
        cum_a2 = float(np.sum(np.linalg.norm(np.diff(a2[pid], axis=0), axis=1)))
        summary_rows.append({
            "prompt_id": pid,
            "arm_key": "arm_a_sl1_local",
            "seed": 42,
            "horizon": "n30",
            "net_l2_alpha1": pp["net_l2_alpha1"],
            "net_l2_alpha2": pp["net_l2_alpha2"],
            "amplification_ratio": pp["amplification_ratio"],
            "cum_path_l2_alpha1": round(cum_a1, 4),
            "cum_path_l2_alpha2": round(cum_a2, 4),
            "final_state_norm_alpha1": round(float(np.linalg.norm(a1[pid][-1])), 4),
            "final_state_norm_alpha2": pp["final_state_l2_norm"],
            "max_state_norm_alpha2": pp["max_state_l2_norm"],
            "step_effective_rank_alpha2": pp["step_effective_rank"],
            "step_resultant_R_alpha2": pp["step_resultant_R"],
            "step_gram_min_eig_unclamped": pp["step_gram_min_eig_unclamped"],
            "cross_prompt_final_cos_alpha1": per_step[-1]["cross_prompt_cos_alpha1"],
            "cross_prompt_final_cos_alpha2": crit["cross_prompt_final_cos_alpha2"],
            "cross_prompt_final_l2_alpha1": per_step[-1]["cross_prompt_l2_alpha1"],
            "cross_prompt_final_l2_alpha2": crit["mean_pairwise_l2_final"],
            "common_net_energy_frac_alpha2": crit["common_net_energy_frac"],
            "phase2_visual_go": crit["phase2_visual_go"],
        })
    return summary_rows, per_step


def _render_figure(per_step: list[dict[str, Any]], out_svg: Path, out_png: Path) -> None:
    W, H = 1280, 560
    ps = [r["progress_p"] for r in per_step]

    # Colors
    c_dog_a2 = "#1f77b4"   # blue solid
    c_dog_a1 = "#6baed6"   # light blue dashed
    c_phx_a2 = "#d62728"   # red solid
    c_phx_a1 = "#fc9272"   # light red dashed
    c_cos_a2 = "#2ca02c"   # green solid
    c_cos_a1 = "#98df8a"   # light green dashed

    # Panels
    p1_box = (80, 125, 600, 475)    # Left: Net displacement from anchor
    p2_box = (720, 125, 1230, 475)  # Right: Cross-prompt cosine & state norm ratio

    def map_pt(box: tuple[int, int, int, int], x: float, y: float, ymin: float, ymax: float) -> tuple[float, float]:
        x0, y0, x1, y1 = box
        px = x0 + (x / 1.0) * (x1 - x0)
        py = y1 - ((y - ymin) / (ymax - ymin)) * (y1 - y0)
        return px, py

    # Build SVG
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W//2}" y="34" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="18" font-weight="bold" fill="#111111">T059-GAIN V2 (Arm A seed42 N30): Causal Local Gain alpha=2.0 vs alpha=1.0</text>',
        f'<text x="{W//2}" y="56" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#444444">64/64 CPU forwards | 6/6 gates PASS | Bounded state norm (45.3-46.8) and preserved cross-prompt separation (cos &lt;= 0.516)</text>',
    ]

    # Top horizontal legend strip (y=80)
    legend_items = [
        ("dog_grass alpha=2.0", c_dog_a2, False),
        ("dog_grass alpha=1.0", c_dog_a1, True),
        ("phoenix_monet alpha=2.0", c_phx_a2, False),
        ("phoenix_monet alpha=1.0", c_phx_a1, True),
        ("Cross-prompt cos alpha=2.0", c_cos_a2, False),
        ("Cross-prompt cos alpha=1.0", c_cos_a1, True),
    ]
    lx = 60
    for label, col, dashed in legend_items:
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        svg.append(f'<line x1="{lx}" y1="84" x2="{lx+22}" y2="84" stroke="{col}" stroke-width="3"{dash}/>')
        svg.append(f'<text x="{lx+28}" y="88" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#222222">{label}</text>')
        lx += 196 if "Cross-prompt" not in label else 210

    def draw_axes_svg(box: tuple[int, int, int, int], title: str, ylabel: str, ymin: float, ymax: float, yticks: list[float]) -> None:
        x0, y0, x1, y1 = box
        svg.append(f'<text x="{(x0+x1)//2}" y="{y0-12}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="13" font-weight="bold" fill="#111111">{title}</text>')
        svg.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="#fafafa" stroke="#cccccc" stroke-width="1"/>')
        for yt in yticks:
            _, py = map_pt(box, 0.0, yt, ymin, ymax)
            svg.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="#e5e5e5" stroke-width="1"/>')
            svg.append(f'<text x="{x0-8}" y="{py+4:.1f}" text-anchor="end" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#333333">{yt:g}</text>')
        for xt in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            px, _ = map_pt(box, xt, ymin, ymin, ymax)
            svg.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="#eeeeee" stroke-width="1"/>')
            svg.append(f'<text x="{px:.1f}" y="{y1+18}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#333333">{xt:.1f}</text>')
        svg.append(f'<text x="{(x0+x1)//2}" y="{y1+42}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#222222">Normalized progress p</text>')
        svg.append(f'<text x="{x0-48}" y="{(y0+y1)//2}" text-anchor="middle" transform="rotate(-90 {x0-48} {(y0+y1)//2})" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#222222">{ylabel}</text>')

    # Left panel: Net displacement from anchor (0..25)
    draw_axes_svg(p1_box, "A. Net Displacement from Anchor ||z(p) - z(0)||_2", "L2 displacement (native units)", 0.0, 25.0, [0, 5, 10, 15, 20, 25])
    for key, col, dashed in [
        ("dog_grass_alpha1_net_l2", c_dog_a1, True),
        ("dog_grass_alpha2_net_l2", c_dog_a2, False),
        ("phoenix_monet_alpha1_net_l2", c_phx_a1, True),
        ("phoenix_monet_alpha2_net_l2", c_phx_a2, False),
    ]:
        pts = " ".join(f"{map_pt(p1_box, r['progress_p'], r[key], 0.0, 25.0)[0]:.1f},{map_pt(p1_box, r['progress_p'], r[key], 0.0, 25.0)[1]:.1f}" for r in per_step)
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.6"{dash} points="{pts}"/>')

    # Right panel: Cross-prompt cosine (0.0..1.0) with G_CROSS_PROMPT_SEPARATION ceiling 0.85
    draw_axes_svg(p2_box, "B. Cross-Prompt Cosine cos(z_dog(p), z_phoenix(p))", "Pairwise cosine similarity", 0.0, 1.0, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    _, gy = map_pt(p2_box, 0.0, 0.85, 0.0, 1.0)
    svg.append(f'<line x1="{p2_box[0]}" y1="{gy:.1f}" x2="{p2_box[2]}" y2="{gy:.1f}" stroke="#888888" stroke-width="1.5" stroke-dasharray="4,4"/>')
    svg.append(f'<text x="{p2_box[0]+8}" y="{gy-6:.1f}" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#555555">G_CROSS_PROMPT_SEPARATION gate ceiling (0.85)</text>')
    for key, col, dashed in [
        ("cross_prompt_cos_alpha1", c_cos_a1, True),
        ("cross_prompt_cos_alpha2", c_cos_a2, False),
    ]:
        pts = " ".join(f"{map_pt(p2_box, r['progress_p'], r[key], 0.0, 1.0)[0]:.1f},{map_pt(p2_box, r['progress_p'], r[key], 0.0, 1.0)[1]:.1f}" for r in per_step)
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.8"{dash} points="{pts}"/>')

    l2_a1_end = per_step[-1]["cross_prompt_l2_alpha1"]
    l2_a2_end = per_step[-1]["cross_prompt_l2_alpha2"]
    n_dog_end = per_step[-1]["dog_grass_alpha2_state_norm"]
    n_phx_end = per_step[-1]["phoenix_monet_alpha2_state_norm"]
    # Annotation box in panel B lower right
    svg.append(f'<rect x="740" y="388" width="470" height="72" rx="4" fill="#ffffff" stroke="#dddddd"/>')
    svg.append(f'<text x="752" y="408" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#222222">Final state norms (alpha=2.0): dog_grass={n_dog_end:.2f}, phoenix_monet={n_phx_end:.2f}</text>')
    svg.append(f'<text x="752" y="426" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#222222">Final pairwise L2 (alpha=2.0): {l2_a2_end:.2f} (vs alpha=1.0: {l2_a1_end:.2f})</text>')
    svg.append(f'<text x="752" y="444" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#222222">Step eff. rank: dog=4.98, phoenix=3.89 | Resultant R: 0.507, 0.668</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg) + "\n", encoding="utf-8")

    # Render crisp PNG directly via Pillow
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        f_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        f_panel = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
        f_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    except Exception:
        f_title = f_sub = f_panel = f_small = ImageFont.load_default()

    draw.text((W // 2, 26), "T059-GAIN V2 (Arm A seed42 N30): Causal Local Gain alpha=2.0 vs alpha=1.0", fill=(17, 17, 17), font=f_title, anchor="mm")
    draw.text((W // 2, 50), "64/64 CPU forwards | 6/6 gates PASS | Bounded state norm (45.3-46.8) and preserved cross-prompt separation (cos <= 0.516)", fill=(68, 68, 68), font=f_sub, anchor="mm")

    def hex_rgb(hx: str) -> tuple[int, int, int]:
        hx = hx.lstrip("#")
        return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))

    def draw_line_styled(pts: list[tuple[float, float]], col: str, dashed: bool, width: int = 3) -> None:
        rgb = hex_rgb(col)
        for i in range(len(pts) - 1):
            if dashed and (i % 2 == 1):
                continue
            draw.line([pts[i], pts[i + 1]], fill=rgb, width=width)

    lx = 60
    for label, col, dashed in legend_items:
        rgb = hex_rgb(col)
        if dashed:
            draw.line([(lx, 84), (lx + 9, 84)], fill=rgb, width=3)
            draw.line([(lx + 13, 84), (lx + 22, 84)], fill=rgb, width=3)
        else:
            draw.line([(lx, 84), (lx + 22, 84)], fill=rgb, width=3)
        draw.text((lx + 28, 78), label, fill=(34, 34, 34), font=f_small)
        lx += 196 if "Cross-prompt" not in label else 210

    def draw_panel_png(box: tuple[int, int, int, int], title: str, ylabel: str, ymin: float, ymax: float, yticks: list[float]) -> None:
        x0, y0, x1, y1 = box
        draw.text(((x0 + x1) // 2, y0 - 16), title, fill=(17, 17, 17), font=f_panel, anchor="mm")
        draw.rectangle([x0, y0, x1, y1], fill=(250, 250, 250), outline=(204, 204, 204), width=1)
        for yt in yticks:
            _, py = map_pt(box, 0.0, yt, ymin, ymax)
            draw.line([(x0, py), (x1, py)], fill=(229, 229, 229), width=1)
            draw.text((x0 - 8, py), f"{yt:g}", fill=(51, 51, 51), font=f_small, anchor="rm")
        for xt in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            px, _ = map_pt(box, xt, ymin, ymin, ymax)
            draw.line([(px, y0), (px, y1)], fill=(238, 238, 238), width=1)
            draw.text((px, y1 + 14), f"{xt:.1f}", fill=(51, 51, 51), font=f_small, anchor="mm")
        draw.text(((x0 + x1) // 2, y1 + 36), "Normalized progress p", fill=(34, 34, 34), font=f_sub, anchor="mm")
        draw.text((x0, y0 - 34), ylabel, fill=(85, 85, 85), font=f_small)

    draw_panel_png(p1_box, "A. Net Displacement from Anchor ||z(p) - z(0)||_2", "L2 units", 0.0, 25.0, [0, 5, 10, 15, 20, 25])
    for key, col, dashed in [
        ("dog_grass_alpha1_net_l2", c_dog_a1, True),
        ("dog_grass_alpha2_net_l2", c_dog_a2, False),
        ("phoenix_monet_alpha1_net_l2", c_phx_a1, True),
        ("phoenix_monet_alpha2_net_l2", c_phx_a2, False),
    ]:
        pts = [map_pt(p1_box, r["progress_p"], r[key], 0.0, 25.0) for r in per_step]
        draw_line_styled(pts, col, dashed, width=3)

    draw_panel_png(p2_box, "B. Cross-Prompt Cosine cos(z_dog(p), z_phoenix(p))", "Cosine", 0.0, 1.0, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    _, gy = map_pt(p2_box, 0.0, 0.85, 0.0, 1.0)
    for x in range(p2_box[0], p2_box[2], 12):
        draw.line([(x, gy), (min(x + 6, p2_box[2]), gy)], fill=(136, 136, 136), width=2)
    draw.text((p2_box[0] + 8, gy - 16), "G_CROSS_PROMPT_SEPARATION gate ceiling (0.85)", fill=(85, 85, 85), font=f_small)
    for key, col, dashed in [
        ("cross_prompt_cos_alpha1", c_cos_a1, True),
        ("cross_prompt_cos_alpha2", c_cos_a2, False),
    ]:
        pts = [map_pt(p2_box, r["progress_p"], r[key], 0.0, 1.0) for r in per_step]
        draw_line_styled(pts, col, dashed, width=3)

    draw.rectangle([740, 388, 1210, 460], fill=(255, 255, 255), outline=(221, 221, 221), width=1)
    draw.text((752, 398), f"Final state norms (alpha=2.0): dog_grass={n_dog_end:.2f}, phoenix_monet={n_phx_end:.2f}", fill=(34, 34, 34), font=f_small)
    draw.text((752, 418), f"Final pairwise L2 (alpha=2.0): {l2_a2_end:.2f} (vs alpha=1.0: {l2_a1_end:.2f})", fill=(34, 34, 34), font=f_small)
    draw.text((752, 438), "Step eff. rank: dog=4.98, phoenix=3.89 | Resultant R: 0.507, 0.668", fill=(34, 34, 34), font=f_small)

    img.save(out_png, format="PNG")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t056-npz", required=True)
    ap.add_argument("--t059-npz", required=True)
    ap.add_argument("--phase1-json", required=True)
    ap.add_argument("--out-tables-dir", required=True)
    ap.add_argument("--out-figures-dir", required=True)
    args = ap.parse_args()

    tdir = Path(args.out_tables_dir)
    fdir = Path(args.out_figures_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    summary_rows, per_step = _load_data(Path(args.t056_npz), Path(args.t059_npz), Path(args.phase1_json))
    with (tdir / "t059_gain_cpu_metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with (tdir / "t059_gain_per_step_trajectory_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_step[0].keys()))
        w.writeheader()
        w.writerows(per_step)

    _render_figure(per_step, fdir / "T059-GAIN-F01.svg", fdir / "T059-GAIN-F01.png")
    print("Generated T059-GAIN-F01.{svg,png} and 2 CPU CSV tables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
