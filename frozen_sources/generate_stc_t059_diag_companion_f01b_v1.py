#!/usr/bin/env python3
"""Generate companion figure T059-DIAG-F01B (Mean Pairwise Cross-Prompt L2 Distance & Mean State L2 Norm).

Zero model calls; reads recorded `t059_diag_cross_prompt_convergence.csv` and renders portable SVG + PNG
via stdlib + Pillow (zero matplotlib dependency), plus exact source CSV and caption markdown.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ARMS: tuple[str, ...] = ("arm_a", "arm_b", "arm_c")
SEEDS: tuple[int, ...] = (17, 42, 101)
P_GRID: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
ARM_COLORS: dict[str, str] = {"arm_a": "#1f77b4", "arm_b": "#d62728", "arm_c": "#ff7f0e"}
ARM_LABELS: dict[str, str] = {
    "arm_a": "Arm A (sl1_local)",
    "arm_b": "Arm B (sl1_dir_mag)",
    "arm_c": "Arm C (T057-SAD)",
}


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def render_f01b(conv_csv: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with conv_csv.open("r", encoding="utf-8") as cf:
        all_rows = list(csv.DictReader(cf))

    n30_rows = [r for r in all_rows if r["horizon"] == "n30"]
    if len(n30_rows) != len(SEEDS) * len(ARMS) * len(P_GRID):
        raise ValueError(f"Expected 54 N30 rows in convergence CSV, got {len(n30_rows)}")

    # Save exact source CSV
    src_csv = out_dir / "T059-DIAG-F01B_source.csv"
    fieldnames = ["seed", "arm", "horizon", "progress_p", "ord", "mean_l2_dist", "mean_norm", "mean_cos"]
    with src_csv.open("w", newline="", encoding="utf-8") as sf:
        w = csv.DictWriter(sf, fieldnames=fieldnames)
        w.writeheader()
        for r in n30_rows:
            w.writerow({k: r[k] for k in fieldnames})

    width, height = 1280, 560
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    suptitle = "T059-DIAG-F01B: N30 Mean Pairwise Cross-Prompt L2 Distance & Mean State L2 Norm (5 Prompts x 3 Seeds)"
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    svg.append(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')
    draw.text((24, 14), suptitle, fill=(20, 20, 20))
    svg.append(f'<text x="24" y="26" font-family="DejaVu Sans, sans-serif" font-size="15" font-weight="bold" fill="#141414">{suptitle}</text>')

    # Clean top horizontal legend strip (zero overlap with curves)
    for li, arm in enumerate(ARMS):
        bx = 24 + li * 230
        by = 42
        col = ARM_COLORS[arm]
        draw.line([(bx, by + 5), (bx + 20, by + 5)], fill=_hex_to_rgb(col), width=3)
        draw.text((bx + 26, by), ARM_LABELS[arm], fill=(30, 30, 30))
        svg.append(f'<line x1="{bx}" y1="{by + 5}" x2="{bx + 20}" y2="{by + 5}" stroke="{col}" stroke-width="3"/>')
        svg.append(f'<text x="{bx + 26}" y="{by + 9}" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#1e1e1e">{ARM_LABELS[arm]}</text>')

    panels = [
        {
            "title": "Mean Pairwise Cross-Prompt L2 Distance (B/C Increase - Not Contraction)",
            "field": "mean_l2_dist",
            "ymin": 35.0,
            "ymax": 70.0,
            "yticks": [35.0, 45.0, 55.0, 65.0, 70.0],
            "ylabel": "Mean Pairwise L2 Distance",
        },
        {
            "title": "Mean State L2 Norm ||z(p)||_2 (Norm Growth Drives Angular Homogenization)",
            "field": "mean_norm",
            "ymin": 0.0,
            "ymax": 250.0,
            "yticks": [0.0, 50.0, 100.0, 150.0, 200.0, 250.0],
            "ylabel": "Mean State L2 Norm",
        },
    ]

    pad_x, pad_top, pad_bot = 74, 92, 64
    panel_w = (width - pad_x * 3) // 2
    panel_h = height - pad_top - pad_bot

    for pi, pinfo in enumerate(panels):
        x0 = pad_x + pi * (panel_w + pad_x)
        y0 = pad_top
        x1 = x0 + panel_w
        y1 = y0 + panel_h
        draw.rectangle([x0, y0, x1, y1], outline=(180, 180, 180), width=1)
        svg.append(f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#b4b4b4" stroke-width="1"/>')
        draw.text((x0 + 4, y0 - 20), pinfo["title"], fill=(30, 30, 30))
        svg.append(f'<text x="{x0 + 4}" y="{y0 - 8}" font-family="DejaVu Sans, sans-serif" font-size="12" font-weight="bold" fill="#1e1e1e">{pinfo["title"]}</text>')

        ymin, ymax = float(pinfo["ymin"]), float(pinfo["ymax"])

        def mx(v: float) -> float:
            return x0 + v * panel_w

        def my(v: float) -> float:
            return y1 - (v - ymin) / (ymax - ymin) * panel_h

        for gy in pinfo["yticks"]:
            py = my(gy)
            draw.line([(x0, py), (x1, py)], fill=(232, 232, 232), width=1)
            lbl = f"{gy:.0f}"
            draw.text((x0 - 38, py - 6), lbl, fill=(70, 70, 70))
            svg.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="#e8e8e8" stroke-width="1"/>')
            svg.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#464646">{lbl}</text>')

        for gx in P_GRID:
            px = mx(gx)
            draw.line([(px, y0), (px, y1)], fill=(238, 238, 238), width=1)
            lbl = f"{gx:.1f}"
            draw.text((px - 10, y1 + 8), lbl, fill=(70, 70, 70))
            svg.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="#eeeeee" stroke-width="1"/>')
            svg.append(f'<text x="{px:.1f}" y="{y1 + 18}" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#464646">{lbl}</text>')

        draw.text((x0 + panel_w // 2 - 48, y1 + 30), "Native Progress p", fill=(40, 40, 40))
        svg.append(f'<text x="{x0 + panel_w // 2}" y="{y1 + 42}" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="12" fill="#282828">Native Progress p</text>')

        fld = pinfo["field"]
        for arm in ARMS:
            col = ARM_COLORS[arm]
            rgb = _hex_to_rgb(col)
            seed_curves = []
            for s in SEEDS:
                ys = [
                    float(
                        next(
                            r[fld]
                            for r in n30_rows
                            if int(r["seed"]) == s and r["arm"] == arm and abs(float(r["progress_p"]) - pv) < 1e-3
                        )
                    )
                    for pv in P_GRID
                ]
                seed_curves.append(ys)
                pts = [(mx(xv), my(yv)) for xv, yv in zip(P_GRID, ys)]
                for i in range(len(pts) - 1):
                    draw.line([pts[i], pts[i + 1]], fill=rgb, width=1)
                pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
                svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="1" stroke-opacity="0.35" points="{pts_str}"/>')

            mean_ys = [float(v) for v in np.mean(seed_curves, axis=0)]
            pts = [(mx(xv), my(yv)) for xv, yv in zip(P_GRID, mean_ys)]
            for i in range(len(pts) - 1):
                draw.line([pts[i], pts[i + 1]], fill=rgb, width=3)
            pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
            svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="3" points="{pts_str}"/>')
            for px, py in pts:
                draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=rgb)
                svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{col}"/>')

    svg.append("</svg>")
    svg_path = out_dir / "T059-DIAG-F01B.svg"
    png_path = out_dir / "T059-DIAG-F01B.png"
    svg_path.write_text("\n".join(svg) + "\n", encoding="utf-8")
    img.save(png_path, format="PNG")

    cap_path = out_dir / "T059-DIAG-F01B_caption.md"
    cap_path.write_text(
        """# Companion Figure Caption — `T059-DIAG-F01B`

- **Figure ID:** `T059-DIAG-F01B` (additive companion to `T059-DIAG-F01`; zero ID collision with `T059-DIAG-F01..F03`).
- **Source Data:** `T059-DIAG-F01B_source.csv` (subset of `t059_diag_cross_prompt_convergence.csv`, `N30`, `5` historical prompts x `3` seeds `17, 42, 101`, `10` pairwise prompt pairs per seed).
- **Generator:** `generate_stc_t059_diag_companion_f01b_v1.py` (`0` model calls).
- **Panels & Units:**
  - Left: Mean pairwise Euclidean L2 distance between prompt states (`||z_i(p) - z_j(p)||_2`, native 1280-D proxy latent units). Initial `p = 0.0` mean distance is `47.269365` for all arms. At `p = 1.0`, `Arm A` remains near `46.55..47.32`, whereas `Arm B` **increases** to `53.12..63.21` and `Arm C` **increases** to `48.68..51.35`.
  - Right: Mean state L2 norm (`||z(p)||_2`, native units). Initial `p = 0.0` norm is `42.75`. At `p = 1.0`, `Arm A` stays bounded (`42.41..43.11`), while `Arm B` grows to `192.27..225.23` and `Arm C` to `116.44..133.02`.
- **Binding Interpretation:** High cross-prompt state cosine in `Arm B` (`0.967..0.976`) and `Arm C` (`0.911..0.933`) reflects **angular homogenization driven by norm growth plus common-mode displacement**, NOT Euclidean state contraction or a fixed-point attractor. Bounded to observed conditions (`3` seeds, `5` prompts, proxy CLIP/unCLIP space).
""",
        encoding="utf-8",
    )
    return {"status": "OK", "rows": len(n30_rows), "svg": svg_path.name, "png": png_path.name}


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate T059-DIAG-F01B companion figure")
    ap.add_argument("--convergence-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    res = render_f01b(Path(args.convergence_csv), Path(args.out_dir))
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
