#!/usr/bin/env python3
"""STC-T059-DIAG — Offline Existing-Array Diagnostics (0 Checkpoint Inference, 0 GPU/K22 Calls).

Analyzes existing immutable A/B/C trajectory arrays, D1 operator vectors, and frozen prior/text embeddings:
1. Cross-prompt state convergence (3 seeds x 3 arms x 5 prompts x N5/N15/N30 + cross-seed convergence).
2. Common displacement energy decomposition (prompt-shared vs prompt-specific variance on trajectories & D1).
3. Directional degeneration (FP64 Gram spectrum without silent clamping, effective rank, R, coordinate concentration).
4. Text-conditioning integrity (finiteness, per-position token norm & cross-prompt cosine across pos 0..76).
5. Reproducible publication figures T059-DIAG-F01..F03 (SVG + PNG).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
import numpy as np

PROMPTS: tuple[str, ...] = (
    "battement_frappe",
    "colossal_dragon",
    "dog_grass",
    "green_suit",
    "phoenix_monet",
)
SEEDS: tuple[int, ...] = (17, 42, 101)
ARMS: tuple[str, ...] = ("arm_a", "arm_b", "arm_c")
HORIZONS: tuple[tuple[str, int], ...] = (("n5", 5), ("n15", 15), ("n30", 30))
D1_CONTEXTS: tuple[str, ...] = ("C0", "C1", "C2", "C3")
D1_STEPS: tuple[str, ...] = ("hL", "hS")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unit_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return x / safe, norms.squeeze(-1)


def pairwise_cosine_stats(mat: np.ndarray) -> dict[str, Any]:
    """Compute pairwise cosine similarity and normalized Euclidean distance across rows of [M, D]."""
    u, norms = unit_rows(mat)
    m = u.shape[0]
    cos_mat = np.clip(u @ u.T, -1.0, 1.0)
    iu = np.triu_indices(m, k=1)
    vals = cos_mat[iu]
    # Pairwise L2 distances
    diffs = mat[:, None, :].astype(np.float64) - mat[None, :, :].astype(np.float64)
    dists = np.linalg.norm(diffs, axis=-1)[iu]
    # Specific dog_grass (idx 2) vs phoenix_monet (idx 4)
    dog_phx = float(cos_mat[2, 4]) if m == 5 else float("nan")
    return {
        "mean_cos": float(np.mean(vals)),
        "min_cos": float(np.min(vals)),
        "max_cos": float(np.max(vals)),
        "dog_vs_phoenix_cos": dog_phx,
        "mean_l2_dist": float(np.mean(dists)),
        "mean_norm": float(np.mean(norms)),
    }


def common_energy_decomp(mat: np.ndarray) -> dict[str, float]:
    """Decompose [M, D] displacements into cross-prompt mean vs prompt-specific residual."""
    x = np.asarray(mat, dtype=np.float64)
    mean_v = np.mean(x, axis=0)
    total_e = float(np.mean(np.sum(x * x, axis=-1)))
    common_e = float(np.sum(mean_v * mean_v))
    spec_e = float(np.mean(np.sum((x - mean_v[None, :]) ** 2, axis=-1)))
    frac = common_e / total_e if total_e > 1e-18 else 0.0
    return {
        "total_mean_sq_norm": total_e,
        "common_sq_norm": common_e,
        "specific_mean_sq_norm": spec_e,
        "common_energy_frac": frac,
        "specific_energy_frac": 1.0 - frac,
    }


def directional_stats_fp64(mat: np.ndarray) -> dict[str, Any]:
    """FP64 Gram spectrum (unclamped min_eig), effective rank, resultant R, and coordinate concentration."""
    u, norms = unit_rows(mat)
    m = u.shape[0]
    gram = (u @ u.T) / float(m)
    eigs = np.linalg.eigvalsh(gram)
    min_eig = float(np.min(eigs))
    pos = eigs[eigs > 1e-15]
    p = pos / float(np.sum(pos)) if pos.size > 0 else np.array([1.0], dtype=np.float64)
    eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    top1_var = float(np.max(eigs) / max(float(np.sum(pos)), 1e-15))
    mean_u = np.mean(u, axis=0)
    resultant_r = float(np.linalg.norm(mean_u))

    # Coordinate energy concentration on mean displacement vector
    mean_raw = np.mean(np.asarray(mat, dtype=np.float64), axis=0)
    raw_e = float(np.sum(mean_raw * mean_raw))
    if raw_e > 1e-18:
        sq = mean_raw * mean_raw
        order = np.argsort(sq)[::-1]
        top1_idx = int(order[0])
        top1_sign = "+" if mean_raw[top1_idx] >= 0 else "-"
        top1_share = float(sq[top1_idx] / raw_e)
        top5_share = float(np.sum(sq[order[:5]]) / raw_e)
    else:
        top1_idx, top1_sign, top1_share, top5_share = -1, "+", 0.0, 0.0

    return {
        "n_vectors": int(m),
        "gram_min_eig_unclamped": min_eig,
        "effective_rank": eff_rank,
        "top1_gram_var_share": top1_var,
        "resultant_R": resultant_r,
        "top1_coord_idx": top1_idx,
        "top1_coord_sign": top1_sign,
        "top1_coord_energy_share": top1_share,
        "top5_coord_energy_share": top5_share,
        "mean_vec_norm": float(np.mean(norms)),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="STC-T059-DIAG Offline Existing-Array Analysis")
    ap.add_argument("--t056-s42-npz", required=True)
    ap.add_argument("--t056-s17-101-npz", required=True)
    ap.add_argument("--t057-arm-c-npz", required=True)
    ap.add_argument("--t056-d1-npz", required=True)
    ap.add_argument("--t057-d1-npz", required=True)
    ap.add_argument("--t055b-prior-npz", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    input_paths = {
        "t056_s42_npz": Path(args.t056_s42_npz),
        "t056_s17_101_npz": Path(args.t056_s17_101_npz),
        "t057_arm_c_npz": Path(args.t057_arm_c_npz),
        "t056_d1_npz": Path(args.t056_d1_npz),
        "t057_d1_npz": Path(args.t057_d1_npz),
        "t055b_prior_npz": Path(args.t055b_prior_npz),
    }
    input_hashes = {k: sha256_file(p) for k, p in input_paths.items()}

    z_s42 = np.load(input_paths["t056_s42_npz"], allow_pickle=False)
    z_17_101 = np.load(input_paths["t056_s17_101_npz"], allow_pickle=False)
    z_c = np.load(input_paths["t057_arm_c_npz"], allow_pickle=False)
    z_d1_ab = np.load(input_paths["t056_d1_npz"], allow_pickle=False)
    z_d1_c = np.load(input_paths["t057_d1_npz"], allow_pickle=False)
    z_prior = np.load(input_paths["t055b_prior_npz"], allow_pickle=False)

    def load_traj(seed: int, arm: str, prompt: str, hz: str) -> np.ndarray:
        if arm == "arm_c":
            arr = z_c[f"traj_s{seed}_{prompt}_arm_c_internal_{hz}"]
        elif seed == 42:
            arr = z_s42[f"traj_{prompt}_{arm}_internal_{hz}"]
        else:
            arr = z_17_101[f"traj_s{seed}_{prompt}_{arm}_internal_{hz}"]
        arr64 = np.asarray(arr, dtype=np.float64)
        if not bool(np.all(np.isfinite(arr64))):
            raise ValueError(f"Non-finite trajectory: s{seed} {arm} {prompt} {hz}")
        return arr64

    # 1. Cross-prompt state convergence & common displacement energy on trajectories
    conv_rows: list[dict[str, Any]] = []
    n30_curve_rows: list[dict[str, Any]] = []
    energy_rows: list[dict[str, Any]] = []
    degen_rows: list[dict[str, Any]] = []

    final_mean_vecs: dict[tuple[str, str, int], np.ndarray] = {}

    for seed in SEEDS:
        for arm in ARMS:
            for hz, n_steps in HORIZONS:
                trajs = np.stack([load_traj(seed, arm, p, hz) for p in PROMPTS], axis=0)  # [5, N+1, 1280]
                z0 = trajs[:, 0, :]  # [5, 1280]
                step_ords = [0, n_steps // 5, 2 * n_steps // 5, 3 * n_steps // 5, 4 * n_steps // 5, n_steps]

                for p_idx, ord_k in enumerate(step_ords):
                    p_val = round(float(ord_k) / float(n_steps), 4)
                    states = trajs[:, ord_k, :]
                    cstats = pairwise_cosine_stats(states)
                    conv_rows.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "horizon": hz,
                            "progress_p": p_val,
                            "ord": ord_k,
                            **{k: round(v, 6) for k, v in cstats.items()},
                        }
                    )

                if hz == "n30":
                    for ord_k in range(0, 31):
                        states = trajs[:, ord_k, :]
                        cstats = pairwise_cosine_stats(states)
                        n30_curve_rows.append(
                            {
                                "seed": seed,
                                "arm": arm,
                                "ord": ord_k,
                                "progress_p": round(ord_k / 30.0, 6),
                                **{k: round(v, 6) for k, v in cstats.items()},
                            }
                        )

                # Net displacement [5, 1280] and pooled step increments [5*N, 1280]
                net_disp = trajs[:, -1, :] - z0
                step_incs = np.diff(trajs, axis=1)  # [5, N, 1280]
                pooled_steps = step_incs.reshape(-1, 1280)
                final_mean_vecs[(arm, hz, seed)] = np.mean(net_disp, axis=0)

                ed_net = common_energy_decomp(net_disp)
                # Step-wise common energy averaged over k=1..N
                step_efracs = [common_energy_decomp(step_incs[:, k, :])["common_energy_frac"] for k in range(n_steps)]
                energy_rows.append(
                    {
                        "source": "trajectory",
                        "seed": seed,
                        "arm": arm,
                        "regime": hz,
                        "net_common_energy_frac": round(ed_net["common_energy_frac"], 6),
                        "net_specific_energy_frac": round(ed_net["specific_energy_frac"], 6),
                        "net_total_mean_sq_norm": round(ed_net["total_mean_sq_norm"], 4),
                        "step_mean_common_energy_frac": round(float(np.mean(step_efracs)), 6),
                        "step_max_common_energy_frac": round(float(np.max(step_efracs)), 6),
                    }
                )

                d_net = directional_stats_fp64(net_disp)
                d_step = directional_stats_fp64(pooled_steps)
                # Straightness per prompt: ||z_N - z_0|| / sum ||dz_k||
                net_l2 = np.linalg.norm(net_disp, axis=-1)
                path_l2 = np.sum(np.linalg.norm(step_incs, axis=-1), axis=-1)
                straightness = float(np.mean(net_l2 / np.maximum(path_l2, 1e-12)))
                degen_rows.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "horizon": hz,
                        "mean_net_l2": round(float(np.mean(net_l2)), 4),
                        "mean_path_l2": round(float(np.mean(path_l2)), 4),
                        "mean_straightness": round(straightness, 6),
                        "net_gram_min_eig": round(d_net["gram_min_eig_unclamped"], 10),
                        "net_effective_rank": round(d_net["effective_rank"], 6),
                        "net_top1_var_share": round(d_net["top1_gram_var_share"], 6),
                        "net_resultant_R": round(d_net["resultant_R"], 6),
                        "step_gram_min_eig": round(d_step["gram_min_eig_unclamped"], 10),
                        "step_effective_rank": round(d_step["effective_rank"], 6),
                        "step_resultant_R": round(d_step["resultant_R"], 6),
                        "dominant_coord": f"{d_net['top1_coord_sign']}{d_net['top1_coord_idx']}",
                        "top1_coord_energy_share": round(d_net["top1_coord_energy_share"], 6),
                        "top5_coord_energy_share": round(d_net["top5_coord_energy_share"], 6),
                    }
                )

    # Cross-seed alignment of mean N30 displacement (do s17, s42, s101 collapse to the same or different poles?)
    cross_seed_rows: list[dict[str, Any]] = []
    for arm in ARMS:
        for hz, _ in HORIZONS:
            vecs = np.stack([final_mean_vecs[(arm, hz, s)] for s in SEEDS], axis=0)
            u, _ = unit_rows(vecs)
            cm = np.clip(u @ u.T, -1.0, 1.0)
            cross_seed_rows.append(
                {
                    "arm": arm,
                    "horizon": hz,
                    "cos_s17_s42": round(float(cm[0, 1]), 6),
                    "cos_s17_s101": round(float(cm[0, 2]), 6),
                    "cos_s42_s101": round(float(cm[1, 2]), 6),
                    "mean_abs_cross_seed_cos": round(float(np.mean(np.abs([cm[0, 1], cm[0, 2], cm[1, 2]]))), 6),
                }
            )

    # 2. D1 common displacement energy & effective rank (C0..C3 x hL/hS)
    d1_energy_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        for arm in ARMS:
            for ctx in D1_CONTEXTS:
                for htag in D1_STEPS:
                    vecs = []
                    for p in PROMPTS:
                        if arm == "arm_c":
                            k = f"delta_s{seed}_{p}_C_native_C_{ctx}_{htag}"
                            vecs.append(np.asarray(z_d1_c[k], dtype=np.float64))
                        else:
                            k = f"delta_s{seed}_{p}_{arm}_{ctx}_{htag}"
                            vecs.append(np.asarray(z_d1_ab[k], dtype=np.float64))
                    mat = np.stack(vecs, axis=0)
                    ed = common_energy_decomp(mat)
                    ds = directional_stats_fp64(mat)
                    d1_energy_rows.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "context": ctx,
                            "step_tag": htag,
                            "common_energy_frac": round(ed["common_energy_frac"], 6),
                            "effective_rank": round(ds["effective_rank"], 6),
                            "resultant_R": round(ds["resultant_R"], 6),
                            "gram_min_eig": round(ds["gram_min_eig_unclamped"], 10),
                            "dominant_coord": f"{ds['top1_coord_sign']}{ds['top1_coord_idx']}",
                            "top1_coord_energy_share": round(ds["top1_coord_energy_share"], 6),
                        }
                    )

    # 3. Text-conditioning integrity audit (t055b_prior_embeds.npz + source audit)
    all_prior_finite = all(bool(np.all(np.isfinite(z_prior[k]))) for k in z_prior.files)
    unclip_mat = np.stack([np.asarray(z_prior[f"unclip_emb_{p}"], dtype=np.float64).reshape(-1) for p in PROMPTS], axis=0)
    text_emb_mat = np.stack([np.asarray(z_prior[f"text_emb_{p}"], dtype=np.float64).reshape(-1) for p in PROMPTS], axis=0)
    text_hid_mat = np.stack([np.asarray(z_prior[f"text_hidden_{p}"], dtype=np.float64)[0] for p in PROMPTS], axis=0)  # [5, 77, 1280]

    pos_mean_norm = []
    pos_mean_cos = []
    for pos in range(77):
        sl = text_hid_mat[:, pos, :]  # [5, 1280]
        cs = pairwise_cosine_stats(sl)
        pos_mean_norm.append(round(cs["mean_norm"], 4))
        pos_mean_cos.append(round(cs["mean_cos"], 6))

    text_audit = {
        "schema": "stage-a-t059-diag-text-conditioning-audit-v1",
        "all_16_prior_arrays_finite": all_prior_finite,
        "unclip_emb_cross_prompt": {k: round(v, 6) for k, v in pairwise_cosine_stats(unclip_mat).items()},
        "text_emb_cross_prompt": {k: round(v, 6) for k, v in pairwise_cosine_stats(text_emb_mat).items()},
        "text_hidden_pos0_to_15_mean_cos": round(float(np.mean(pos_mean_cos[:16])), 6),
        "text_hidden_pos16_to_76_mean_cos": round(float(np.mean(pos_mean_cos[16:])), 6),
        "text_hidden_pos0_to_15_mean_norm": round(float(np.mean(pos_mean_norm[:16])), 4),
        "text_hidden_pos16_to_76_mean_norm": round(float(np.mean(pos_mean_norm[16:])), 4),
        "per_position_mean_norm": pos_mean_norm,
        "per_position_mean_cross_prompt_cos": pos_mean_cos,
        "source_audit_findings": {
            "t053_training_text_valid_mask": "torch.ones((1, 77), dtype=torch.bool) — all 77 CLIP positions unmasked including EOS/padding tail.",
            "t055b_t056_t057_eval_text_valid_mask": "All-ones [1, 77] mask matching T053 training (consistent train/eval mask, but 61/77 tail tokens are high-similarity padding positions).",
            "static_text_during_recursion": "Standard V3c rollout keeps text_hidden_states static across all k=1..N steps (GeoFeedback rotation excluded from T056/T057/T058).",
            "semantic_cross_attention_query": "semantic_query = semantic_query_norm(current_h + step); when current_h drifts along a rank-1 pole in Arm B/C, attention collapses regardless of static text.",
        },
    }

    # Save tables
    write_csv(tab_dir / "t059_diag_cross_prompt_convergence.csv", conv_rows)
    write_csv(tab_dir / "t059_diag_n30_convergence_curve.csv", n30_curve_rows)
    write_csv(tab_dir / "t059_diag_common_displacement_energy.csv", energy_rows)
    write_csv(tab_dir / "t059_diag_directional_degeneration.csv", degen_rows)
    write_csv(tab_dir / "t059_diag_cross_seed_alignment.csv", cross_seed_rows)
    write_csv(tab_dir / "t059_diag_d1_common_energy.csv", d1_energy_rows)

    summary_json = {
        "schema": "stage-a-t059-diag-summary-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_forwards_executed": 0,
        "gpu_calls_executed": 0,
        "input_sha256s": input_hashes,
        "cross_seed_alignment": cross_seed_rows,
        "text_conditioning_audit": text_audit,
        "key_n30_p1_summary": [
            r for r in conv_rows if r["horizon"] == "n30" and r["progress_p"] == 1.0
        ],
        "key_n30_energy_summary": [
            r for r in energy_rows if r["regime"] == "n30"
        ],
        "key_n30_degen_summary": [
            r for r in degen_rows if r["horizon"] == "n30"
        ],
    }
    (tab_dir / "t059_diag_summary.json").write_text(json.dumps(summary_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (tab_dir / "t059_diag_text_conditioning_audit.json").write_text(json.dumps(text_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 4. Generate 3 publication-quality figures (SVG + PNG) using stdlib SVG + Pillow (zero matplotlib dependency)
    arm_colors = {"arm_a": "#1f77b4", "arm_b": "#d62728", "arm_c": "#ff7f0e"}
    arm_labels = {"arm_a": "Arm A (sl1_local)", "arm_b": "Arm B (sl1_dir_mag)", "arm_c": "Arm C (T057-SAD)"}

    def _hex_to_rgb(h: str) -> tuple[int, int, int]:
        h = h.lstrip("#")
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    def _render_line_panels(
        out_base: Path,
        suptitle: str,
        panels: list[dict[str, Any]],
        width: int = 1280,
        height: int = 560,
    ) -> None:
        img = Image.new("RGB", (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
        svg.append(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')
        draw.text((24, 16), suptitle, fill=(20, 20, 20))
        svg.append(f'<text x="24" y="28" font-family="DejaVu Sans, sans-serif" font-size="16" font-weight="bold" fill="#141414">{suptitle}</text>')

        n_p = len(panels)
        pad_x, pad_top, pad_bot = 70, 68, 66
        panel_w = (width - pad_x * (n_p + 1)) // n_p
        panel_h = height - pad_top - pad_bot

        for pi, pinfo in enumerate(panels):
            x0 = pad_x + pi * (panel_w + pad_x)
            y0 = pad_top
            x1 = x0 + panel_w
            y1 = y0 + panel_h
            draw.rectangle([x0, y0, x1, y1], outline=(180, 180, 180), width=1)
            svg.append(f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#b4b4b4" stroke-width="1"/>')
            draw.text((x0 + 6, y0 - 20), pinfo["title"], fill=(30, 30, 30))
            svg.append(f'<text x="{x0 + 6}" y="{y0 - 8}" font-family="DejaVu Sans, sans-serif" font-size="13" font-weight="bold" fill="#1e1e1e">{pinfo["title"]}</text>')

            xmin, xmax = float(pinfo["xmin"]), float(pinfo["xmax"])
            ymin, ymax = float(pinfo["ymin"]), float(pinfo["ymax"])

            def mx(v: float) -> float:
                return x0 + (v - xmin) / max(xmax - xmin, 1e-9) * panel_w

            def my(v: float) -> float:
                return y1 - (v - ymin) / max(ymax - ymin, 1e-9) * panel_h

            for gy in pinfo["yticks"]:
                py = my(gy)
                draw.line([(x0, py), (x1, py)], fill=(232, 232, 232), width=1)
                draw.text((x0 - 44, py - 6), f"{gy:.2f}" if ymax <= 1.5 else f"{gy:.1f}", fill=(70, 70, 70))
                svg.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="#e8e8e8" stroke-width="1"/>')
                lbl = f"{gy:.2f}" if ymax <= 1.5 else f"{gy:.1f}"
                svg.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#464646">{lbl}</text>')

            for gx in pinfo["xticks"]:
                px = mx(gx)
                draw.line([(px, y0), (px, y1)], fill=(238, 238, 238), width=1)
                lbl = f"{gx:.1f}" if xmax <= 1.5 else f"{int(gx)}"
                draw.text((px - 10, y1 + 8), lbl, fill=(70, 70, 70))
                svg.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="#eeeeee" stroke-width="1"/>')
                svg.append(f'<text x="{px:.1f}" y="{y1 + 18}" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#464646">{lbl}</text>')

            draw.text((x0 + panel_w // 2 - 55, y1 + 30), pinfo["xlabel"], fill=(40, 40, 40))
            svg.append(f'<text x="{x0 + panel_w // 2}" y="{y1 + 42}" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="12" fill="#282828">{pinfo["xlabel"]}</text>')

            for vline in pinfo.get("vlines", []):
                vx = mx(vline)
                draw.line([(vx, y0), (vx, y1)], fill=(214, 39, 40), width=2)
                svg.append(f'<line x1="{vx:.1f}" y1="{y0}" x2="{vx:.1f}" y2="{y1}" stroke="#d62728" stroke-width="1.5" stroke-dasharray="6,4"/>')

            for series in pinfo["series"]:
                col = series["color"]
                rgb = _hex_to_rgb(col)
                pts = [(mx(xv), my(yv)) for xv, yv in zip(series["xs"], series["ys"])]
                w = int(series.get("width", 2))
                for i in range(len(pts) - 1):
                    draw.line([pts[i], pts[i + 1]], fill=rgb, width=w)
                pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
                op = float(series.get("alpha", 1.0))
                svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="{w}" stroke-opacity="{op:.2f}" points="{pts_str}"/>')
                if series.get("markers"):
                    for px, py in pts:
                        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=rgb)
                        svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{col}"/>')

            # Legend box top-left or bottom-right
            leg_items = [s for s in pinfo["series"] if s.get("label")]
            if leg_items:
                lx = x1 - 210 if pinfo.get("legend_loc", "br") == "br" else x0 + 12
                ly = y1 - 16 - 20 * len(leg_items) if pinfo.get("legend_loc", "br") == "br" else y0 + 10
                draw.rectangle([lx - 6, ly - 4, lx + 200, ly + 20 * len(leg_items) + 4], fill=(252, 252, 252), outline=(200, 200, 200))
                svg.append(f'<rect x="{lx - 6}" y="{ly - 4}" width="206" height="{20 * len(leg_items) + 8}" fill="#fcfcfc" stroke="#c8c8c8" stroke-width="1"/>')
                for li, s in enumerate(leg_items):
                    yy = ly + li * 20 + 6
                    draw.line([(lx, yy), (lx + 18, yy)], fill=_hex_to_rgb(s["color"]), width=3)
                    draw.text((lx + 24, yy - 6), s["label"], fill=(30, 30, 30))
                    svg.append(f'<line x1="{lx}" y1="{yy}" x2="{lx + 18}" y2="{yy}" stroke="{s["color"]}" stroke-width="3"/>')
                    svg.append(f'<text x="{lx + 24}" y="{yy + 4}" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#1e1e1e">{s["label"]}</text>')

        svg.append("</svg>")
        out_base.with_suffix(".svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
        img.save(out_base.with_suffix(".png"), format="PNG")

    def _render_bar_panels(
        out_base: Path,
        suptitle: str,
        panels: list[dict[str, Any]],
        width: int = 1280,
        height: int = 540,
    ) -> None:
        img = Image.new("RGB", (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
        svg.append(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')
        draw.text((24, 16), suptitle, fill=(20, 20, 20))
        svg.append(f'<text x="24" y="28" font-family="DejaVu Sans, sans-serif" font-size="16" font-weight="bold" fill="#141414">{suptitle}</text>')

        pad_x, pad_top, pad_bot = 70, 96, 66
        panel_w = (width - pad_x * 3) // 2
        panel_h = height - pad_top - pad_bot

        # Clean horizontal legend strip above panels (zero bar overlap)
        lx0 = 24
        ly0 = 42
        for li, bs in enumerate(panels[0]["bars"]):
            bx = lx0 + li * 220
            draw.rectangle([bx, ly0, bx + 14, ly0 + 10], fill=_hex_to_rgb(bs["color"]))
            draw.text((bx + 20, ly0 - 1), bs["label"], fill=(30, 30, 30))
            svg.append(f'<rect x="{bx}" y="{ly0}" width="14" height="10" fill="{bs["color"]}"/>')
            svg.append(f'<text x="{bx + 20}" y="{ly0 + 9}" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#1e1e1e">{bs["label"]}</text>')

        for pi, pinfo in enumerate(panels):
            x0 = pad_x + pi * (panel_w + pad_x)
            y0 = pad_top
            x1 = x0 + panel_w
            y1 = y0 + panel_h
            draw.rectangle([x0, y0, x1, y1], outline=(180, 180, 180), width=1)
            svg.append(f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#b4b4b4" stroke-width="1"/>')
            draw.text((x0 + 6, y0 - 20), pinfo["title"], fill=(30, 30, 30))
            svg.append(f'<text x="{x0 + 6}" y="{y0 - 8}" font-family="DejaVu Sans, sans-serif" font-size="13" font-weight="bold" fill="#1e1e1e">{pinfo["title"]}</text>')

            ymax = float(pinfo["ymax"])

            def my(v: float) -> float:
                return y1 - (v / max(ymax, 1e-9)) * panel_h

            for gy in pinfo["yticks"]:
                py = my(gy)
                draw.line([(x0, py), (x1, py)], fill=(232, 232, 232), width=1)
                lbl = f"{gy:.2f}" if ymax <= 1.5 else f"{gy:.1f}"
                draw.text((x0 - 44, py - 6), lbl, fill=(70, 70, 70))
                svg.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="#e8e8e8" stroke-width="1"/>')
                svg.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#464646">{lbl}</text>')

            groups = pinfo["groups"]
            n_g = len(groups)
            grp_w = panel_w / n_g
            bar_w = grp_w * 0.22
            for gi, gname in enumerate(groups):
                cx = x0 + (gi + 0.5) * grp_w
                draw.text((cx - 12, y1 + 10), gname, fill=(40, 40, 40))
                svg.append(f'<text x="{cx:.1f}" y="{y1 + 20}" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="12" fill="#282828">{gname}</text>')
                for bi, bseries in enumerate(pinfo["bars"]):
                    val = float(bseries["vals"][gi])
                    bx0 = cx + (bi - 1) * (bar_w + 4) - bar_w / 2
                    bx1 = bx0 + bar_w
                    by0 = my(val)
                    col = bseries["color"]
                    draw.rectangle([bx0, by0, bx1, y1], fill=_hex_to_rgb(col))
                    svg.append(f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bar_w:.1f}" height="{y1 - by0:.1f}" fill="{col}"/>')
                    vtxt = f"{val:.2f}"
                    draw.text((bx0 + 2, max(y0 + 2, by0 - 14)), vtxt, fill=(30, 30, 30))
                    svg.append(f'<text x="{(bx0 + bx1) / 2:.1f}" y="{max(y0 + 12, by0 - 4):.1f}" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="10" fill="#1e1e1e">{vtxt}</text>')

            if pinfo.get("hline") is not None:
                hy = my(float(pinfo["hline"]))
                draw.line([(x0, hy), (x1, hy)], fill=(40, 40, 40), width=2)
                svg.append(f'<line x1="{x0}" y1="{hy:.1f}" x2="{x1}" y2="{hy:.1f}" stroke="#282828" stroke-width="1.5" stroke-dasharray="6,4"/>')

        svg.append("</svg>")
        out_base.with_suffix(".svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
        img.save(out_base.with_suffix(".png"), format="PNG")

    # Figure 1: Cross-prompt state cosine convergence over progress p in [0, 1] (N5 vs N30 across 3 seeds)
    p_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    f1_panels = []
    for hz, title in (("n5", "Horizon N5 (dt = 1/5)"), ("n30", "Horizon N30 (dt = 1/30)")):
        series = []
        for arm in ARMS:
            seed_curves = []
            for s in SEEDS:
                vals = [
                    next(r["mean_cos"] for r in conv_rows if r["seed"] == s and r["arm"] == arm and r["horizon"] == hz and abs(r["progress_p"] - pv) < 1e-3)
                    for pv in p_grid
                ]
                seed_curves.append(vals)
                series.append({"xs": p_grid, "ys": vals, "color": arm_colors[arm], "width": 1, "alpha": 0.35})
            mean_c = [float(x) for x in np.mean(seed_curves, axis=0)]
            series.append({"xs": p_grid, "ys": mean_c, "color": arm_colors[arm], "width": 3, "markers": True, "label": arm_labels[arm]})
        f1_panels.append(
            {
                "title": title,
                "xmin": 0.0,
                "xmax": 1.0,
                "ymin": 0.0,
                "ymax": 1.05,
                "xticks": p_grid,
                "yticks": [0.0, 0.25, 0.50, 0.75, 1.00],
                "xlabel": "Native Progress p",
                "series": series,
                "legend_loc": "br",
            }
        )
    _render_line_panels(
        fig_dir / "T059-DIAG-F01",
        "T059-DIAG-F01: Cross-Prompt State Cosine Convergence (5 Prompts x 3 Seeds, Offline Arrays)",
        f1_panels,
    )

    # Figure 2: Common displacement energy fraction & Net Gram Effective Rank (N5/N15/N30)
    f2_bars_e = []
    f2_bars_r = []
    for arm in ARMS:
        e_means = [float(np.mean([r["net_common_energy_frac"] for r in energy_rows if r["arm"] == arm and r["regime"] == hz])) for hz, _ in HORIZONS]
        r_means = [float(np.mean([r["net_effective_rank"] for r in degen_rows if r["arm"] == arm and r["horizon"] == hz])) for hz, _ in HORIZONS]
        f2_bars_e.append({"label": arm_labels[arm], "color": arm_colors[arm], "vals": e_means})
        f2_bars_r.append({"label": arm_labels[arm], "color": arm_colors[arm], "vals": r_means})
    _render_bar_panels(
        fig_dir / "T059-DIAG-F02",
        "T059-DIAG-F02: Common Displacement Energy Fraction & Gram Effective Rank (3-Seed Mean)",
        [
            {"title": "Prompt-Shared Displacement Energy E_common", "ymax": 1.10, "yticks": [0.0, 0.25, 0.50, 0.75, 1.00], "groups": ["N5", "N15", "N30"], "bars": f2_bars_e},
            {"title": "Net Displacement Gram Effective Rank (max 5.0)", "ymax": 5.2, "yticks": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "groups": ["N5", "N15", "N30"], "bars": f2_bars_r, "hline": 2.0},
        ],
    )

    # Figure 3: Text-conditioning token-position norm & cross-prompt cosine across pos 0..76
    pos_x = list(range(77))
    _render_line_panels(
        fig_dir / "T059-DIAG-F03",
        "T059-DIAG-F03: Text-Conditioning Integrity & Padding-Tail Dominance (All-Ones Mask, Pos 0..76)",
        [
            {
                "title": "Mean Cross-Prompt Cosine by Token Pos (5 Prompts)",
                "xmin": 0.0,
                "xmax": 76.0,
                "ymin": 0.0,
                "ymax": 1.05,
                "xticks": [0, 15, 29, 45, 60, 76],
                "yticks": [0.0, 0.25, 0.50, 0.75, 1.00],
                "xlabel": "CLIP Token Position (0..76; red = EOS/pad plateau pos 29..76)",
                "vlines": [28.5],
                "series": [{"xs": pos_x, "ys": pos_mean_cos, "color": "#2ca02c", "width": 2, "label": "Mean Cross-Prompt Cosine"}],
                "legend_loc": "br",
            },
            {
                "title": "Mean Token L2 Norm by Token Pos (5 Prompts)",
                "xmin": 0.0,
                "xmax": 76.0,
                "ymin": 0.0,
                "ymax": max(pos_mean_norm) * 1.15,
                "xticks": [0, 15, 29, 45, 60, 76],
                "yticks": [0.0, 15.0, 30.0, 45.0, 60.0],
                "xlabel": "CLIP Token Position (0..76; red = EOS/pad plateau pos 29..76)",
                "vlines": [28.5],
                "series": [{"xs": pos_x, "ys": pos_mean_norm, "color": "#1f77b4", "width": 2, "label": "Mean Token L2 Norm"}],
                "legend_loc": "br",
            },
        ],
    )

    print(
        json.dumps(
            {
                "status": "OK",
                "checkpoint_forwards_executed": 0,
                "gpu_calls_executed": 0,
                "conv_rows": len(conv_rows),
                "energy_rows": len(energy_rows),
                "degen_rows": len(degen_rows),
                "d1_energy_rows": len(d1_energy_rows),
                "text_pos0_15_cos": text_audit["text_hidden_pos0_to_15_mean_cos"],
                "text_pos16_76_cos": text_audit["text_hidden_pos16_to_76_mean_cos"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
