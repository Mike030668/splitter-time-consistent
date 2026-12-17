#!/usr/bin/env python3
"""Offline analysis & figure generation for STC-T060-B1 (0 model forwards)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_t060_b1_core_v1 import (
    MAX_STATIC_FALSE_MOTION_EXCESS,
    MEANINGFUL_SL1_MARGIN,
    PRIMARY_HORIZON_TAG,
    atomic_write_json,
    cross_clip_e_common_and_rank,
    evaluate_prediction_vs_gt,
    paired_group_bootstrap,
    step_gram_entropy_rank_and_r,
    utc_now_iso,
)


def main() -> int:
    import os
    tasks_root = Path(os.environ.get("STC_TASKS_ROOT", "tasks"))
    b1_dir = tasks_root / "T060_B1_LIVE_RUN"
    full_eval = json.loads((b1_dir / "receipts/t060_b1_full_eval_v1.json").read_text(encoding="utf-8"))
    summary = json.loads((b1_dir / "receipts/t060_b1_eval_summary_v1.json").read_text(encoding="utf-8"))
    curves = json.loads((b1_dir / "receipts/t060_b1_train_curves_v1.json").read_text(encoding="utf-8"))
    prov = json.loads((tasks_root / "T060_READINESS/receipts/t060_b1_frozen_cohort_and_provenance_v1.json").read_text(encoding="utf-8"))
    trajs = np.load(b1_dir / "arrays/t060_b1_probe40_trajs_v1.npz", allow_pickle=False)

    probe_sids: list[str] = full_eval["probe_sids"]
    probe_meta: dict[str, dict[str, str]] = full_eval["probe_meta"]
    probe_groups = sorted({probe_meta[s]["group_id"] for s in probe_sids})
    fam_per_group = {g: prov["mechanism_family_coverage"]["per_group"][g]["mechanism_family"] for g in probe_groups}

    horizons = [
        "anchor_start_k1", "anchor_start_k4", "anchor_start_k15", "anchor_start_k31",
        "prefix_warm_k1", "prefix_warm_k4", "prefix_warm_k15", "prefix_warm_k30",
    ]
    arm_order = [
        "arm_frozen_s42",
        "arm_ft_s17", "arm_ft_s42", "arm_ft_s101",
        "arm_scratch_s17", "arm_scratch_s42", "arm_scratch_s101",
    ]

    def _agg_per_clip(per_clip: dict[str, dict[str, Any]]) -> dict[str, Any]:
        g_sl1 = [float(np.mean([per_clip[s]["endpoint_sl1"] for s in probe_sids if probe_meta[s]["group_id"] == g])) for g in probe_groups]
        g_l2 = [float(np.mean([per_clip[s]["endpoint_l2_err"] for s in probe_sids if probe_meta[s]["group_id"] == g])) for g in probe_groups]
        cos_vals = [per_clip[s]["dir_cos"] for s in probe_sids if per_clip[s]["dir_cos"] is not None]
        mag_vals = [per_clip[s]["mag_ratio"] for s in probe_sids if per_clip[s]["mag_ratio"] is not None]
        return {
            "group_macro_sl1": round(float(np.mean(g_sl1)), 6),
            "group_macro_l2": round(float(np.mean(g_l2)), 6),
            "dir_cos_mean": round(float(np.mean(cos_vals)), 6) if cos_vals else None,
            "dir_cos_defined_n": len(cos_vals),
            "mag_ratio_mean": round(float(np.mean(mag_vals)), 6) if mag_vals else None,
        }

    # 1. All-horizon table (baselines + neural arms)
    horizon_table: dict[str, dict[str, Any]] = {}
    for h in horizons:
        row: dict[str, Any] = {}
        for bname, pmap in full_eval["baselines_eval"][h].items():
            row[f"baseline_{bname}"] = _agg_per_clip(pmap)
        for aid in arm_order:
            row[aid] = _agg_per_clip(full_eval["arm_eval"][aid][h])
        horizon_table[h] = row

    # 2. Frozen truncated-mask sensitivity on prefix_warm_k30
    tr_eval = full_eval["frozen_trunc_mask_prefix_warm_k30"]
    frozen_all1_p30 = _agg_per_clip(full_eval["arm_eval"]["arm_frozen_s42"][PRIMARY_HORIZON_TAG])
    frozen_trunc_p30 = _agg_per_clip(tr_eval)
    g_diff_mask = [
        float(np.mean([tr_eval[s]["endpoint_sl1"] - full_eval["arm_eval"]["arm_frozen_s42"][PRIMARY_HORIZON_TAG][s]["endpoint_sl1"]
                       for s in probe_sids if probe_meta[s]["group_id"] == g]))
        for g in probe_groups
    ]
    mask_sensitivity = {
        "all_ones_mask": frozen_all1_p30,
        "truncated_mask": frozen_trunc_p30,
        "paired_diff_trunc_minus_all1": paired_group_bootstrap(g_diff_mask, n_boot=2000, rng_seed=17),
    }

    # 3. Geometry (within-traj step Gram rank & R, cross-clip E_common & rank) on prefix_warm_k30
    geom: dict[str, Any] = {}
    for aid in arm_order:
        ranks, rs, net_disps, max_norms = [], [], [], []
        for s in probe_sids:
            seq = np.asarray(trajs[f"{aid}__prefix_k30__{s}"], dtype=np.float64)
            deltas = np.diff(seq, axis=0)
            rk, rv, _ = step_gram_entropy_rank_and_r(deltas)
            if rk is not None:
                ranks.append(rk)
            if rv is not None:
                rs.append(rv)
            net_disps.append(seq[-1] - seq[0])
            max_norms.append(float(np.max(np.linalg.norm(seq, axis=-1))))
        e_com, cc_rk = cross_clip_e_common_and_rank(np.stack(net_disps, axis=0))
        geom[aid] = {
            "within_traj_step_rank_mean": round(float(np.mean(ranks)), 4) if ranks else None,
            "within_traj_step_r_mean": round(float(np.mean(rs)), 4) if rs else None,
            "cross_clip_e_common": round(float(e_com), 4) if e_com is not None else None,
            "cross_clip_net_rank": round(float(cc_rk), 4) if cc_rk is not None else None,
            "max_state_norm_mean": round(float(np.mean(max_norms)), 4),
        }

    # 4. Pure-E target sensitivity (compare predicted displacement vs GT pure-E displacement on prefix_warm_k30)
    pure_e_sens: dict[str, Any] = {}
    for aid in arm_order:
        per_clip_pe = {}
        for s in probe_sids:
            seq_pred = np.asarray(trajs[f"{aid}__prefix_k30__{s}"], dtype=np.float64)
            gt_pe = np.asarray(trajs[f"gt_pure_e__{s}"], dtype=np.float64)
            pred_disp = seq_pred[-1] - seq_pred[0]
            per_clip_pe[s] = evaluate_prediction_vs_gt(pred_end=gt_pe[1] + pred_disp, z_start=gt_pe[1], gt_end=gt_pe[31])
        pure_e_sens[aid] = _agg_per_clip(per_clip_pe)

    # 5. Role-level & mechanism-family stratification (evaluation-only physical diagnostics on Probe40)
    roles = sorted({probe_meta[s]["role"] for s in probe_sids})
    role_diag: dict[str, dict[str, Any]] = {}
    for aid in ["arm_frozen_s42", "arm_ft_s42", "arm_scratch_s42"]:
        rrow: dict[str, Any] = {}
        for r in roles:
            sids_r = [s for s in probe_sids if probe_meta[s]["role"] == r]
            sl1s = [full_eval["arm_eval"][aid][PRIMARY_HORIZON_TAG][s]["endpoint_sl1"] for s in sids_r]
            pns = [full_eval["arm_eval"][aid][PRIMARY_HORIZON_TAG][s]["pred_disp_norm"] for s in sids_r]
            gns = [full_eval["arm_eval"][aid][PRIMARY_HORIZON_TAG][s]["gt_disp_norm"] for s in sids_r]
            dcs = [full_eval["arm_eval"][aid][PRIMARY_HORIZON_TAG][s]["dir_cos"] for s in sids_r if full_eval["arm_eval"][aid][PRIMARY_HORIZON_TAG][s]["dir_cos"] is not None]
            rrow[r] = {
                "n": len(sids_r),
                "sl1_mean": round(float(np.mean(sl1s)), 6),
                "pred_disp_norm_mean": round(float(np.mean(pns)), 4),
                "gt_disp_norm_mean": round(float(np.mean(gns)), 4),
                "dir_cos_mean": round(float(np.mean(dcs)), 4) if dcs else None,
            }
        role_diag[aid] = rrow

    fam_strat: dict[str, dict[str, Any]] = {}
    for fam_bucket, pred_fn in (("UNKNOWN_LEGACY_SCHEMA", lambda f: f == "UNKNOWN_LEGACY_SCHEMA"), ("SEEN_KNOWN_FAMILY", lambda f: f != "UNKNOWN_LEGACY_SCHEMA")):
        gs = [g for g in probe_groups if pred_fn(fam_per_group[g])]
        sids_f = [s for s in probe_sids if probe_meta[s]["group_id"] in gs]
        frow: dict[str, Any] = {"groups": gs, "n_clips": len(sids_f)}
        for name, src in [
            ("baseline_hold", full_eval["baselines_eval"][PRIMARY_HORIZON_TAG]["hold"]),
            ("arm_frozen_s42", full_eval["arm_eval"]["arm_frozen_s42"][PRIMARY_HORIZON_TAG]),
            ("arm_ft_mean3", None),
            ("arm_scratch_mean3", None),
        ]:
            if src is not None:
                frow[name] = round(float(np.mean([src[s]["endpoint_sl1"] for s in sids_f])), 6)
            elif name == "arm_ft_mean3":
                frow[name] = round(float(np.mean([full_eval["arm_eval"][f"arm_ft_s{sd}"][PRIMARY_HORIZON_TAG][s]["endpoint_sl1"] for sd in (17, 42, 101) for s in sids_f])), 6)
            else:
                frow[name] = round(float(np.mean([full_eval["arm_eval"][f"arm_scratch_s{sd}"][PRIMARY_HORIZON_TAG][s]["endpoint_sl1"] for sd in (17, 42, 101) for s in sids_f])), 6)
        fam_strat[fam_bucket] = frow

    # 6. Predeclared primary verdict
    ft_pass_seeds = 0
    sc_pass_seeds = 0
    for sd in (17, 42, 101):
        c_ft = summary["primary_contrasts"][f"arm_ft_s{sd}"]
        if c_ft["paired_diff_vs_strongest_baseline"]["mean"] <= -MEANINGFUL_SL1_MARGIN and c_ft["paired_diff_vs_strongest_baseline"]["ci_high"] < 0 and c_ft["static_false_motion_excess"] <= MAX_STATIC_FALSE_MOTION_EXCESS:
            ft_pass_seeds += 1
        c_sc = summary["primary_contrasts"][f"arm_scratch_s{sd}"]
        if c_sc["paired_diff_vs_strongest_baseline"]["mean"] <= -MEANINGFUL_SL1_MARGIN and c_sc["paired_diff_vs_strongest_baseline"]["ci_high"] < 0 and c_sc["static_false_motion_excess"] <= MAX_STATIC_FALSE_MOTION_EXCESS:
            sc_pass_seeds += 1

    # Also compute FT vs Frozen and Scratch vs Frozen paired group-macro CIs
    ft42_vs_frz = [
        float(np.mean([full_eval["arm_eval"]["arm_ft_s42"][PRIMARY_HORIZON_TAG][s]["endpoint_sl1"] - full_eval["arm_eval"]["arm_frozen_s42"][PRIMARY_HORIZON_TAG][s]["endpoint_sl1"]
                       for s in probe_sids if probe_meta[s]["group_id"] == g]))
        for g in probe_groups
    ]
    sc42_vs_frz = [
        float(np.mean([full_eval["arm_eval"]["arm_scratch_s42"][PRIMARY_HORIZON_TAG][s]["endpoint_sl1"] - full_eval["arm_eval"]["arm_frozen_s42"][PRIMARY_HORIZON_TAG][s]["endpoint_sl1"]
                       for s in probe_sids if probe_meta[s]["group_id"] == g]))
        for g in probe_groups
    ]
    ft_vs_sc_s42 = [
        float(np.mean([full_eval["arm_eval"]["arm_ft_s42"][PRIMARY_HORIZON_TAG][s]["endpoint_sl1"] - full_eval["arm_eval"]["arm_scratch_s42"][PRIMARY_HORIZON_TAG][s]["endpoint_sl1"]
                       for s in probe_sids if probe_meta[s]["group_id"] == g]))
        for g in probe_groups
    ]

    analysis = {
        "schema": "stc-t060-b1-offline-analysis-v1",
        "generated_at_utc": utc_now_iso(),
        "extra_model_forwards_used": 0,
        "predeclared_positive_criterion": {
            "ft_passing_seeds": ft_pass_seeds,
            "scratch_passing_seeds": sc_pass_seeds,
            "verdict": "POSITIVE_BOUNDED" if (ft_pass_seeds == 3 or sc_pass_seeds == 3) else "NEGATIVE_BOUNDED_VS_HOLD",
        },
        "paired_arm_contrasts_s42_prefix_warm_k30": {
            "ft_minus_frozen": paired_group_bootstrap(ft42_vs_frz, n_boot=2000, rng_seed=17),
            "scratch_minus_frozen": paired_group_bootstrap(sc42_vs_frz, n_boot=2000, rng_seed=17),
            "ft_minus_scratch": paired_group_bootstrap(ft_vs_sc_s42, n_boot=2000, rng_seed=17),
        },
        "train_curve_endpoints": {
            uid: {"step1_sl1": pts[0]["sl1_loss"], "step1024_sl1": pts[-1]["sl1_loss"], "final_grad_norm": pts[-1]["grad_norm"]}
            for uid, pts in curves["units"].items()
        },
        "horizon_table": horizon_table,
        "frozen_mask_sensitivity": mask_sensitivity,
        "geometry_prefix_warm_k30": geom,
        "pure_e_target_sensitivity_prefix_warm_k30": pure_e_sens,
        "role_diagnostics_prefix_warm_k30": role_diag,
        "mechanism_family_stratification_prefix_warm_k30": fam_strat,
    }
    atomic_write_json(b1_dir / "receipts/t060_b1_offline_analysis_v1.json", analysis)

    # Figures (pure PIL/ImageDraw, zero external plotting deps)
    fig_dir = b1_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    def _draw_bar_chart(title: str, labels: list[str], values: list[float], colors: list[tuple[int, int, int]], out_png: Path, hlines: list[tuple[float, str, tuple[int, int, int]]] = ()) -> None:
        w, h = 1100, 520
        im = Image.new("RGB", (w, h), (252, 252, 254))
        dr = ImageDraw.Draw(im)
        dr.text((30, 18), title, fill=(20, 20, 30))
        x0, y0, x1, y1 = 80, 65, w - 40, h - 85
        dr.rectangle([x0, y0, x1, y1], outline=(160, 160, 175), width=2)
        vmax = max(max(values) if values else 1.0, max((lv for lv, _, _ in hlines), default=0.0)) * 1.15
        vmax = max(vmax, 1e-6)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = int(y1 - frac * (y1 - y0))
            dr.line([(x0, yy), (x1, yy)], fill=(230, 232, 238), width=1)
            dr.text((12, yy - 6), f"{vmax * frac:.3f}", fill=(80, 80, 95))
        n = len(values)
        slot_w = (x1 - x0) / max(1, n)
        for i, (lbl, val, col) in enumerate(zip(labels, values, colors)):
            bx0 = int(x0 + i * slot_w + slot_w * 0.18)
            bx1 = int(x0 + (i + 1) * slot_w - slot_w * 0.18)
            by = int(y1 - (val / vmax) * (y1 - y0))
            dr.rectangle([bx0, by, bx1, y1], fill=col, outline=(40, 40, 50))
            dr.text((bx0, max(y0 + 2, by - 16)), f"{val:.4f}" if val < 1 else f"{val:.2f}", fill=(20, 20, 30))
            dr.text((bx0, y1 + 10), lbl, fill=(30, 30, 40))
        for idx_h, (lv, hlbl, hcol) in enumerate(hlines):
            yy = int(y1 - (lv / vmax) * (y1 - y0))
            dr.line([(x0, yy), (x1, yy)], fill=hcol, width=2)
            dr.text((x0 + 10, max(y0 + 4, yy - 16 - 14 * idx_h)), hlbl, fill=hcol)
        im.save(out_png)

    labels_b = ["Hold", "FitMean", "Frozen", "FT s17", "FT s42", "FT s101", "Scr s17", "Scr s42", "Scr s101"]
    vals_b = [
        horizon_table[PRIMARY_HORIZON_TAG]["baseline_hold"]["group_macro_sl1"],
        horizon_table[PRIMARY_HORIZON_TAG]["baseline_fit_mean"]["group_macro_sl1"],
        horizon_table[PRIMARY_HORIZON_TAG]["arm_frozen_s42"]["group_macro_sl1"],
        horizon_table[PRIMARY_HORIZON_TAG]["arm_ft_s17"]["group_macro_sl1"],
        horizon_table[PRIMARY_HORIZON_TAG]["arm_ft_s42"]["group_macro_sl1"],
        horizon_table[PRIMARY_HORIZON_TAG]["arm_ft_s101"]["group_macro_sl1"],
        horizon_table[PRIMARY_HORIZON_TAG]["arm_scratch_s17"]["group_macro_sl1"],
        horizon_table[PRIMARY_HORIZON_TAG]["arm_scratch_s42"]["group_macro_sl1"],
        horizon_table[PRIMARY_HORIZON_TAG]["arm_scratch_s101"]["group_macro_sl1"],
    ]
    cols_b = [(60, 60, 70), (130, 130, 145), (210, 50, 50)] + [(40, 115, 190)] * 3 + [(50, 160, 75)] * 3
    _draw_bar_chart(
        "STC-T060-B1 Primary Endpoint: Probe40 Group-Macro SmoothL1 (prefix_warm_k30: ord 1 -> 31)",
        labels_b,
        vals_b,
        cols_b,
        fig_dir / "t060_b1_f01_horizon_and_baselines.png",
        hlines=[(vals_b[0] - MEANINGFUL_SL1_MARGIN, f"Positive Target = Hold - 0.005 ({vals_b[0] - MEANINGFUL_SL1_MARGIN:.4f})", (20, 120, 20))],
    )

    arms_s = ["Frozen", "FT s17", "FT s42", "FT s101", "Scr s17", "Scr s42", "Scr s101"]
    stat_vals = [summary["primary_contrasts"][aid]["static_pred_disp_mean"] for aid in arm_order]
    floor_v = summary["empirical_static_floor"][PRIMARY_HORIZON_TAG]
    _draw_bar_chart(
        "STC-T060-B1 Static False-Motion Control on Counterfactual Clips (prefix_warm_k30)",
        arms_s,
        stat_vals,
        [(210, 50, 50)] + [(40, 115, 190)] * 3 + [(50, 160, 75)] * 3,
        fig_dir / "t060_b1_f02_geometry_and_static_control.png",
        hlines=[(floor_v + MAX_STATIC_FALSE_MOTION_EXCESS, f"Static Floor + 0.05 Cap ({floor_v + 0.05:.3f})", (200, 110, 0))],
    )

    print(json.dumps({
        "verdict": analysis["predeclared_positive_criterion"]["verdict"],
        "ft_vs_frozen_s42": analysis["paired_arm_contrasts_s42_prefix_warm_k30"]["ft_minus_frozen"],
        "ft_vs_scratch_s42": analysis["paired_arm_contrasts_s42_prefix_warm_k30"]["ft_minus_scratch"],
        "mask_sensitivity_diff": mask_sensitivity["paired_diff_trunc_minus_all1"],
        "geom_s42": {k: geom[k] for k in ("arm_frozen_s42", "arm_ft_s42", "arm_scratch_s42")},
        "fam_strat": fam_strat,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
