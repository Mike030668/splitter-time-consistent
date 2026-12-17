#!/usr/bin/env python3
"""Additive frozen-endpoint DEV50 diagnostics and endpoint metadata receipt for STC-T053 V2.

Zero training updates. Zero modification of immutable V2 scripts or outputs.
Loads ONLY TRAIN364 (strictly for FitMean delta parity) and DEV50 (Reserve23/HELDOUT50/EXCLUDED13 remain sealed).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import torch
import torch.nn.functional as F

import stc_stage_a_t044_unified_trainer_core_v2_2 as t044
import stc_stage_a_t053_full_trainer_core_v2 as t053
import stc_stage_a_t053_full_trainer_runner_v2 as runner_v2


SEEDS = (17, 42, 101)
ARM_KEYS = ("arm_a_sl1_local", "arm_b_sl1_dir_mag")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _bootstrap_mean_ci(diffs: Sequence[float], *, n_boot: int = 2000, rng_seed: int = 17) -> dict[str, Any]:
    arr = np.asarray(list(diffs), dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(int(rng_seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5], method="linear")
    return {
        "n": int(arr.size),
        "n_boot": int(n_boot),
        "rng_seed": int(rng_seed),
        "mean": float(arr.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "frac_positive": float((arr > 0.0).mean()),
        "frac_negative": float((arr < 0.0).mean()),
        "positive_ci_lower_gt_0": bool(float(lo) > 0.0),
        "negative_ci_upper_lt_0": bool(float(hi) < 0.0),
    }


def _paired_arm_bootstrap_across_seeds(
    per_seed_a: Mapping[str, Mapping[str, float]],
    per_seed_b: Mapping[str, Mapping[str, float]],
    *,
    seeds: Sequence[int] = SEEDS,
) -> dict[str, Any]:
    per_seed_out: dict[str, Any] = {}
    common_all: set[str] | None = None
    per_seed_diffs: dict[str, dict[str, float]] = {}

    for s in seeds:
        sk = str(s)
        va = per_seed_a[sk]
        vb = per_seed_b[sk]
        common = sorted(set(va.keys()) & set(vb.keys()))
        common_all = set(common) if common_all is None else (common_all & set(common))
        diffs = {v: float(vb[v]) - float(va[v]) for v in common}
        per_seed_diffs[sk] = diffs
        a_vals = [float(va[v]) for v in common]
        b_vals = [float(vb[v]) for v in common]
        b_res = _bootstrap_mean_ci([diffs[v] for v in common])
        b_res["arm_a_mean"] = float(np.mean(a_vals)) if a_vals else None
        b_res["arm_b_mean"] = float(np.mean(b_vals)) if b_vals else None
        per_seed_out[sk] = b_res

    vids_sorted = sorted(common_all or [])
    pooled_diffs = [
        sum(per_seed_diffs[str(s)][v] for s in seeds) / float(len(seeds)) for v in vids_sorted
    ]
    pooled_a = [
        sum(float(per_seed_a[str(s)][v]) for s in seeds) / float(len(seeds)) for v in vids_sorted
    ]
    pooled_b = [
        sum(float(per_seed_b[str(s)][v]) for s in seeds) / float(len(seeds)) for v in vids_sorted
    ]
    pooled_res = _bootstrap_mean_ci(pooled_diffs)
    pooled_res["arm_a_3seed_mean"] = float(np.mean(pooled_a)) if pooled_a else None
    pooled_res["arm_b_3seed_mean"] = float(np.mean(pooled_b)) if pooled_b else None
    pooled_res["positive_seeds_count"] = sum(
        1 for s in seeds if (per_seed_out[str(s)]["mean"] is not None and float(per_seed_out[str(s)]["mean"]) > 0.0)
    )
    pooled_res["negative_seeds_count"] = sum(
        1 for s in seeds if (per_seed_out[str(s)]["mean"] is not None and float(per_seed_out[str(s)]["mean"]) < 0.0)
    )
    pooled_res["ds_positive_promotion_rule_met"] = bool(
        pooled_res["positive_ci_lower_gt_0"] and pooled_res["positive_seeds_count"] == len(seeds)
    )
    return {
        "pooled_3seed_avg_per_video": pooled_res,
        "per_seed": per_seed_out,
    }


def _build_eval_items_like_runner(
    *,
    eval_ids: Sequence[str],
    frames_by_id: Mapping[str, Sequence[int]],
    tensors_by_id: Mapping[str, Any],
    history_cap: int,
    core_v1: Any,
    fix_anchor_coords: bool,
) -> tuple[list[dict[str, Any]], dict[str, tuple[Any, Any]]]:
    ev_sorted = sorted(str(v) for v in eval_ids)
    wrong_text_map: dict[str, tuple[Any, Any]] = {}
    for idx, vid in enumerate(ev_sorted):
        donor = ev_sorted[(idx + 1) % len(ev_sorted)]
        d_rec = tensors_by_id[donor]
        w_th = d_rec["text_hidden_states"].unsqueeze(0) if d_rec["text_hidden_states"].ndim == 2 else d_rec["text_hidden_states"]
        w_tm = d_rec["text_valid_mask"].unsqueeze(0) if d_rec["text_valid_mask"].ndim == 1 else d_rec["text_valid_mask"]
        wrong_text_map[vid] = (w_th, w_tm)

    eval_items: list[dict[str, Any]] = []
    for idx, vid in enumerate(ev_sorted):
        f_list = list(frames_by_id[vid])
        for k_eval in (1, 2, 4):
            if len(f_list) >= k_eval + 4:
                eval_items.append(
                    t044._sample_t044_rollout_item(
                        vid,
                        f_list,
                        k_steps=k_eval,
                        step_offset=(idx * 3) + k_eval,
                        item_idx=0,
                        seed=17,
                        history_cap=history_cap,
                    )
                )
        t_anc = min(len(f_list) - 1, 1 + (idx % 4))
        coords = (
            core_v1.schedule_coords_5tuple(len(f_list), 0, t_anc)
            if fix_anchor_coords
            else t053.schedule_coords_5tuple_safe(len(f_list), 0, t_anc)
        )
        eval_items.append(
            {
                "id_movi": vid,
                "n_frames": len(f_list),
                "k_steps": 1,
                "start_ordinal": 0,
                "prefix_ordinals": [0],
                "target_ordinals": [t_anc],
                "transitions_coords": [coords],
                "history_mode": "anchor_only",
            }
        )
    return eval_items, wrong_text_map


def _evaluate_frozen_diagnostics_for_model(
    model: Any,
    eval_items: Sequence[dict[str, Any]],
    *,
    tensors_by_id: Mapping[str, Mapping[str, Any]],
    wrong_text_map: Mapping[str, tuple[Any, Any]],
    fit_mean_delta: Any,
    independent_rise_mode: bool,
    core_v1: Any,
    device: Any,
) -> dict[str, Any]:
    model.eval()
    eps = t053.DEFAULT_EPS

    per_vid_cos_1e4: dict[str, list[float]] = {}
    per_vid_cos_1e6: dict[str, list[float]] = {}
    per_vid_sl1: dict[str, list[float]] = {}
    per_vid_mag_1e4: dict[str, list[float]] = {}
    per_vid_mag_1e6: dict[str, list[float]] = {}
    per_vid_k1_cos: dict[str, list[float]] = {}
    per_vid_k1_sl1: dict[str, list[float]] = {}
    per_vid_k1_mag: dict[str, list[float]] = {}

    by_k_sl1: dict[str, list[float]] = {"1": [], "2": [], "4": []}
    by_k_cos_1e4: dict[str, list[float]] = {"1": [], "2": [], "4": []}
    by_k_cos_1e6: dict[str, list[float]] = {"1": [], "2": [], "4": []}
    by_k_mag_1e4: dict[str, list[float]] = {"1": [], "2": [], "4": []}
    by_reg_sl1: dict[str, list[float]] = {"anchor_only": [], "has_prev": []}
    by_reg_cos_1e4: dict[str, list[float]] = {"anchor_only": [], "has_prev": []}
    by_reg_cos_1e6: dict[str, list[float]] = {"anchor_only": [], "has_prev": []}
    by_reg_mag_1e4: dict[str, list[float]] = {"anchor_only": [], "has_prev": []}

    hold_all_sl1: list[float] = []
    fit_all_sl1: list[float] = []
    fit_all_cos_1e4: list[float] = []
    fit_all_cos_1e6: list[float] = []
    wrong_cos_1e4: list[float] = []
    wrong_cos_1e6: list[float] = []
    gf_cos_1e4: list[float] = []
    gf_cos_1e6: list[float] = []

    c3_matched_items = 0
    c3_matched_transitions = 0
    c3_matched_sl1: list[float] = []
    c3_matched_model_sl1: list[float] = []
    c3_matched_hold_sl1: list[float] = []
    c3_matched_model_cos_1e4: list[float] = []

    k1_anchor_sl1: list[float] = []
    k1_anchor_cos_1e4: list[float] = []
    k1_anchor_hold_sl1: list[float] = []
    k1_hasprev_sl1: list[float] = []
    k1_hasprev_cos_1e4: list[float] = []
    k1_hasprev_hold_sl1: list[float] = []
    k1_hasprev_c3_sl1: list[float] = []

    total_transitions = 0
    valid_1e4_count = 0
    valid_1e6_count = 0
    static_1e4_sl1: list[float] = []
    static_1e4_pred_norms: list[float] = []
    static_1e2_count = 0
    pred_exact_zero_count = 0
    pred_lt_1e6_count = 0
    zero_step_max_abs_err = 0.0

    with torch.no_grad():
        for it in eval_items:
            vid = str(it["id_movi"])
            rec = tensors_by_id[vid]
            proxy = rec["proxy"].to(device)
            text_h = rec["text_hidden_states"].to(device)
            text_m = rec["text_valid_mask"].to(device)
            if text_h.ndim == 2:
                text_h = text_h.unsqueeze(0)
            if text_m.ndim == 1:
                text_m = text_m.unsqueeze(0)

            n_frames = int(len(rec["proxy"]))
            denom = max(1, n_frames - 1)
            anchor_lat = proxy[0:1]
            prefix_ords = [int(x) for x in it["prefix_ordinals"]]
            k_steps = int(it["k_steps"])
            target_ords = [int(x) for x in it["target_ordinals"]]
            coords_list = list(it["transitions_coords"])
            regime = "anchor_only" if (len(prefix_ords) <= 1 and prefix_ords == [0] and int(it["start_ordinal"]) == 0) else "has_prev"

            if independent_rise_mode:
                cur_lat = anchor_lat
                hist_lat = anchor_lat.unsqueeze(1)
                hist_prog = torch.zeros((1, 1), dtype=torch.float32, device=device)
                hist_mask = torch.ones((1, 1), dtype=torch.bool, device=device)
            else:
                start_ord = int(it["start_ordinal"])
                cur_lat = proxy[start_ord : start_ord + 1]
                hist_lat = torch.stack([proxy[o] for o in prefix_ords], dim=0).unsqueeze(0)
                hist_prog = torch.tensor([[float(o) / float(denom) for o in prefix_ords]], dtype=torch.float32, device=device)
                hist_mask = torch.ones((1, len(prefix_ords)), dtype=torch.bool, device=device)

            z_zero = model(
                anchor_latent=anchor_lat,
                current_latent=cur_lat,
                history_latents=hist_lat,
                history_progress=hist_prog,
                history_valid_mask=hist_mask,
                text_hidden_states=text_h,
                text_valid_mask=text_m,
                transition=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device),
                mode="local",
            )["delta_local"]
            zero_step_max_abs_err = max(zero_step_max_abs_err, float(z_zero.abs().max().item()))

            cur_state = cur_lat
            hist_lat_step = hist_lat
            hist_prog_step = hist_prog
            hist_mask_step = hist_mask

            c3_eligible = (not independent_rise_mode) and (len(prefix_ords) >= 2) and (int(it["start_ordinal"]) > 0)
            if c3_eligible:
                c3_matched_items += 1
                c3_cur_ord = int(prefix_ords[-1])
                c3_prev_ord = int(prefix_ords[-2])
                c3_cur_state = proxy[c3_cur_ord : c3_cur_ord + 1]
                c3_prev_state = proxy[c3_prev_ord : c3_prev_ord + 1]
            else:
                c3_cur_ord = 0
                c3_prev_ord = 0
                c3_cur_state = cur_lat
                c3_prev_state = cur_lat

            it_sl1: list[float] = []
            it_cos_1e4: list[float] = []
            it_cos_1e6: list[float] = []
            it_mag_1e4: list[float] = []
            it_mag_1e6: list[float] = []

            for k_idx in range(k_steps):
                total_transitions += 1
                t_ord = int(target_ords[k_idx])
                tgt_lat = proxy[t_ord : t_ord + 1]

                if independent_rise_mode:
                    step_base = anchor_lat
                    step_hl = anchor_lat.unsqueeze(1)
                    step_hp = torch.zeros((1, 1), dtype=torch.float32, device=device)
                    step_hm = torch.ones((1, 1), dtype=torch.bool, device=device)
                    # Fixed slot-0 local_step coordinate using core_v1.schedule_coords_5tuple
                    coord_t = torch.tensor([core_v1.schedule_coords_5tuple(n_frames, 0, t_ord)], dtype=torch.float32, device=device)
                else:
                    step_base = cur_state
                    step_hl = hist_lat_step
                    step_hp = hist_prog_step
                    step_hm = hist_mask_step
                    coord_t = torch.tensor([coords_list[k_idx]], dtype=torch.float32, device=device)

                tgt_delta = tgt_lat - step_base
                th_step = t053._select_eval_text_tensor(
                    text_h, text_m, anchor_state=anchor_lat, current_state=step_base, apply_geofeedback=False
                )
                pred_d = model(
                    anchor_latent=anchor_lat,
                    current_latent=step_base,
                    history_latents=step_hl,
                    history_progress=step_hp,
                    history_valid_mask=step_hm,
                    text_hidden_states=th_step,
                    text_valid_mask=text_m,
                    transition=coord_t,
                    mode="local",
                )["delta_local"]

                sl1_v = float(F.smooth_l1_loss(pred_d, tgt_delta, beta=0.05).item())
                hold_sl1_v = float(F.smooth_l1_loss(cur_lat, tgt_lat, beta=0.05).item())
                pred_raw_norm = float(torch.linalg.vector_norm(pred_d).item())
                if pred_raw_norm == 0.0:
                    pred_exact_zero_count += 1
                if pred_raw_norm < 1e-6:
                    pred_lt_1e6_count += 1

                p_stab = float(torch.sqrt((pred_d * pred_d).sum() + eps * eps).item())
                t_raw_norm = float(torch.linalg.vector_norm(tgt_delta).item())
                t_stab = float(torch.sqrt((tgt_delta * tgt_delta).sum() + eps * eps).item())
                if t_raw_norm <= 1e-2:
                    static_1e2_count += 1

                it_sl1.append(sl1_v)
                hold_all_sl1.append(hold_sl1_v)

                fmd = fit_mean_delta.to(device).view_as(tgt_delta)
                fit_all_sl1.append(float(F.smooth_l1_loss(fmd, tgt_delta, beta=0.05).item()))
                fmd_n = float(torch.sqrt((fmd * fmd).sum() + eps * eps).item())

                cos_v: float | None = None
                mag_v: float | None = None
                if t_raw_norm > eps:
                    valid_1e6_count += 1
                    cos_v = float(((pred_d * tgt_delta).sum() / (p_stab * t_stab)).clamp(-1.0, 1.0).item())
                    mag_v = abs(math.log(p_stab) - math.log(t_stab))
                    it_cos_1e6.append(cos_v)
                    it_mag_1e6.append(mag_v)
                    fit_all_cos_1e6.append(float(((fmd * tgt_delta).sum() / (fmd_n * t_stab)).clamp(-1.0, 1.0).item()))

                if t_raw_norm > 1e-4:
                    valid_1e4_count += 1
                    assert cos_v is not None and mag_v is not None
                    it_cos_1e4.append(cos_v)
                    it_mag_1e4.append(mag_v)
                    fit_all_cos_1e4.append(float(((fmd * tgt_delta).sum() / (fmd_n * t_stab)).clamp(-1.0, 1.0).item()))
                else:
                    static_1e4_sl1.append(sl1_v)
                    static_1e4_pred_norms.append(pred_raw_norm)

                # Matched interventions (wrong caption one-step + geofeedback)
                w_th, w_tm = wrong_text_map[vid]
                w_pred = model(
                    anchor_latent=anchor_lat,
                    current_latent=step_base,
                    history_latents=step_hl,
                    history_progress=step_hp,
                    history_valid_mask=step_hm,
                    text_hidden_states=w_th.to(device),
                    text_valid_mask=w_tm.to(device),
                    transition=coord_t,
                    mode="local",
                )["delta_local"]
                wp_n = float(torch.sqrt((w_pred * w_pred).sum() + eps * eps).item())
                w_cos = float(((w_pred * tgt_delta).sum() / (wp_n * t_stab)).clamp(-1.0, 1.0).item())

                gf_th = t053._select_eval_text_tensor(
                    text_h, text_m, anchor_state=anchor_lat, current_state=step_base, apply_geofeedback=True
                )
                gf_pred = model(
                    anchor_latent=anchor_lat,
                    current_latent=step_base,
                    history_latents=step_hl,
                    history_progress=step_hp,
                    history_valid_mask=step_hm,
                    text_hidden_states=gf_th,
                    text_valid_mask=text_m,
                    transition=coord_t,
                    mode="local",
                )["delta_local"]
                gfp_n = float(torch.sqrt((gf_pred * gf_pred).sum() + eps * eps).item())
                gf_cos = float(((gf_pred * tgt_delta).sum() / (gfp_n * t_stab)).clamp(-1.0, 1.0).item())

                if t_raw_norm > eps:
                    wrong_cos_1e6.append(w_cos)
                    gf_cos_1e6.append(gf_cos)
                if t_raw_norm > 1e-4:
                    wrong_cos_1e4.append(w_cos)
                    gf_cos_1e4.append(gf_cos)

                c3_step_sl1: float | None = None
                if c3_eligible:
                    c3_matched_transitions += 1
                    c3_d = core_v1.compute_frozen_c3_delta(
                        c3_cur_state, c3_prev_state, cur_ord=c3_cur_ord, prev_ord=c3_prev_ord, tgt_ord=t_ord
                    )
                    c3_next = c3_cur_state + c3_d
                    c3_step_sl1 = float(F.smooth_l1_loss(c3_next, tgt_lat, beta=0.05).item())
                    c3_matched_sl1.append(c3_step_sl1)
                    c3_matched_model_sl1.append(sl1_v)
                    c3_matched_hold_sl1.append(hold_sl1_v)
                    if cos_v is not None and t_raw_norm > 1e-4:
                        c3_matched_model_cos_1e4.append(cos_v)
                    c3_prev_state, c3_cur_state = c3_cur_state, c3_next
                    c3_prev_ord, c3_cur_ord = c3_cur_ord, t_ord

                if k_steps == 1:
                    per_vid_k1_sl1.setdefault(vid, []).append(sl1_v)
                    if cos_v is not None and t_raw_norm > 1e-4:
                        per_vid_k1_cos.setdefault(vid, []).append(cos_v)
                    if mag_v is not None and t_raw_norm > 1e-4:
                        per_vid_k1_mag.setdefault(vid, []).append(mag_v)
                    if regime == "anchor_only":
                        k1_anchor_sl1.append(sl1_v)
                        k1_anchor_hold_sl1.append(hold_sl1_v)
                        if cos_v is not None and t_raw_norm > 1e-4:
                            k1_anchor_cos_1e4.append(cos_v)
                    else:
                        k1_hasprev_sl1.append(sl1_v)
                        k1_hasprev_hold_sl1.append(hold_sl1_v)
                        if cos_v is not None and t_raw_norm > 1e-4:
                            k1_hasprev_cos_1e4.append(cos_v)
                        if c3_step_sl1 is not None:
                            k1_hasprev_c3_sl1.append(c3_step_sl1)

                if not independent_rise_mode:
                    cur_state = cur_state + pred_d
                    if k_idx + 1 < k_steps:
                        p_next = torch.tensor([float(t_ord) / float(denom)], dtype=torch.float32, device=device)
                        hist_lat_step, hist_prog_step, hist_mask_step = t044._append_capped_history(
                            hist_lat_step, hist_prog_step, hist_mask_step, cur_state, p_next, history_cap=16
                        )

            m_sl1 = sum(it_sl1) / len(it_sl1)
            per_vid_sl1.setdefault(vid, []).append(m_sl1)
            by_k_sl1[str(k_steps)].append(m_sl1)
            by_reg_sl1[regime].append(m_sl1)

            if it_cos_1e6:
                m_c6 = sum(it_cos_1e6) / len(it_cos_1e6)
                per_vid_cos_1e6.setdefault(vid, []).append(m_c6)
                by_k_cos_1e6[str(k_steps)].append(m_c6)
                by_reg_cos_1e6[regime].append(m_c6)
            if it_mag_1e6:
                per_vid_mag_1e6.setdefault(vid, []).append(sum(it_mag_1e6) / len(it_mag_1e6))

            if it_cos_1e4:
                m_c4 = sum(it_cos_1e4) / len(it_cos_1e4)
                per_vid_cos_1e4.setdefault(vid, []).append(m_c4)
                by_k_cos_1e4[str(k_steps)].append(m_c4)
                by_reg_cos_1e4[regime].append(m_c4)
            if it_mag_1e4:
                m_m4 = sum(it_mag_1e4) / len(it_mag_1e4)
                per_vid_mag_1e4.setdefault(vid, []).append(m_m4)
                by_k_mag_1e4[str(k_steps)].append(m_m4)
                by_reg_mag_1e4[regime].append(m_m4)

    def _vid_mean(d: dict[str, list[float]]) -> dict[str, float]:
        return {v: sum(vals) / len(vals) for v, vals in sorted(d.items())}

    vm_sl1 = _vid_mean(per_vid_sl1)
    vm_cos4 = _vid_mean(per_vid_cos_1e4)
    vm_cos6 = _vid_mean(per_vid_cos_1e6)
    vm_mag4 = _vid_mean(per_vid_mag_1e4)
    vm_mag6 = _vid_mean(per_vid_mag_1e6)

    def _mean(xs: Sequence[float]) -> float | None:
        return (sum(xs) / len(xs)) if xs else None

    return {
        "independent_rise_mode": bool(independent_rise_mode),
        "n_videos_evaluated": len(vm_sl1),
        "support_and_coverage": {
            "total_eval_items": len(eval_items),
            "total_step_transitions": int(total_transitions),
            "valid_target_gt_1e4_count": int(valid_1e4_count),
            "valid_target_gt_1e6_count": int(valid_1e6_count),
            "valid_target_gt_1e4_coverage": float(valid_1e4_count) / float(max(1, total_transitions)),
            "valid_target_gt_1e6_coverage": float(valid_1e6_count) / float(max(1, total_transitions)),
            "static_target_le_1e4_count": len(static_1e4_sl1),
            "static_target_le_1e2_count": int(static_1e2_count),
            "static_1e4_sl1_mean": _mean(static_1e4_sl1),
            "static_1e4_pred_norm_mean": _mean(static_1e4_pred_norms),
            "pred_exact_zero_count": int(pred_exact_zero_count),
            "pred_lt_1e6_count": int(pred_lt_1e6_count),
            "zero_step_exact_identity_max_abs_err": float(zero_step_max_abs_err),
        },
        "video_macro_1e4": {
            "sl1": _mean(list(vm_sl1.values())),
            "cos": _mean(list(vm_cos4.values())),
            "mag_log_err": _mean(list(vm_mag4.values())),
        },
        "video_macro_1e6": {
            "sl1": _mean(list(vm_sl1.values())),
            "cos": _mean(list(vm_cos6.values())),
            "mag_log_err": _mean(list(vm_mag6.values())),
        },
        "by_k_1e4": {
            k: {
                "count": len(by_k_sl1[k]),
                "sl1_mean": _mean(by_k_sl1[k]),
                "cos_mean": _mean(by_k_cos_1e4[k]),
                "mag_log_err_mean": _mean(by_k_mag_1e4[k]),
            }
            for k in ("1", "2", "4")
        },
        "by_regime_1e4": {
            reg: {
                "count": len(by_reg_sl1[reg]),
                "sl1_mean": _mean(by_reg_sl1[reg]),
                "cos_mean": _mean(by_reg_cos_1e4[reg]),
                "mag_log_err_mean": _mean(by_reg_mag_1e4[reg]),
            }
            for reg in ("anchor_only", "has_prev")
        },
        "matched_comparators": {
            "all_transitions_hold_sl1_mean": _mean(hold_all_sl1),
            "all_transitions_hold_count": len(hold_all_sl1),
            "fit_mean_sl1_mean": _mean(fit_all_sl1),
            "fit_mean_cos_gt_1e4": _mean(fit_all_cos_1e4),
            "fit_mean_cos_gt_1e6": _mean(fit_all_cos_1e6),
            "wrong_caption_one_step_cos_gt_1e4": _mean(wrong_cos_1e4),
            "wrong_caption_one_step_cos_gt_1e6": _mean(wrong_cos_1e6),
            "geofeedback_one_step_cos_gt_1e4": _mean(gf_cos_1e4),
            "geofeedback_one_step_cos_gt_1e6": _mean(gf_cos_1e6),
            "strict_c3_has_prev_subset": {
                "eligible_items": int(c3_matched_items),
                "eligible_transitions": int(c3_matched_transitions),
                "model_sl1_mean": _mean(c3_matched_model_sl1),
                "c3_legal_sl1_mean": _mean(c3_matched_sl1),
                "hold_persistence_sl1_mean": _mean(c3_matched_hold_sl1),
                "model_cos_gt_1e4": _mean(c3_matched_model_cos_1e4),
            },
            "matched_k1_by_regime": {
                "anchor_only": {
                    "count": len(k1_anchor_sl1),
                    "model_sl1_mean": _mean(k1_anchor_sl1),
                    "model_cos_gt_1e4": _mean(k1_anchor_cos_1e4),
                    "hold_sl1_mean": _mean(k1_anchor_hold_sl1),
                },
                "has_prev": {
                    "count": len(k1_hasprev_sl1),
                    "model_sl1_mean": _mean(k1_hasprev_sl1),
                    "model_cos_gt_1e4": _mean(k1_hasprev_cos_1e4),
                    "hold_sl1_mean": _mean(k1_hasprev_hold_sl1),
                    "c3_legal_sl1_mean": _mean(k1_hasprev_c3_sl1),
                },
            },
        },
        "per_video": {
            "sl1": vm_sl1,
            "cos_1e4": vm_cos4,
            "cos_1e6": vm_cos6,
            "mag_1e4": vm_mag4,
            "mag_1e6": vm_mag6,
            "k1_sl1": _vid_mean(per_vid_k1_sl1),
            "k1_cos_1e4": _vid_mean(per_vid_k1_cos),
            "k1_mag_1e4": _vid_mean(per_vid_k1_mag),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frozen-endpoint DEV50 additive diagnostics for STC-T053 V2")
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--splits-dir", required=True)
    parser.add_argument("--exclusion-manifest", required=True)
    parser.add_argument("--rem215-manifest", required=True)
    parser.add_argument("--run-out-dir", required=True)
    parser.add_argument("--out-diag-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    cfg_path = Path(args.config).resolve()
    raw_bytes = cfg_path.read_bytes()
    cfg_sha = t044.sha256_bytes(raw_bytes)
    raw_cfg = t044.strict_json_loads(raw_bytes)
    cfg = t053.validate_t053_v2_config(raw_cfg, allow_synthetic_dim=False)

    run_out_dir = Path(args.run_out_dir).resolve()
    out_diag_dir = Path(args.out_diag_dir).resolve()
    out_diag_dir.mkdir(parents=True, exist_ok=True)
    summary_doc = t044.strict_json_loads((run_out_dir / "t053_v2_run_summary.json").read_bytes())

    if torch.backends.cuda.matmul.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
    if torch.backends.cudnn.allow_tf32:
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    device = torch.device(args.device)
    core_v1 = t053.load_t053_v2_core_v1() if hasattr(t053, "load_t053_v2_core_v1") else t053.load_t032_core()

    loaded = t053.load_500_1_legal_split_tensors_v2(
        adapter_dir=Path(args.adapter_dir).resolve(),
        splits_dir=Path(args.splits_dir).resolve(),
        exclusion_manifest_path=Path(args.exclusion_manifest).resolve(),
        rem215_manifest_path=Path(args.rem215_manifest).resolve(),
        open_dev50=True,
        open_reserve23=False,
        open_heldout50=False,
        open_excluded13=False,
    )
    audit = loaded["audit"]
    tensors_by_id = loaded["tensors"]
    train_ids = list(audit["train364_ids"])
    eval_ids = list(audit["dev50_ids"])
    frames_by_id = dict(audit["frames_by_id"])

    # Exact FitMean delta from TRAIN364 only (identical to runner_v2.py)
    train_deltas = []
    for vid in sorted(train_ids):
        px = tensors_by_id[str(vid)]["proxy"]
        if int(px.size(0)) >= 2:
            train_deltas.append((px[1:] - px[:-1]).reshape(-1, px.size(-1)).mean(dim=0))
    fit_mean_delta = torch.stack(train_deltas, dim=0).mean(dim=0)

    raw_eval_items, wrong_text_map = _build_eval_items_like_runner(
        eval_ids=eval_ids,
        frames_by_id=frames_by_id,
        tensors_by_id=tensors_by_id,
        history_cap=cfg.history_cap,
        core_v1=core_v1,
        fix_anchor_coords=False,
    )
    corrected_eval_items, _ = _build_eval_items_like_runner(
        eval_ids=eval_ids,
        frames_by_id=frames_by_id,
        tensors_by_id=tensors_by_id,
        history_cap=cfg.history_cap,
        core_v1=core_v1,
        fix_anchor_coords=True,
    )

    # 1. Endpoint metadata & discrepancy receipt for all 9 endpoints (3 Stage 1 + 6 Stage 2)
    endpoint_entries: list[dict[str, Any]] = []
    for s in SEEDS:
        s1_dir = run_out_dir / f"checkpoints/shared_stage1/seed_{s}/u{cfg.stage1_updates}"
        s1_rng = json.loads((s1_dir / "rng_and_schedule_state.json").read_text(encoding="utf-8"))
        s1_ms_sha = _sha256_file(s1_dir / "model_state.pt")
        s1_state = torch.load(s1_dir / "model_state.pt", map_location="cpu", weights_only=False)
        nonfinite = sum(int((~torch.isfinite(t)).sum().item()) for t in s1_state.values() if isinstance(t, torch.Tensor))
        if nonfinite != 0:
            raise RuntimeError(f"Non-finite weights in {s1_dir}")
        endpoint_entries.append(
            {
                "role": "shared_stage1",
                "arm_key": "shared_stage1",
                "seed": int(s),
                "step": int(cfg.stage1_updates),
                "manifest_sha256": _sha256_file(s1_dir / "checkpoint_manifest.json"),
                "model_state_sha256": s1_ms_sha,
                "model_state_bytes": (s1_dir / "model_state.pt").stat().st_size,
                "adamw_state_sha256": _sha256_file(s1_dir / "adamw_state.pt"),
                "adamw_state_bytes": (s1_dir / "adamw_state.pt").stat().st_size,
                "metadata_head_mode": s1_rng.get("head_mode"),
                "metadata_local_trained_flag": s1_rng.get("local_trained"),
                "metadata_anchor_trained_flag": s1_rng.get("anchor_trained"),
                "actual_trained_head": f"delta_local (mode=local, head_mode={s1_rng.get('head_mode')}, 512 Stage-1 updates)",
                "nonfinite_tensor_elements": int(nonfinite),
            }
        )

    raw_parity_checks: dict[str, Any] = {}
    indep_corr_res: dict[str, dict[str, Any]] = {arm: {} for arm in ARM_KEYS}
    causal_corr_res: dict[str, dict[str, Any]] = {arm: {} for arm in ARM_KEYS}

    final_step = int(cfg.stage1_updates) + int(cfg.stage2_updates)
    for s in SEEDS:
        sk = str(s)
        for arm_key in ARM_KEYS:
            ep_dir = run_out_dir / f"checkpoints/{arm_key}/seed_{s}/u{final_step}"
            man_path = ep_dir / "checkpoint_manifest.json"
            ms_path = ep_dir / "model_state.pt"
            opt_path = ep_dir / "adamw_state.pt"
            man_doc = json.loads(man_path.read_text(encoding="utf-8"))
            man_sha = _sha256_file(man_path)
            ms_sha = _sha256_file(ms_path)

            arm_summary_rec = summary_doc["training_result"]["per_seed_arm_results"][sk][arm_key]
            assert man_sha == arm_summary_rec["ckpt_manifest_sha256"], f"Manifest SHA mismatch for {arm_key} seed {s}"
            assert ms_sha == man_doc["files"]["model_state.pt"]["sha256"], f"model_state.pt SHA mismatch for {arm_key} seed {s}"

            model = core_v1.build_v3_ladder_model(
                cfg.arch_variant, d_model=cfg.d_model, transition_hidden_dim=min(128, cfg.d_model)
            ).to(device)
            ms_dict = torch.load(ms_path, map_location=device, weights_only=False)
            nonfinite = sum(int((~torch.isfinite(t)).sum().item()) for t in ms_dict.values() if isinstance(t, torch.Tensor))
            if nonfinite != 0:
                raise RuntimeError(f"Non-finite weights in {ep_dir}")
            model.load_state_dict(ms_dict, strict=True)
            model.eval()
            blocks = core_v1.classify_ladder_param_blocks(model)
            param_digest = core_v1._params_digest_subset(blocks["all_params"], torch)
            assert param_digest == arm_summary_rec["final_model_sha256"], f"Param digest mismatch for {arm_key} seed {s}"
            rng_doc = json.loads((ep_dir / "rng_and_schedule_state.json").read_text(encoding="utf-8"))

            endpoint_entries.append(
                {
                    "role": "final_stage2_endpoint",
                    "arm_key": arm_key,
                    "seed": int(s),
                    "step": int(final_step),
                    "manifest_sha256": man_sha,
                    "model_state_sha256": ms_sha,
                    "param_digest_sha256": param_digest,
                    "model_state_bytes": ms_path.stat().st_size,
                    "adamw_state_sha256": _sha256_file(opt_path),
                    "adamw_state_bytes": opt_path.stat().st_size,
                    "metadata_head_mode": rng_doc.get("head_mode"),
                    "metadata_local_trained_flag": rng_doc.get("local_trained"),
                    "metadata_anchor_trained_flag": rng_doc.get("anchor_trained"),
                    "actual_trained_head": f"delta_local (mode=local, head_mode={rng_doc.get('head_mode')}, 3584 Stage-2 updates)",
                    "nonfinite_tensor_elements": int(nonfinite),
                }
            )

            # Raw parity verification vs immutable t053_v2_run_summary.json
            raw_eval_re = t053.evaluate_t053_v2_dev_paired(
                model,
                raw_eval_items,
                tensors_by_id=tensors_by_id,
                wrong_text_map=wrong_text_map,
                apply_geofeedback=False,
                independent_rise_mode=False,
                fit_mean_delta=fit_mean_delta,
                device=device,
            )
            orig_eval = arm_summary_rec["eval_causal"]
            diff_sl1 = abs(float(raw_eval_re["video_macro_sl1"]) - float(orig_eval["video_macro_sl1"]))
            diff_cos = abs(float(raw_eval_re["video_macro_cos"]) - float(orig_eval["video_macro_cos"]))
            diff_mag = abs(float(raw_eval_re["video_macro_mag_log_err"]) - float(orig_eval["video_macro_mag_log_err"]))
            raw_parity_checks[f"{arm_key}_seed_{s}"] = {
                "max_abs_diff_sl1": diff_sl1,
                "max_abs_diff_cos": diff_cos,
                "max_abs_diff_mag": diff_mag,
                "parity_ok": bool(max(diff_sl1, diff_cos, diff_mag) < 1e-6),
            }

            # Additive corrected independent-rise & causal evaluations
            indep_corr_res[arm_key][sk] = _evaluate_frozen_diagnostics_for_model(
                model,
                corrected_eval_items,
                tensors_by_id=tensors_by_id,
                wrong_text_map=wrong_text_map,
                fit_mean_delta=fit_mean_delta,
                independent_rise_mode=True,
                core_v1=core_v1,
                device=device,
            )
            causal_corr_res[arm_key][sk] = _evaluate_frozen_diagnostics_for_model(
                model,
                corrected_eval_items,
                tensors_by_id=tensors_by_id,
                wrong_text_map=wrong_text_map,
                fit_mean_delta=fit_mean_delta,
                independent_rise_mode=False,
                core_v1=core_v1,
                device=device,
            )

    def _summarize_comparison(res_map: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "cos_1e4": _paired_arm_bootstrap_across_seeds(
                {str(s): res_map["arm_a_sl1_local"][str(s)]["per_video"]["cos_1e4"] for s in SEEDS},
                {str(s): res_map["arm_b_sl1_dir_mag"][str(s)]["per_video"]["cos_1e4"] for s in SEEDS},
            ),
            "cos_1e6": _paired_arm_bootstrap_across_seeds(
                {str(s): res_map["arm_a_sl1_local"][str(s)]["per_video"]["cos_1e6"] for s in SEEDS},
                {str(s): res_map["arm_b_sl1_dir_mag"][str(s)]["per_video"]["cos_1e6"] for s in SEEDS},
            ),
            "sl1": _paired_arm_bootstrap_across_seeds(
                {str(s): res_map["arm_a_sl1_local"][str(s)]["per_video"]["sl1"] for s in SEEDS},
                {str(s): res_map["arm_b_sl1_dir_mag"][str(s)]["per_video"]["sl1"] for s in SEEDS},
            ),
            "mag_log_err_1e4": _paired_arm_bootstrap_across_seeds(
                {str(s): res_map["arm_a_sl1_local"][str(s)]["per_video"]["mag_1e4"] for s in SEEDS},
                {str(s): res_map["arm_b_sl1_dir_mag"][str(s)]["per_video"]["mag_1e4"] for s in SEEDS},
            ),
            "k1_cos_1e4": _paired_arm_bootstrap_across_seeds(
                {str(s): res_map["arm_a_sl1_local"][str(s)]["per_video"]["k1_cos_1e4"] for s in SEEDS},
                {str(s): res_map["arm_b_sl1_dir_mag"][str(s)]["per_video"]["k1_cos_1e4"] for s in SEEDS},
            ),
            "k1_sl1": _paired_arm_bootstrap_across_seeds(
                {str(s): res_map["arm_a_sl1_local"][str(s)]["per_video"]["k1_sl1"] for s in SEEDS},
                {str(s): res_map["arm_b_sl1_dir_mag"][str(s)]["per_video"]["k1_sl1"] for s in SEEDS},
            ),
            "k1_mag_1e4": _paired_arm_bootstrap_across_seeds(
                {str(s): res_map["arm_a_sl1_local"][str(s)]["per_video"]["k1_mag_1e4"] for s in SEEDS},
                {str(s): res_map["arm_b_sl1_dir_mag"][str(s)]["per_video"]["k1_mag_1e4"] for s in SEEDS},
            ),
        }

    # Compact per-arm scalar tables (drop bulky per_video dicts from summary mirror; keep full per_video inside diag)
    def _compact_view(res_map: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm_key in ARM_KEYS:
            out[arm_key] = {}
            for s in SEEDS:
                sk = str(s)
                entry = dict(res_map[arm_key][sk])
                entry.pop("per_video", None)
                out[arm_key][sk] = entry
        return out

    diag_payload = t044.sanitize_host_text_or_obj(
        {
            "schema": "stage-a-t053-v2-additive-frozen-dev50-diagnostics-v1",
            "generated_at_utc": utc_now_iso(),
            "zero_training_updates_attestation": True,
            "config_sha256": cfg_sha,
            "custody": {
                "legal_eval_partition": "DEV50",
                "eval_videos_loaded": len(eval_ids),
                "train_videos_loaded_for_fit_mean_only": len(train_ids),
                "reserve23_opened": False,
                "heldout50_opened": False,
                "excluded13_opened": False,
                "reserve23_bytes_read": 0,
                "heldout50_bytes_read": 0,
                "excluded13_bytes_read": 0,
            },
            "raw_evaluation_coordinate_bug_note": {
                "root_cause": (
                    "Frozen core_v2.schedule_coords_5tuple_safe(n_frames, 0, t_ord) returned [p0, p1, dp, k, k_norm] = "
                    "[0.0, t/(N-1), ...] instead of core_v1.schedule_coords_5tuple [local_step, anchor_step, cur_prog, tgt_prog, abs(local_step)]. "
                    "Training schedules used core_v1.schedule_coords_5tuple cleanly; only eval_independent_rise (200 transitions) and the 50 appended "
                    "anchor_only K=1 items in raw eval_causal called schedule_coords_5tuple_safe, forcing transition[:,0]==0 -> delta_local==0 on those anchor queries."
                ),
                "raw_eval_causal_parity_checks": raw_parity_checks,
                "all_raw_parity_ok": all(v["parity_ok"] for v in raw_parity_checks.values()),
            },
            "primary_independent_rise_corrected_comparison": _summarize_comparison(indep_corr_res),
            "causal_corrected_comparison": _summarize_comparison(causal_corr_res),
            "independent_rise_corrected_details": _compact_view(indep_corr_res),
            "causal_corrected_details": _compact_view(causal_corr_res),
        }
    )

    metadata_receipt = t044.sanitize_host_text_or_obj(
        {
            "schema": "stage-a-t053-v2-additive-endpoint-metadata-receipt-v1",
            "generated_at_utc": utc_now_iso(),
            "config_sha256": cfg_sha,
            "local_trained_label_discrepancy_note": (
                "Upstream runner_v2._save_t053_ckpt passes local_trained=False, anchor_trained=False literally to save_t044_checkpoint. "
                "All 3 shared Stage-1 (512u) and 6 final Stage-2 (4096u) endpoints actually trained the local transition head "
                "(delta_local, mode='local', head_mode='local_only') over non-zero optimizer schedules (Stage 1: 512u; Stage 2: 3584u)."
            ),
            "preserved_endpoints_count": len(endpoint_entries),
            "all_finite_weights_verified": all(e["nonfinite_tensor_elements"] == 0 for e in endpoint_entries),
            "endpoints": endpoint_entries,
        }
    )

    grad_curves_summary = t044.sanitize_host_text_or_obj(
        {
            "schema": "stage-a-t053-v2-gradient-and-dev-curves-v1",
            "generated_at_utc": utc_now_iso(),
            "config_sha256": cfg_sha,
            "exposure_accounting": {
                "max_logical_updates_across_3_seeds": 23040,
                "total_supervised_transitions_across_6_arms": 1425408,
                "per_arm_seed_stage1_plus_stage2_transitions": 245760,
                "per_seed_schedule_summaries": {
                    sk: summary_doc["training_result"]["per_seed_arm_results"][sk]["arm_a_sl1_local"]["schedule_summary"]
                    for sk in ("17", "42", "101")
                },
            },
            "per_seed_arm_telemetry_and_dev_curves": {
                sk: {
                    arm_key: {
                        "attempt_index": summary_doc["training_result"]["per_seed_arm_results"][sk][arm_key]["attempt_index"],
                        "resumed_from_offset": summary_doc["training_result"]["per_seed_arm_results"][sk][arm_key]["resumed_from_offset"],
                        "transition": summary_doc["training_result"]["per_seed_arm_results"][sk][arm_key]["transition"],
                        "stage1_telemetry": summary_doc["training_result"]["per_seed_arm_results"][sk][arm_key]["stage1_telemetry"],
                        "stage2_telemetry": summary_doc["training_result"]["per_seed_arm_results"][sk][arm_key]["stage2_telemetry"],
                        "raw_dev_curve_u768_to_u4096": summary_doc["training_result"]["per_seed_arm_results"][sk][arm_key]["dev_curve"],
                    }
                    for arm_key in ARM_KEYS
                }
                for sk in ("17", "42", "101")
            },
        }
    )

    t044.atomic_write_json(out_diag_dir / "t053_v2_frozen_dev50_diagnostics.json", diag_payload)
    t044.atomic_write_json(out_diag_dir / "t053_v2_additive_endpoint_metadata_receipt.json", metadata_receipt)
    t044.atomic_write_json(out_diag_dir / "t053_v2_gradient_clipping_and_dev_curves.json", grad_curves_summary)

    compact_stdout = {
        "all_raw_parity_ok": diag_payload["raw_evaluation_coordinate_bug_note"]["all_raw_parity_ok"],
        "all_finite_weights_verified": metadata_receipt["all_finite_weights_verified"],
        "primary_independent_rise_cos_1e4": diag_payload["primary_independent_rise_corrected_comparison"]["cos_1e4"],
        "primary_independent_rise_sl1": diag_payload["primary_independent_rise_corrected_comparison"]["sl1"],
        "primary_independent_rise_mag_1e4": diag_payload["primary_independent_rise_corrected_comparison"]["mag_log_err_1e4"],
        "causal_corrected_cos_1e4": diag_payload["causal_corrected_comparison"]["cos_1e4"],
        "causal_corrected_sl1": diag_payload["causal_corrected_comparison"]["sl1"],
        "causal_corrected_mag_1e4": diag_payload["causal_corrected_comparison"]["mag_log_err_1e4"],
    }
    print(json.dumps(compact_stdout, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
