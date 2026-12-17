#!/usr/bin/env python3
"""STC-T057-SAD Pinned Evaluation, Cross-Seed CPU Rollout, D1 Protocol, and Gate Evaluator.

Pure-stdlib-importable at module top level (`python3 -S` safe; lazy torch/numpy imports).
Executes:
1. Corrected DEV50 paired evaluation (`causal_corrected` and `independent_rise_corrected`)
   using pinned `t053_dev50_diag` logic plus exact zero-forward persistence hold baseline
   and B=2000 paired across-seed bootstrap (`C-A`, `C-B`, `C-Hold`).
2. Post-training native CPU rollouts at N5/N15/N30 across seeds (17, 42, 101) and the 5
   historical prompts (hard physical cap <= 750 forwards across all 3 seeds).
3. Frozen D1 descriptor/history/spectral-rank protocol comparing Arm C under BOTH:
   - exact fixed-input Arm B contexts (`fixed_B`, 120 core forwards)
   - Arm C's own native N5/N30 rollout contexts (`native_C`, 120 core forwards)
   plus 12 zero-step and 12 deterministic repeat fixtures on the first 2 lexicographic
   prompts per seed (hard physical cap <= 264 forwards including all retries).
4. Unified evaluation of T1..T3, G1 (directional-diversity veto), and M1..M3 criteria.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_unified_trainer_core_v2_2 as t044  # noqa: E402
import stc_stage_a_t057_sad_core_v1 as t057  # noqa: E402

T057_EVAL_SCHEMA = "stage-a-t057-sad-eval-v1"
PROMPT_IDS_ORDER: tuple[str, ...] = (
    "battement_frappe",
    "colossal_dragon",
    "dog_grass",
    "green_suit",
    "phoenix_monet",
)
NATIVE_HORIZONS: tuple[int, ...] = (5, 15, 30)
DEFAULT_NATIVE_CPU_MAX_FORWARDS = 750  # 3 seeds * 5 prompts * (5 + 15 + 30)
DEFAULT_D1_MAX_TOTAL_FORWARDS = 264  # 120 fixed_B + 120 native_C + 12 zero-step + 12 repeats
DEFAULT_HISTORY_CAP = 16


class T057EvalError(RuntimeError):
    """Raised when evaluation custody, budget, determinism, or parity checks fail."""


class _CountingModelProxy:
    """Transparent model wrapper counting physical `__call__` invocations without weight changes."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.calls: int = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self._model(*args, **kwargs)

    def eval(self) -> Any:
        return self._model.eval()

    def train(self, mode: bool = True) -> Any:
        return self._model.train(mode)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _lazy_eval_modules() -> dict[str, Any]:
    """Import heavyweight pinned modules only when running live tensor/eval paths."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    import stc_stage_a_t032_v3_ladder_core_v1 as core_v1
    import stc_stage_a_t053_v2_frozen_dev50_diagnostics_v1 as t053_dev50_diag
    import stc_stage_a_t055b_historical_prompts_runner_v1 as t055b
    import stc_stage_a_t056_cpu_operator_dynamics_v1 as t056_cpu
    import stc_stage_a_t056_d1_operator_discrimination_v1 as t056_d1

    return {
        "np": np,
        "torch": torch,
        "F": F,
        "core_v1": core_v1,
        "t053_dev50_diag": t053_dev50_diag,
        "t055b": t055b,
        "t056_cpu": t056_cpu,
        "t056_d1": t056_d1,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def describe_eval_protocol() -> dict[str, Any]:
    """Return offline pure-stdlib summary of T057 evaluation and post-diagnostic contracts."""
    return {
        "schema": T057_EVAL_SCHEMA,
        "dev50_panels_per_eval_point": ["causal_corrected", "independent_rise_corrected"],
        "dev50_points_per_seed": 8,
        "dev50_total_eval_points_3seeds": 24,
        "dev50_bootstrap_resamples": 2000,
        "dev50_bootstrap_rng_seed": 17,
        "dev50_bootstrap_comparisons": ["C - A", "C - B", "C - Hold (sl1)", "correct - wrong (cos)"],
        "independent_rise_horizon_strata_note": "anchor_to_target_direct_no_closed_loop_horizon",
        "native_cpu_rollout_contract": {
            "seeds": list(t057.CANONICAL_SEEDS),
            "prompts": list(PROMPT_IDS_ORDER),
            "horizons": list(NATIVE_HORIZONS),
            "history_cap": DEFAULT_HISTORY_CAP,
            "max_cpu_forwards": DEFAULT_NATIVE_CPU_MAX_FORWARDS,
            "reuses_frozen_t056_ab_trajectories": True,
        },
        "d1_cpu_protocol_contract": {
            "seeds": list(t057.CANONICAL_SEEDS),
            "prompts_lexicographic": list(PROMPT_IDS_ORDER),
            "fixture_prompts_per_seed": list(PROMPT_IDS_ORDER[:2]),
            "input_regimes": ["fixed_B", "native_C"],
            "contexts": ["C0", "C1", "C2", "C3"],
            "steps": {"hL": 1.0 / 5.0, "hS": 1.0 / 30.0},
            "max_total_cpu_forwards_all_calls_and_retries": DEFAULT_D1_MAX_TOTAL_FORWARDS,
            "breakdown": {"fixed_B": 120, "native_C": 120, "fixture_zero_step": 12, "fixture_repeat_c1_hS": 12},
            "comparator_roles": {
                "B_fixed": "exact paired input comparator (120 matched C0..C3 contexts)",
                "A_native": "descriptive baseline comparator from frozen D1 report (never claimed fixed-input C-vs-A)",
            },
        },
        "acceptance_criteria_summary": t057.build_t057_sad_acceptance_criteria(),
    }


def compute_fit_mean_delta(
    train_ids: Sequence[str],
    tensors_by_id: Mapping[str, Mapping[str, Any]],
) -> Any:
    """Compute TRAIN364 mean per-step frame delta identically to `t053_runner_v2` (0 eval access)."""
    mods = _lazy_eval_modules()
    torch = mods["torch"]

    train_deltas = []
    lat_dim: int | None = None
    for vid in sorted(str(v) for v in train_ids):
        px = tensors_by_id[vid]["proxy"]
        if lat_dim is None:
            lat_dim = int(px.size(-1))
        if int(px.size(0)) >= 2:
            train_deltas.append((px[1:] - px[:-1]).reshape(-1, px.size(-1)).mean(dim=0))
    if not train_deltas:
        return torch.zeros((int(lat_dim or 1280),), dtype=torch.float32)
    return torch.stack(train_deltas, dim=0).mean(dim=0)


def compute_per_video_hold_persistence_sl1(
    *,
    eval_items: Sequence[Mapping[str, Any]],
    tensors_by_id: Mapping[str, Mapping[str, Any]],
    independent_rise_mode: bool,
    huber_beta: float = 0.05,
) -> dict[str, float]:
    """Compute exact zero-forward persistence-hold SmoothL1 per video matching `t053_dev50_diag`."""
    mods = _lazy_eval_modules()
    F = mods["F"]

    per_video_vals: dict[str, list[float]] = {}
    for item in eval_items:
        vid = str(item["id_movi"])
        proxy = tensors_by_id[vid]["proxy"]
        start_ord = int(item["start_ordinal"])
        target_ords = [int(x) for x in item["target_ordinals"]]
        k_steps = int(item["k_steps"])
        cur_lat = proxy[0:1] if independent_rise_mode else proxy[start_ord : start_ord + 1]
        for k_idx in range(k_steps):
            t_ord = int(target_ords[k_idx])
            tgt_lat = proxy[t_ord : t_ord + 1]
            sl1_val = float(F.smooth_l1_loss(cur_lat, tgt_lat, beta=float(huber_beta)).item())
            per_video_vals.setdefault(vid, []).append(sl1_val)
    return {vid: float(sum(vals) / len(vals)) for vid, vals in sorted(per_video_vals.items()) if vals}


def evaluate_t057_dev50_panel(
    model: Any,
    *,
    eval_items: Sequence[Mapping[str, Any]],
    tensors_by_id: Mapping[str, Mapping[str, Any]],
    wrong_text_map: Mapping[str, Any],
    fit_mean_delta: Any,
    independent_rise_mode: bool,
    device: Any,
    keep_per_video: bool = True,
) -> dict[str, Any]:
    """Evaluate one model on one corrected DEV50 panel with physical call accounting."""
    mods = _lazy_eval_modules()
    t053_dev50_diag = mods["t053_dev50_diag"]
    core_v1 = mods["core_v1"]

    proxy_model = _CountingModelProxy(model)
    raw_res = t053_dev50_diag._evaluate_frozen_diagnostics_for_model(
        proxy_model,
        list(eval_items),
        tensors_by_id=tensors_by_id,
        wrong_text_map=wrong_text_map,
        fit_mean_delta=fit_mean_delta,
        independent_rise_mode=bool(independent_rise_mode),
        core_v1=core_v1,
        device=device,
    )
    hold_per_video = compute_per_video_hold_persistence_sl1(
        eval_items=eval_items,
        tensors_by_id=tensors_by_id,
        independent_rise_mode=bool(independent_rise_mode),
        huber_beta=0.05,
    )

    out = dict(raw_res)
    per_video_raw = dict(raw_res.get("per_video", {}))
    per_video_raw["hold_sl1"] = hold_per_video

    # Extract scalar macro metrics + semantic discrimination (correct - wrong)
    vm = out.get("video_macro_1e4", {})
    mc = out.get("matched_comparators", {})
    macro_cos = vm.get("cos")
    wrong_cos = mc.get("wrong_caption_one_step_cos_gt_1e4")
    c_minus_w = (
        float(macro_cos) - float(wrong_cos)
        if macro_cos is not None and wrong_cos is not None
        else None
    )
    out["correct_minus_wrong_k1_or_macro_cos_1e4"] = c_minus_w
    if "k1_cos_gt_1e4" in mc and wrong_cos is not None:
        out["k1_correct_minus_wrong_cos_1e4"] = float(mc["k1_cos_gt_1e4"]) - float(wrong_cos)

    if bool(independent_rise_mode):
        if "by_k_1e4" in out:
            out["by_source_item_k_grouping_not_closed_loop_horizon"] = out.pop("by_k_1e4")
        out["horizon_strata_note"] = "anchor_to_target_direct_no_closed_loop_horizon"

    out["physical_forward_calls"] = int(proxy_model.calls)
    if keep_per_video:
        out["per_video"] = per_video_raw
    else:
        out.pop("per_video", None)
    return out


def evaluate_t057_dev50_checkpoint_pair(
    model: Any,
    *,
    eval_items: Sequence[Mapping[str, Any]],
    tensors_by_id: Mapping[str, Mapping[str, Any]],
    wrong_text_map: Mapping[str, Any],
    fit_mean_delta: Any,
    device: Any,
    keep_per_video: bool = False,
) -> dict[str, Any]:
    """Evaluate BOTH corrected DEV50 panels (`causal_corrected`, `independent_rise_corrected`) on one model."""
    causal = evaluate_t057_dev50_panel(
        model,
        eval_items=eval_items,
        tensors_by_id=tensors_by_id,
        wrong_text_map=wrong_text_map,
        fit_mean_delta=fit_mean_delta,
        independent_rise_mode=False,
        device=device,
        keep_per_video=keep_per_video,
    )
    indep = evaluate_t057_dev50_panel(
        model,
        eval_items=eval_items,
        tensors_by_id=tensors_by_id,
        wrong_text_map=wrong_text_map,
        fit_mean_delta=fit_mean_delta,
        independent_rise_mode=True,
        device=device,
        keep_per_video=keep_per_video,
    )
    return {
        "causal_corrected": causal,
        "independent_rise_corrected": indep,
        "total_physical_forward_calls": int(causal["physical_forward_calls"]) + int(indep["physical_forward_calls"]),
    }


def _bootstrap_paired_custom(
    per_seed_target: Mapping[str, Mapping[str, float]],
    per_seed_ref: Mapping[str, Mapping[str, float]],
    *,
    seeds: Sequence[int],
    n_boot: int = 2000,
    rng_seed: int = 17,
) -> dict[str, Any]:
    """Run B=2000 paired bootstrap per seed + pooled 3-seed video average using pinned `t053_dev50_diag`."""
    mods = _lazy_eval_modules()
    t053_dev50_diag = mods["t053_dev50_diag"]

    str_seeds = tuple(int(s) for s in seeds)
    # _paired_arm_bootstrap_across_seeds computes (arm_b - arm_a), so pass ref as a and target as b -> (target - ref)
    res = t053_dev50_diag._paired_arm_bootstrap_across_seeds(
        {str(s): dict(per_seed_ref[str(s)]) for s in str_seeds},
        {str(s): dict(per_seed_target[str(s)]) for s in str_seeds},
        seeds=str_seeds,
    )
    # Clarify key semantics explicitly alongside pinned keys
    pooled = dict(res.get("pooled_3seed_avg_per_video", {}))
    if "arm_a_3seed_mean" in pooled:
        pooled["ref_3seed_mean"] = pooled["arm_a_3seed_mean"]
    if "arm_b_3seed_mean" in pooled:
        pooled["arm_c_3seed_mean"] = pooled["arm_b_3seed_mean"]
    per_seed_clean: dict[str, Any] = {}
    for sk, sv in res.get("per_seed", {}).items():
        d = dict(sv)
        if "arm_a_mean" in d:
            d["ref_mean"] = d["arm_a_mean"]
        if "arm_b_mean" in d:
            d["arm_c_mean"] = d["arm_b_mean"]
        per_seed_clean[sk] = d
    return {
        "n_boot": int(n_boot),
        "rng_seed": int(rng_seed),
        "per_seed": per_seed_clean,
        "pooled_3seed_avg_per_video": pooled,
    }


def compute_dev50_paired_comparisons(
    *,
    per_seed_c_details: Mapping[str, Mapping[str, Any]],
    per_seed_a_per_video: Mapping[str, Mapping[str, Mapping[str, float]]],
    per_seed_b_per_video: Mapping[str, Mapping[str, Mapping[str, float]]],
    seeds: Sequence[int] = t057.CANONICAL_SEEDS,
    n_boot: int = 2000,
    rng_seed: int = 17,
) -> dict[str, Any]:
    """Compute C-A, C-B, and C-Hold B=2000 paired bootstraps + per-seed correct-wrong deltas."""
    str_seeds = [str(int(s)) for s in seeds]
    metric_keys = ("sl1", "cos_1e4", "cos_1e6", "mag_1e4", "k1_sl1", "k1_cos_1e4", "k1_mag_1e4")

    per_seed_c_pv = {sk: dict(per_seed_c_details[sk]["per_video"]) for sk in str_seeds}

    c_vs_a: dict[str, Any] = {}
    c_vs_b: dict[str, Any] = {}
    for mk in metric_keys:
        if all(mk in per_seed_c_pv[sk] and mk in per_seed_a_per_video[sk] for sk in str_seeds):
            c_vs_a[mk] = _bootstrap_paired_custom(
                {sk: per_seed_c_pv[sk][mk] for sk in str_seeds},
                {sk: per_seed_a_per_video[sk][mk] for sk in str_seeds},
                seeds=seeds,
                n_boot=n_boot,
                rng_seed=rng_seed,
            )
        if all(mk in per_seed_c_pv[sk] and mk in per_seed_b_per_video[sk] for sk in str_seeds):
            c_vs_b[mk] = _bootstrap_paired_custom(
                {sk: per_seed_c_pv[sk][mk] for sk in str_seeds},
                {sk: per_seed_b_per_video[sk][mk] for sk in str_seeds},
                seeds=seeds,
                n_boot=n_boot,
                rng_seed=rng_seed,
            )

    c_vs_hold_sl1: dict[str, Any] | None = None
    if all("hold_sl1" in per_seed_c_pv[sk] and "sl1" in per_seed_c_pv[sk] for sk in str_seeds):
        c_vs_hold_sl1 = _bootstrap_paired_custom(
            {sk: per_seed_c_pv[sk]["sl1"] for sk in str_seeds},
            {sk: per_seed_c_pv[sk]["hold_sl1"] for sk in str_seeds},
            seeds=seeds,
            n_boot=n_boot,
            rng_seed=rng_seed,
        )

    correct_minus_wrong_per_seed: dict[str, Any] = {}
    for sk in str_seeds:
        det = per_seed_c_details[sk]
        vm = det.get("video_macro_1e4", {})
        mc = det.get("matched_comparators", {})
        c_macro = vm.get("cos")
        w_cos = mc.get("wrong_caption_one_step_cos_gt_1e4")
        delta = (float(c_macro) - float(w_cos)) if (c_macro is not None and w_cos is not None) else None
        correct_minus_wrong_per_seed[sk] = {
            "macro_cos_1e4": c_macro,
            "wrong_caption_cos_1e4": w_cos,
            "correct_minus_wrong_cos_1e4": delta,
            "positive": bool(delta is not None and delta > 0.0),
        }

    return {
        "c_minus_a": c_vs_a,
        "c_minus_b": c_vs_b,
        "c_minus_hold_sl1": c_vs_hold_sl1,
        "correct_minus_wrong_per_seed": correct_minus_wrong_per_seed,
    }


def _extract_native_d1_from_frozen_csv(
    d1_rate_pairs_csv: Path,
    *,
    seeds: Sequence[int],
    prompt_ids: Sequence[str],
) -> dict[tuple[int, str, str, str], dict[str, Any]]:
    """Load frozen D1 per-(seed, arm_short, prompt_id, context_id) metrics (`A`, `B`)."""
    out: dict[tuple[int, str, str, str], dict[str, Any]] = {}
    seed_set = {int(s) for s in seeds}
    prompt_set = {str(p) for p in prompt_ids}
    with d1_rate_pairs_csv.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            s = int(row["seed"])
            ashort = str(row["arm_short"])
            pid = str(row["prompt_id"])
            cid = str(row["context_id"])
            if s in seed_set and pid in prompt_set and ashort in ("A", "B"):
                out[(s, ashort, pid, cid)] = {
                    "seed": s,
                    "arm_short": ashort,
                    "prompt_id": pid,
                    "context_id": cid,
                    "valid": str(row.get("valid", "")).lower() == "true",
                    "q_L": float(row["q_L"]),
                    "q_S": float(row["q_S"]),
                    "gamma": float(row["gamma"]),
                    "D": float(row["D"]),
                    "angle_deg": float(row["angle_deg"]),
                }
    return out


def _extract_gram_from_frozen_csv(
    d1_gram_csv: Path,
    *,
    seeds: Sequence[int],
) -> dict[tuple[int, str, str, str], dict[str, Any]]:
    out: dict[tuple[int, str, str, str], dict[str, Any]] = {}
    seed_set = {int(s) for s in seeds}
    with d1_gram_csv.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            s = int(row["seed"])
            ashort = str(row["arm_short"])
            cid = str(row["context_id"])
            sid = str(row["step_id"])
            if s in seed_set and ashort in ("A", "B"):
                out[(s, ashort, cid, sid)] = {
                    "seed": s,
                    "arm_short": ashort,
                    "context_id": cid,
                    "step_id": sid,
                    "R": float(row["R"]),
                    "effective_rank": float(row["effective_rank"]),
                    "spectral_dominance": float(row["spectral_dominance"]),
                }
    return out


def load_frozen_t056_ab_trajectories(
    *,
    seed42_npz_path: Path,
    seed17_101_npz_path: Path,
    seeds: Sequence[int] = t057.CANONICAL_SEEDS,
    prompt_ids: Sequence[str] = PROMPT_IDS_ORDER,
) -> dict[tuple[int, str, str], dict[str, Any]]:
    """Load frozen Arm A and Arm B N5/N15/N30 trajectories from T056 NPZ archives."""
    mods = _lazy_eval_modules()
    np = mods["np"]

    s42_npz = np.load(seed42_npz_path)
    s17_101_npz = np.load(seed17_101_npz_path)

    trajs: dict[tuple[int, str, str], dict[str, Any]] = {}
    for seed in seeds:
        s = int(seed)
        src = s42_npz if s == 42 else s17_101_npz
        for arm_short in ("A", "B"):
            a_tag = "arm_a" if arm_short == "A" else "arm_b"
            for pid in prompt_ids:
                item: dict[str, Any] = {}
                for h in NATIVE_HORIZONS:
                    key = (
                        f"traj_{pid}_{a_tag}_internal_n{h}"
                        if s == 42
                        else f"traj_s{s}_{pid}_{a_tag}_internal_n{h}"
                    )
                    if key not in src.files:
                        raise T057EvalError(f"Missing frozen T056 trajectory key {key!r}")
                    item[f"n{h}"] = np.asarray(src[key], dtype=np.float32)
                trajs[(s, arm_short, pid)] = item
    return trajs


def load_t055b_prior_prompts(
    prior_embeds_npz: Path,
    *,
    prompt_ids: Sequence[str] = PROMPT_IDS_ORDER,
    device: Any,
) -> dict[str, dict[str, Any]]:
    """Load pre-extracted prompt embeddings and text hidden states from `t055b_prior_embeds.npz`."""
    mods = _lazy_eval_modules()
    np = mods["np"]
    torch = mods["torch"]

    npz = np.load(prior_embeds_npz)
    prompts: dict[str, dict[str, Any]] = {}
    for pid in prompt_ids:
        uk = f"unclip_emb_{pid}"
        tk = f"text_hidden_{pid}"
        if uk not in npz.files or tk not in npz.files:
            raise T057EvalError(f"Missing prompt tensors for {pid!r} in {prior_embeds_npz}")
        prompts[pid] = {
            "unclip_emb": torch.from_numpy(np.asarray(npz[uk], dtype=np.float32)).reshape(1, -1).to(device),
            "text_hidden": torch.from_numpy(np.asarray(npz[tk], dtype=np.float32)).reshape(1, 77, -1).to(device),
        }
    return prompts


def run_arm_c_native_cpu_rollouts(
    *,
    models_by_seed: Mapping[int, Any],
    prior_prompts: Mapping[str, Mapping[str, Any]],
    seeds: Sequence[int] = t057.CANONICAL_SEEDS,
    prompt_ids: Sequence[str] = PROMPT_IDS_ORDER,
    horizons: Sequence[int] = NATIVE_HORIZONS,
    history_cap: int = DEFAULT_HISTORY_CAP,
    max_cpu_forwards: int = DEFAULT_NATIVE_CPU_MAX_FORWARDS,
) -> dict[str, Any]:
    """Execute bounded CPU-only native N5/N15/N30 rollouts for Arm C across seeds and prompts."""
    mods = _lazy_eval_modules()
    np = mods["np"]
    torch = mods["torch"]
    core_v1 = mods["core_v1"]
    t056_cpu = mods["t056_cpu"]
    t056_d1 = mods["t056_d1"]

    for s in seeds:
        if int(s) not in models_by_seed:
            raise T057EvalError(f"Missing Arm C model for seed={s}")

    dev = torch.device("cpu")
    tm = torch.ones((1, 77), dtype=torch.bool, device=dev)
    shared_ledger: list[dict[str, Any]] = []
    wrapped = {
        int(s): t056_d1.GlobalBudgetWrapper(
            models_by_seed[int(s)], f"arm_c_native_seed{int(s)}", shared_ledger, max_total=int(max_cpu_forwards)
        )
        for s in seeds
    }

    traj_store: dict[tuple[int, str], dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    traj_arrays_npz: dict[str, Any] = {}

    for seed in seeds:
        s = int(seed)
        wmodel = wrapped[s]
        wmodel.eval()
        for pid in prompt_ids:
            anchor_lat = prior_prompts[pid]["unclip_emb"].to(device=dev, dtype=torch.float32)
            text_h = prior_prompts[pid]["text_hidden"].to(device=dev, dtype=torch.float32)
            traj_store[(s, pid)] = {}
            for h_steps in horizons:
                n_steps = int(h_steps)
                wmodel.current_tag = f"native_n{n_steps}"
                wmodel.current_prompt_id = str(pid)
                wmodel.current_context_id = f"native_n{n_steps}"
                wmodel.current_step_id = f"n{n_steps}"

                roll = t056_cpu.rollout_internal_with_trace(
                    model=wmodel,
                    core_v1=core_v1,
                    anchor_lat=anchor_lat,
                    text_h=text_h,
                    text_m=tm,
                    n_steps=n_steps,
                    history_cap=int(history_cap),
                )
                common_ords = [int(round(j * n_steps / 5.0)) for j in range(6)]
                metrics = t056_cpu.compute_regime_metrics(
                    anchor_lat=anchor_lat,
                    native_states=roll["states_list"],
                    native_progs=roll["progs_list"],
                    common_ords=common_ords,
                )
                if not bool(metrics["all_finite"]):
                    raise T057EvalError(f"Non-finite native rollout state: seed={s}, prompt={pid}, N={n_steps}")

                arr = np.stack([st.detach().cpu().numpy().reshape(-1) for st in roll["states_list"]], axis=0).astype(
                    np.float32
                )
                traj_store[(s, pid)][f"n{n_steps}"] = arr
                traj_arrays_npz[f"traj_s{s}_{pid}_arm_c_internal_n{n_steps}"] = arr
                records.append(
                    {
                        "seed": s,
                        "arm_short": "C",
                        "prompt_id": str(pid),
                        "horizon": n_steps,
                        "net_displacement_l2": float(metrics["net_displacement_l2"]),
                        "cumulative_path_l2_native": float(metrics["cumulative_path_l2_native"]),
                        "cumulative_path_l2_common": float(metrics["cumulative_path_l2_common"]),
                        "straightness_native": metrics["straightness_native"],
                        "step_norm_over_dt_mean": metrics["step_norm_over_dt_mean"],
                        "adjacent_cos_native_mean": metrics["adjacent_cos_native_mean"],
                        "final_cos_vs_z0": metrics["final_cos_vs_z0"],
                        "eviction_count": int(roll["eviction_count"]),
                        "first_affected_query_step": roll["first_affected_query_step"],
                        "n30_p05_and_eviction_split": metrics.get("n30_p05_and_eviction_split"),
                    }
                )

    if len(shared_ledger) > int(max_cpu_forwards):
        raise T057EvalError(f"Native CPU rollout budget exceeded: {len(shared_ledger)} > {max_cpu_forwards}")

    by_seed_horizon_summary: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        sk = str(int(seed))
        by_seed_horizon_summary[sk] = {}
        for h_steps in horizons:
            sub = [r for r in records if r["seed"] == int(seed) and r["horizon"] == int(h_steps)]
            by_seed_horizon_summary[sk][f"N{int(h_steps)}"] = {
                "count": len(sub),
                "net_displacement_l2_mean": float(sum(r["net_displacement_l2"] for r in sub) / len(sub)),
                "cumulative_path_l2_native_mean": float(sum(r["cumulative_path_l2_native"] for r in sub) / len(sub)),
                "step_norm_over_dt_mean_avg": float(sum(r["step_norm_over_dt_mean"] for r in sub) / len(sub)),
            }

    return {
        "schema": T057_EVAL_SCHEMA,
        "physical_forward_calls": len(shared_ledger),
        "max_cpu_forwards": int(max_cpu_forwards),
        "traj_store": traj_store,
        "traj_arrays_npz": traj_arrays_npz,
        "records": records,
        "by_seed_horizon_summary": by_seed_horizon_summary,
    }


def _safe_mean(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(sum(clean) / len(clean)) if clean else None


def run_arm_c_d1_cpu_protocol(
    *,
    models_by_seed: Mapping[int, Any],
    prior_prompts: Mapping[str, Mapping[str, Any]],
    arm_b_trajs: Mapping[tuple[int, str, str], Mapping[str, Any]],
    arm_c_trajs: Mapping[tuple[int, str], Mapping[str, Any]],
    frozen_d1_rate_pairs: Mapping[tuple[int, str, str, str], Mapping[str, Any]] | None = None,
    frozen_d1_gram_cohorts: Mapping[tuple[int, str, str, str], Mapping[str, Any]] | None = None,
    seeds: Sequence[int] = t057.CANONICAL_SEEDS,
    prompt_ids: Sequence[str] = PROMPT_IDS_ORDER,
    max_total_forwards: int = DEFAULT_D1_MAX_TOTAL_FORWARDS,
) -> dict[str, Any]:
    """Execute bounded D1 protocol on Arm C checkpoints under BOTH fixed_B and native_C contexts."""
    mods = _lazy_eval_modules()
    np = mods["np"]
    torch = mods["torch"]
    core_v1 = mods["core_v1"]
    t056_d1 = mods["t056_d1"]

    sorted_prompts = tuple(sorted(str(p) for p in prompt_ids))
    fixture_prompts = sorted_prompts[:2]
    context_ids = ("C0", "C1", "C2", "C3")
    h_L = 1.0 / 5.0
    h_S = 1.0 / 30.0
    step_map = {"hL": h_L, "hS": h_S}

    dev = torch.device("cpu")
    desc_L_tensor = torch.tensor([[float(x) for x in core_v1.schedule_coords_5tuple(6, 2, 3)]], dtype=torch.float32, device=dev)
    desc_S_tensor = torch.tensor([[float(x) for x in core_v1.schedule_coords_5tuple(31, 12, 13)]], dtype=torch.float32, device=dev)
    desc_Z_tensor = torch.zeros((1, 5), dtype=torch.float32, device=dev)
    tm = torch.ones((1, 77), dtype=torch.bool, device=dev)

    pre_digests: dict[int, str] = {
        int(s): t056_d1._model_param_digest(models_by_seed[int(s)]) for s in seeds
    }

    shared_ledger: list[dict[str, Any]] = []
    wrapped = {
        int(s): t056_d1.GlobalBudgetWrapper(
            models_by_seed[int(s)], f"seed{int(s)}_C", shared_ledger, max_total=int(max_total_forwards)
        )
        for s in seeds
    }

    step_records: dict[tuple[int, str, str, str, str], dict[str, Any]] = {}
    step_csv_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    c_vs_b_fixed_rows: list[dict[str, Any]] = []
    c_vs_a_native_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    gram_cohorts: list[dict[str, Any]] = []
    zero_step_checks: list[dict[str, Any]] = []
    repeat_checks: list[dict[str, Any]] = []
    consistency_checks: list[dict[str, Any]] = []
    parity_checks: list[dict[str, Any]] = []
    raw_delta_npz: dict[str, Any] = {}
    raw_rate_npz: dict[str, Any] = {}

    contrast_specs = [
        ("K1_real_3_vs_13", "real_length_history_3_vs_13", "C2", "C1"),
        ("K2_evict1_mid_mismatch", "single_evicted_slot_mid_mismatch", "C2", "C3"),
        ("K3_native_split", "native_C0_vs_C1_combined", "C0", "C1"),
    ]

    for seed in seeds:
        s = int(seed)
        wmodel = wrapped[s]
        wmodel.eval()
        for pid in sorted_prompts:
            anchor_lat = prior_prompts[pid]["unclip_emb"].to(device=dev, dtype=torch.float32)
            th = prior_prompts[pid]["text_hidden"].to(device=dev, dtype=torch.float32)

            # 1) Two zero-step exact identity fixtures per (seed, prompt in first 2) = 12 total
            if pid in fixture_prompts:
                c1_for_z = t056_d1.build_context_tensors(
                    arm_c_trajs[(s, pid)]["n5"], arm_c_trajs[(s, pid)]["n30"], device=dev
                )["C1"]
                for z_ctx_name, z_cur, z_hl, z_hp, z_hm in (
                    (
                        "anchor0",
                        anchor_lat,
                        anchor_lat.unsqueeze(1),
                        torch.zeros((1, 1), dtype=torch.float32, device=dev),
                        torch.ones((1, 1), dtype=torch.bool, device=dev),
                    ),
                    (
                        "native_C:C1",
                        c1_for_z["current_latent"],
                        c1_for_z["history_latents"],
                        c1_for_z["history_progress"],
                        c1_for_z["history_valid_mask"],
                    ),
                ):
                    wmodel.current_tag = "fixture_zero_step"
                    wmodel.current_prompt_id = pid
                    wmodel.current_context_id = z_ctx_name
                    wmodel.current_step_id = "zero"
                    with torch.no_grad():
                        z_out = wmodel(
                            anchor_latent=anchor_lat,
                            current_latent=z_cur,
                            history_latents=z_hl,
                            history_progress=z_hp,
                            history_valid_mask=z_hm,
                            text_hidden_states=th,
                            text_valid_mask=tm,
                            transition=desc_Z_tensor,
                            mode="local",
                        )
                    z_err = float(torch.max(torch.abs(z_out["delta_local"])).item())
                    if not bool(torch.all(torch.isfinite(z_out["delta_local"]))) or z_err != 0.0:
                        raise T057EvalError(
                            f"Zero-step exact identity failed for seed={s} {z_ctx_name} prompt={pid}: err={z_err}"
                        )
                    zero_step_checks.append(
                        {"seed": s, "context_id": z_ctx_name, "prompt_id": pid, "max_abs_delta_local": z_err, "pass": True}
                    )

            for regime_name, traj_src in (
                ("fixed_B", arm_b_trajs[(s, "B", pid)]),
                ("native_C", arm_c_trajs[(s, pid)]),
            ):
                ctxs = t056_d1.build_context_tensors(traj_src["n5"], traj_src["n30"], device=dev)
                for cid in context_ids:
                    cdict = ctxs[cid]
                    for sid, desc_t in (("hL", desc_L_tensor), ("hS", desc_S_tensor)):
                        wmodel.current_tag = f"core_{regime_name}"
                        wmodel.current_prompt_id = pid
                        wmodel.current_context_id = f"{regime_name}:{cid}"
                        wmodel.current_step_id = sid
                        with torch.no_grad():
                            out = wmodel(
                                anchor_latent=anchor_lat,
                                current_latent=cdict["current_latent"],
                                history_latents=cdict["history_latents"],
                                history_progress=cdict["history_progress"],
                                history_valid_mask=cdict["history_valid_mask"],
                                text_hidden_states=th,
                                text_valid_mask=tm,
                                transition=desc_t,
                                mode="local",
                            )
                        d_ten = out["delta_local"]
                        p_ten = out["pred_local"]
                        if not (bool(torch.all(torch.isfinite(d_ten))) and bool(torch.all(torch.isfinite(p_ten)))):
                            raise T057EvalError(f"Non-finite D1 output: seed={s} {regime_name} {pid} {cid} {sid}")
                        cons_err = float(torch.max(torch.abs(p_ten - (cdict["current_latent"] + d_ten))).item())
                        if cons_err > 1e-5:
                            raise T057EvalError(
                                f"pred_local != cur + delta_local ({cons_err}) for seed={s} {regime_name} {pid} {cid} {sid}"
                            )
                        consistency_checks.append(
                            {"seed": s, "regime": regime_name, "prompt_id": pid, "context_id": cid, "step_id": sid, "max_abs_diff": cons_err}
                        )
                        if regime_name == "native_C":
                            exp_next = cdict["expected_next"][sid]
                            if exp_next is not None:
                                pred_np = p_ten.detach().cpu().numpy().reshape(-1)
                                parity_inf = float(np.max(np.abs(pred_np - exp_next)))
                                if parity_inf > 1e-4:
                                    raise T057EvalError(
                                        f"Native D1 parity failed for seed={s} {pid} {cid} {sid}: {parity_inf}"
                                    )
                                parity_checks.append(
                                    {"seed": s, "prompt_id": pid, "context_id": cid, "step_id": sid, "max_abs_diff": parity_inf, "pass": True}
                                )

                        d_np = d_ten.detach().cpu().numpy().reshape(-1).astype(np.float32)
                        m = t056_d1.compute_step_vector_metrics(d_np, step_map[sid])
                        step_records[(s, regime_name, pid, cid, sid)] = {
                            **m,
                            "d_ten_cpu": d_ten.detach().cpu().clone(),
                            "p_ten_cpu": p_ten.detach().cpu().clone(),
                        }
                        raw_delta_npz[f"delta_s{s}_{pid}_C_{regime_name}_{cid}_{sid}"] = d_np
                        raw_rate_npz[f"rate_s{s}_{pid}_C_{regime_name}_{cid}_{sid}"] = m["rate"].astype(np.float64)
                        step_csv_rows.append(
                            {
                                "seed": s,
                                "arm_short": "C",
                                "input_regime": regime_name,
                                "prompt_id": pid,
                                "context_id": cid,
                                "history_len": cdict["history_len"],
                                "step_id": sid,
                                "h": step_map[sid],
                                "delta_norm": m["delta_norm"],
                                "rate_norm": m["rate_norm"],
                                "valid": m["valid"],
                                "c1_energy": m["c1_energy"],
                                "c5_energy": m["c5_energy"],
                                "top1_coord_index": m["top1_coord_index"],
                                "top1_coord_sign": m["top1_coord_sign"],
                            }
                        )

            # 2) Two deterministic repeat fixtures on (fixed_B:C1:hS) and (native_C:C1:hS) = 12 total
            if pid in fixture_prompts:
                for rep_reg, rep_traj in (
                    ("fixed_B", arm_b_trajs[(s, "B", pid)]),
                    ("native_C", arm_c_trajs[(s, pid)]),
                ):
                    c1_rep = t056_d1.build_context_tensors(
                        rep_traj["n5"], rep_traj["n30"], device=dev
                    )["C1"]
                    wmodel.current_tag = "fixture_repeat_c1_hS"
                    wmodel.current_prompt_id = pid
                    wmodel.current_context_id = f"{rep_reg}:C1"
                    wmodel.current_step_id = "hS"
                    with torch.no_grad():
                        rep_out = wmodel(
                            anchor_latent=anchor_lat,
                            current_latent=c1_rep["current_latent"],
                            history_latents=c1_rep["history_latents"],
                            history_progress=c1_rep["history_progress"],
                            history_valid_mask=c1_rep["history_valid_mask"],
                            text_hidden_states=th,
                            text_valid_mask=tm,
                            transition=desc_S_tensor,
                            mode="local",
                        )
                    orig = step_records[(s, rep_reg, pid, "C1", "hS")]
                    rep_d_err = float(torch.max(torch.abs(rep_out["delta_local"].cpu() - orig["d_ten_cpu"])).item())
                    rep_p_err = float(torch.max(torch.abs(rep_out["pred_local"].cpu() - orig["p_ten_cpu"])).item())
                    if rep_d_err != 0.0 or rep_p_err != 0.0:
                        raise T057EvalError(
                            f"Repeatability diff != 0 for seed={s} {rep_reg} {pid}: d={rep_d_err}, p={rep_p_err}"
                        )
                    repeat_checks.append(
                        {
                            "seed": s,
                            "input_regime": rep_reg,
                            "prompt_id": pid,
                            "delta_max_abs_diff": rep_d_err,
                            "pred_max_abs_diff": rep_p_err,
                            "pass": True,
                        }
                    )

    for seed in seeds:
        s = int(seed)
        if t056_d1._model_param_digest(models_by_seed[s]) != pre_digests[s]:
            raise T057EvalError(f"Post-D1 parameter digest changed for seed={s}")

    if len(shared_ledger) > int(max_total_forwards):
        raise T057EvalError(f"D1 budget exceeded: {len(shared_ledger)} > {max_total_forwards}")

    # Pairwise hL/hS metrics
    for seed in seeds:
        s = int(seed)
        for regime_name in ("fixed_B", "native_C"):
            for pid in sorted_prompts:
                for cid in context_ids:
                    sL = step_records[(s, regime_name, pid, cid, "hL")]
                    sS = step_records[(s, regime_name, pid, cid, "hS")]
                    pm = t056_d1.compute_rate_pair_metrics(sL, sS)
                    q_ratio = (float(sS["rate_norm"]) / float(sL["rate_norm"])) if (sL["valid"] and sS["valid"] and float(sL["rate_norm"]) > 1e-12) else None
                    pair_rows.append(
                        {
                            "seed": s,
                            "arm_short": "C",
                            "input_regime": regime_name,
                            "prompt_id": pid,
                            "context_id": cid,
                            "valid": pm["valid"],
                            "q_L": sL["rate_norm"],
                            "q_S": sS["rate_norm"],
                            "qS_over_qL": q_ratio,
                            "gamma": pm["gamma"],
                            "D": pm["D"],
                            "cos_rS_rL": pm["cos_rS_rL"],
                            "angle_deg": pm["angle_deg"],
                            "c1_L": sL["c1_energy"],
                            "c1_S": sS["c1_energy"],
                        }
                    )

                for cid_c, _, bctx, actx in contrast_specs:
                    hm = t056_d1.compute_history_contrast_metrics(
                        step_records[(s, regime_name, pid, bctx, "hL")],
                        step_records[(s, regime_name, pid, bctx, "hS")],
                        step_records[(s, regime_name, pid, actx, "hL")],
                        step_records[(s, regime_name, pid, actx, "hS")],
                    )
                    contrast_rows.append(
                        {
                            "seed": s,
                            "arm_short": "C",
                            "input_regime": regime_name,
                            "prompt_id": pid,
                            "contrast_id": cid_c,
                            **hm,
                        }
                    )

    # Prompt-cohort Gram / spectral / C1 summaries
    for seed in seeds:
        s = int(seed)
        for regime_name in ("fixed_B", "native_C"):
            for cid in context_ids:
                for sid in ("hL", "hS"):
                    u_list = [step_records[(s, regime_name, pid, cid, sid)]["unit_rate"] for pid in sorted_prompts]
                    gm = t056_d1.compute_prompt_cohort_gram_metrics(u_list)
                    c1_vals = [step_records[(s, regime_name, pid, cid, sid)]["c1_energy"] for pid in sorted_prompts]
                    gram_cohorts.append(
                        {
                            "seed": s,
                            "arm_short": "C",
                            "input_regime": regime_name,
                            "context_id": cid,
                            "step_id": sid,
                            **gm,
                            "c1_energy_mean": _safe_mean(c1_vals),
                        }
                    )

    # Paired B(fixed) vs C(fixed_B) AND separate-context C0 / C1 excess reduction vs frozen A/B
    pair_idx = {(r["seed"], r["input_regime"], r["prompt_id"], r["context_id"]): r for r in pair_rows}
    if frozen_d1_rate_pairs is not None:
        for seed in seeds:
            s = int(seed)
            for pid in sorted_prompts:
                for cid in context_ids:
                    r_a = frozen_d1_rate_pairs.get((s, "A", pid, cid))
                    r_b = frozen_d1_rate_pairs.get((s, "B", pid, cid))
                    r_c_fix = pair_idx[(s, "fixed_B", pid, cid)]
                    r_c_nat = pair_idx[(s, "native_C", pid, cid)]
                    if r_b is not None:
                        c_vs_b_fixed_rows.append(
                            {
                                "seed": s,
                                "prompt_id": pid,
                                "context_id": cid,
                                "q_B_L": r_b["q_L"],
                                "q_C_fixed_L": r_c_fix["q_L"],
                                "ratio_qL_C_fixed_over_B": float(r_c_fix["q_L"]) / max(1e-12, float(r_b["q_L"])),
                                "q_B_S": r_b["q_S"],
                                "q_C_fixed_S": r_c_fix["q_S"],
                                "ratio_qS_C_fixed_over_B": float(r_c_fix["q_S"]) / max(1e-12, float(r_b["q_S"])),
                                "angle_deg_B": r_b["angle_deg"],
                                "angle_deg_C_fixed": r_c_fix["angle_deg"],
                                "angle_diff_C_fixed_minus_B": (
                                    float(r_c_fix["angle_deg"]) - float(r_b["angle_deg"])
                                    if r_c_fix["angle_deg"] is not None and r_b["angle_deg"] is not None
                                    else None
                                ),
                            }
                        )
                    if r_a is not None and r_b is not None:
                        c_vs_a_native_rows.append(
                            {
                                "seed": s,
                                "prompt_id": pid,
                                "context_id": cid,
                                "q_A_L": r_a["q_L"],
                                "q_B_L": r_b["q_L"],
                                "q_C_native_L": r_c_nat["q_L"],
                                "ratio_qL_C_native_over_A": float(r_c_nat["q_L"]) / max(1e-12, float(r_a["q_L"])),
                                "q_A_S": r_a["q_S"],
                                "q_B_S": r_b["q_S"],
                                "q_C_native_S": r_c_nat["q_S"],
                                "ratio_qS_B_over_A": float(r_b["q_S"]) / max(1e-12, float(r_a["q_S"])),
                                "ratio_qS_C_native_over_A": float(r_c_nat["q_S"]) / max(1e-12, float(r_a["q_S"])),
                            }
                        )

    # Compute separate C0 and C1 excess reductions + C0 q_L/A ratio per seed
    er_by_context: dict[str, dict[str, Any]] = {}
    for cid in ("C0", "C1"):
        sub_ctx = [r for r in c_vs_a_native_rows if r["context_id"] == cid]
        if sub_ctx:
            b_over_a_mean = float(sum(r["ratio_qS_B_over_A"] for r in sub_ctx) / len(sub_ctx))
            c_over_a_mean = float(sum(r["ratio_qS_C_native_over_A"] for r in sub_ctx) / len(sub_ctx))
            denom = b_over_a_mean - 1.0
            er = ((b_over_a_mean - c_over_a_mean) / denom) if abs(denom) > 1e-12 else None
            er_by_context[cid] = {
                "n_pairs": len(sub_ctx),
                "mean_B_over_A_hS": b_over_a_mean,
                "mean_C_native_over_A_hS": c_over_a_mean,
                "excess_reduction_ER": er,
            }

    c0_qL_ratio_by_seed: dict[str, float | None] = {}
    for seed in seeds:
        sk = str(int(seed))
        sub_s = [r for r in c_vs_a_native_rows if r["seed"] == int(seed) and r["context_id"] == "C0"]
        if sub_s:
            c_mean_l = sum(r["q_C_native_L"] for r in sub_s) / len(sub_s)
            a_mean_l = sum(r["q_A_L"] for r in sub_s) / len(sub_s)
            c0_qL_ratio_by_seed[sk] = float(c_mean_l / max(1e-12, a_mean_l))
        else:
            c0_qL_ratio_by_seed[sk] = None

    native_c0_c1_qS_over_qL = [
        r for r in pair_rows if r["input_regime"] == "native_C" and r["context_id"] in ("C0", "C1")
    ]
    n_lt_2 = sum(
        1
        for r in native_c0_c1_qS_over_qL
        if r["qS_over_qL"] is not None and float(r["qS_over_qL"]) < 2.0
    )

    native_c1_hs_gram_by_seed = {
        str(g["seed"]): {
            "effective_rank": g["effective_rank"],
            "R": g["R"],
            "spectral_dominance": g["spectral_dominance"],
            "c1_energy_mean": g["c1_energy_mean"],
        }
        for g in gram_cohorts
        if g["input_regime"] == "native_C" and g["context_id"] == "C1" and g["step_id"] == "hS"
    }

    fixed_b_gram_summary = {
        f"seed{g['seed']}_{g['context_id']}_{g['step_id']}": {
            "C_fixed_eff_rank": g["effective_rank"],
            "C_fixed_R": g["R"],
            "B_eff_rank": (
                frozen_d1_gram_cohorts[(g["seed"], "B", g["context_id"], g["step_id"])]["effective_rank"]
                if frozen_d1_gram_cohorts and (g["seed"], "B", g["context_id"], g["step_id"]) in frozen_d1_gram_cohorts
                else None
            ),
            "B_R": (
                frozen_d1_gram_cohorts[(g["seed"], "B", g["context_id"], g["step_id"])]["R"]
                if frozen_d1_gram_cohorts and (g["seed"], "B", g["context_id"], g["step_id"]) in frozen_d1_gram_cohorts
                else None
            ),
        }
        for g in gram_cohorts
        if g["input_regime"] == "fixed_B" and g["context_id"] in ("C0", "C1")
    }

    return {
        "schema": T057_EVAL_SCHEMA,
        "physical_forward_calls": len(shared_ledger),
        "max_total_forwards": int(max_total_forwards),
        "zero_step_checks": zero_step_checks,
        "repeat_checks": repeat_checks,
        "consistency_checks_count": len(consistency_checks),
        "parity_checks_count": len(parity_checks),
        "all_zero_step_exact": bool(zero_step_checks and all(x["pass"] for x in zero_step_checks)),
        "all_repeats_exact": bool(repeat_checks and all(x["pass"] for x in repeat_checks)),
        "native_c0_c1_qS_over_qL_lt_2_count": int(n_lt_2),
        "native_c0_c1_pair_count": len(native_c0_c1_qS_over_qL),
        "excess_reduction_separate_contexts": er_by_context,
        "c0_qL_over_arm_a_by_seed": c0_qL_ratio_by_seed,
        "native_c1_hs_gram_by_seed": native_c1_hs_gram_by_seed,
        "fixed_b_gram_summary": fixed_b_gram_summary,
        "fixed_b_angle_change_mean_deg": _safe_mean([r["angle_diff_C_fixed_minus_B"] for r in c_vs_b_fixed_rows]),
        "step_csv_rows": step_csv_rows,
        "pair_rows": pair_rows,
        "contrast_rows": contrast_rows,
        "gram_cohorts": gram_cohorts,
        "c_vs_b_fixed_rows": c_vs_b_fixed_rows,
        "c_vs_a_native_rows": c_vs_a_native_rows,
        "raw_delta_npz": raw_delta_npz,
        "raw_rate_npz": raw_rate_npz,
    }


def evaluate_t057_acceptance_gates(
    *,
    train_summary: Mapping[str, Any],
    dev50_comparisons: Mapping[str, Any],
    d1_result: Mapping[str, Any],
    seeds: Sequence[int] = t057.CANONICAL_SEEDS,
) -> dict[str, Any]:
    """Evaluate prospective DS criteria T1..T3, G1 (veto gate), and M1..M3."""
    str_seeds = [str(int(s)) for s in seeds]

    # T1: per-seed & 3-seed mean component ratio + clip rate + zero NaN/Inf
    per_seed_ratio: list[float] = []
    per_seed_clip: list[float] = []
    nonfinite_total = 0
    for sk in str_seeds:
        s2_tel = train_summary["per_seed_results"][sk]["stage2_telemetry"]
        comp_sum = s2_tel.get("component_telemetry_summary") or {}
        r_val = comp_sum.get("mag_weighted_over_sl1_mean", s2_tel.get("mag_weighted_over_sl1_grad_norm_mean"))
        c_val = s2_tel.get("clip_trigger_rate", s2_tel.get("clip_rate"))
        if r_val is not None:
            per_seed_ratio.append(float(r_val))
        if c_val is not None:
            per_seed_clip.append(float(c_val))
        nonfinite_total += int(s2_tel.get("nonfinite_steps", 0))
    t1_ratio_mean = float(sum(per_seed_ratio) / len(per_seed_ratio)) if per_seed_ratio else None
    t1_clip_mean = float(sum(per_seed_clip) / len(per_seed_clip)) if per_seed_clip else None
    t1_pass = bool(
        len(per_seed_ratio) == len(str_seeds)
        and t1_ratio_mean is not None
        and t1_ratio_mean < 2.0
        and t1_clip_mean is not None
        and t1_clip_mean < 0.005
        and nonfinite_total == 0
    )

    # T2: small-step rate restraint + large-step C0 q_L >= 0.70 * A per seed
    n_lt_2 = int(d1_result.get("native_c0_c1_qS_over_qL_lt_2_count", 0))
    n_pairs = int(d1_result.get("native_c0_c1_pair_count", 0))
    er_ctx = d1_result.get("excess_reduction_separate_contexts", {})
    er_c0 = (er_ctx.get("C0") or {}).get("excess_reduction_ER")
    er_c1 = (er_ctx.get("C1") or {}).get("excess_reduction_ER")
    c0_ql_ratios = d1_result.get("c0_qL_over_arm_a_by_seed", {})
    branch_1_ok = bool(n_pairs > 0 and n_lt_2 >= math.ceil(25.0 * n_pairs / 30.0))
    branch_2_ok = bool(er_c0 is not None and er_c1 is not None and float(er_c0) >= 0.50 and float(er_c1) >= 0.50)
    non_collapse_ok = bool(
        all(c0_ql_ratios.get(sk) is not None and float(c0_ql_ratios[sk]) >= 0.70 for sk in str_seeds)
    )
    t2_pass = bool((branch_1_ok or branch_2_ok) and non_collapse_ok)

    # T3: exact zero-step identity and repeat determinism across seeds
    t3_pass = bool(d1_result.get("all_zero_step_exact", False) and d1_result.get("all_repeats_exact", False))

    # G1: Directional diversity essential veto guard on EACH seed under native C1 h_S
    g1_by_seed = d1_result.get("native_c1_hs_gram_by_seed", {})
    g1_pass = bool(
        all(
            sk in g1_by_seed
            and g1_by_seed[sk].get("effective_rank") is not None
            and float(g1_by_seed[sk]["effective_rank"]) >= 2.0
            and g1_by_seed[sk].get("R") is not None
            and float(g1_by_seed[sk]["R"]) <= 0.95
            for sk in str_seeds
        )
    )

    # M1..M3 on corrected DEV50 comparison (caller provides primary independent-rise or causal)
    c_minus_b = dev50_comparisons.get("c_minus_b", {})
    c_minus_a = dev50_comparisons.get("c_minus_a", {})
    cw = dev50_comparisons.get("correct_minus_wrong_per_seed", {})

    sl1_b = (c_minus_b.get("sl1") or {}).get("pooled_3seed_avg_per_video", {})
    c_sl1_mean = sl1_b.get("arm_c_3seed_mean")
    sl1_ci_hi = sl1_b.get("ci95_high")
    m1_pass = bool(c_sl1_mean is not None and sl1_ci_hi is not None and float(c_sl1_mean) <= 0.3400 and float(sl1_ci_hi) < 0.0)

    cos_b = (c_minus_b.get("cos_1e4") or {}).get("pooled_3seed_avg_per_video", {})
    c_cos_mean = cos_b.get("arm_c_3seed_mean")
    cos_ci_lo = cos_b.get("ci95_low")
    cw_all_pos = bool(all((cw.get(sk) or {}).get("positive", False) for sk in str_seeds))
    m2_pass = bool(
        c_cos_mean is not None
        and cos_ci_lo is not None
        and float(c_cos_mean) > t057.T053_OBSERVED_DEV50_BASELINES["arm_a_sl1_local"]["cos_1e4"]
        and float(cos_ci_lo) >= -0.01
        and cw_all_pos
    )

    mag_a = (c_minus_a.get("mag_1e4") or {}).get("pooled_3seed_avg_per_video", {})
    c_mag_mean = mag_a.get("arm_c_3seed_mean")
    mag_ci_hi = mag_a.get("ci95_high")
    m3_pass = bool(c_mag_mean is not None and mag_ci_hi is not None and float(c_mag_mean) <= 0.75 and float(mag_ci_hi) < -0.25)

    all_pass = bool(t1_pass and t2_pass and t3_pass and g1_pass and m1_pass and m2_pass and m3_pass)
    if all_pass:
        outcome = "PROMOTE_ARM_C"
    elif (not t1_pass) or (not t3_pass) or (not g1_pass) or ((not m1_pass) and (not m3_pass)):
        outcome = "REJECT_ARM_C"
    else:
        outcome = "MIXED_HOLD"

    return {
        "schema": T057_EVAL_SCHEMA,
        "decision_outcome": outcome,
        "g1_veto_triggered": bool(t2_pass and not g1_pass),
        "gates": {
            "T1_gradient_balance_and_clipping": {
                "pass": t1_pass,
                "mag_weighted_over_sl1_mean": t1_ratio_mean,
                "clip_rate_mean": t1_clip_mean,
                "nonfinite_steps": nonfinite_total,
            },
            "T2_small_step_rate_restraint": {
                "pass": t2_pass,
                "branch_1_within_arm_c_ok": branch_1_ok,
                "native_c0_c1_lt_2_count": n_lt_2,
                "native_c0_c1_pair_count": n_pairs,
                "branch_2_excess_reduction_ok": branch_2_ok,
                "ER_C0": er_c0,
                "ER_C1": er_c1,
                "c0_qL_over_A_non_collapse_ok": non_collapse_ok,
                "c0_qL_over_A_by_seed": c0_ql_ratios,
            },
            "T3_sl1_and_zero_step_exactness": {"pass": t3_pass},
            "G1_directional_diversity_veto": {"pass": g1_pass, "native_c1_hs_by_seed": g1_by_seed},
            "M1_local_accuracy_recovery": {"pass": m1_pass, "arm_c_sl1_mean": c_sl1_mean, "ci95_high_vs_b": sl1_ci_hi},
            "M2_direction_preservation_descriptive": {
                "pass": m2_pass,
                "arm_c_cos_1e4_mean": c_cos_mean,
                "ci95_low_vs_b": cos_ci_lo,
                "correct_minus_wrong_all_seeds_positive": cw_all_pos,
            },
            "M3_magnitude_preservation": {"pass": m3_pass, "arm_c_mag_1e4_mean": c_mag_mean, "ci95_high_vs_a": mag_ci_hi},
        },
    }


def _load_arm_ab_corrected_per_video(
    *,
    t053_run_out_dir: Path,
    eval_items: Sequence[Mapping[str, Any]],
    tensors_by_id: Mapping[str, Mapping[str, Any]],
    wrong_text_map: Mapping[str, Any],
    fit_mean_delta: Any,
    seeds: Sequence[int],
    d_model: int,
    device: Any,
    cache_path: Path | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Load or compute corrected DEV50 `per_video` dicts for frozen Arm A/B u4096 endpoints."""
    if cache_path is not None and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    mods = _lazy_eval_modules()
    torch = mods["torch"]
    core_v1 = mods["core_v1"]

    res: dict[str, dict[str, dict[str, Any]]] = {"causal_corrected": {}, "independent_rise_corrected": {}}
    arm_keys = ("arm_a_sl1_local", "arm_b_sl1_dir_mag")
    for arm_key in arm_keys:
        res["causal_corrected"][arm_key] = {}
        res["independent_rise_corrected"][arm_key] = {}
        for seed in seeds:
            sk = str(int(seed))
            ms_path = t053_run_out_dir / f"checkpoints/{arm_key}/seed_{int(seed)}/u4096/model_state.pt"
            if not ms_path.is_file():
                raise T057EvalError(f"Missing frozen T053 baseline endpoint {ms_path}")
            model = core_v1.build_v3_ladder_model("v3c", d_model=int(d_model), transition_hidden_dim=min(128, int(d_model))).to(device)
            ms = torch.load(ms_path, map_location=device, weights_only=False)
            model.load_state_dict(ms, strict=True)
            model.eval()
            ev = evaluate_t057_dev50_checkpoint_pair(
                model,
                eval_items=eval_items,
                tensors_by_id=tensors_by_id,
                wrong_text_map=wrong_text_map,
                fit_mean_delta=fit_mean_delta,
                device=device,
                keep_per_video=True,
            )
            res["causal_corrected"][arm_key][sk] = ev["causal_corrected"]["per_video"]
            res["independent_rise_corrected"][arm_key][sk] = ev["independent_rise_corrected"]["per_video"]
    if cache_path is not None:
        t044.atomic_write_json(cache_path, res)
    return res


def run_post_eval_pipeline(
    *,
    train_out_dir: Path,
    eval_out_dir: Path,
    t053_run_out_dir: Path,
    prior_embeds_npz: Path,
    seed42_npz_path: Path,
    seed17_101_npz_path: Path,
    d1_arrays_dir: Path,
    adapter_dir: Path,
    splits_dir: Path,
    exclusion_manifest_path: Path,
    rem215_manifest_path: Path,
    skip_canonical_sha_check: bool = False,
    baseline_per_video_cache: Path | None = None,
) -> dict[str, Any]:
    """Run complete post-training evaluation: DEV50 paired CIs -> CPU N5/N15/N30 -> CPU D1 -> Gates."""
    train_summary_path = train_out_dir / "t057_sad_arm_c_train_summary.json"
    ep_path = train_out_dir / "t057_sad_arm_c_dev50_per_video_endpoints.json"
    if not train_summary_path.is_file() or not ep_path.is_file():
        raise T057EvalError(f"Missing training outputs in {train_out_dir}: require summary and DEV50 endpoints JSON")

    train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))
    arm_c_ep_dev50 = json.loads(ep_path.read_text(encoding="utf-8"))
    seeds = [int(s) for s in train_summary.get("seeds", list(t057.CANONICAL_SEEDS))]
    d_model = int(train_summary.get("d_model", 256))

    mods = _lazy_eval_modules()
    np = mods["np"]
    torch = mods["torch"]
    core_v1 = mods["core_v1"]
    t053 = sys.modules.get("stc_stage_a_t053_full_trainer_core_v2") or __import__("stc_stage_a_t053_full_trainer_core_v2")
    t053_dev50_diag = mods["t053_dev50_diag"]

    # 1. Resolve baseline Arm A/B per-video DEV50 + run paired comparisons
    dev = torch.device("cpu")
    loaded = t053.load_500_1_legal_split_tensors_v2(
        adapter_dir=Path(adapter_dir),
        splits_dir=Path(splits_dir),
        exclusion_manifest_path=Path(exclusion_manifest_path),
        rem215_manifest_path=Path(rem215_manifest_path),
        open_dev50=True,
        verify_canonical_shas=not bool(skip_canonical_sha_check),
    )
    adapted = t057.adapt_t053_loader_payload(loaded, allow_synthetic_counts=(d_model != 256))
    eval_items, wrong_text_map = t053_dev50_diag._build_eval_items_like_runner(
        eval_ids=adapted["eval_ids"],
        frames_by_id=adapted["frames_by_id"],
        tensors_by_id=adapted["tensors_by_id"],
        history_cap=DEFAULT_HISTORY_CAP,
        core_v1=core_v1,
        fix_anchor_coords=True,
    )
    fit_mean_delta = compute_fit_mean_delta(
        train_ids=adapted["train_ids"],
        tensors_by_id=adapted["tensors_by_id"],
    )
    ab_pv = _load_arm_ab_corrected_per_video(
        t053_run_out_dir=t053_run_out_dir,
        eval_items=eval_items,
        tensors_by_id=adapted["tensors_by_id"],
        wrong_text_map=wrong_text_map,
        fit_mean_delta=fit_mean_delta,
        seeds=seeds,
        d_model=d_model,
        device=dev,
        cache_path=baseline_per_video_cache,
    )

    dev50_indep_comp = compute_dev50_paired_comparisons(
        per_seed_c_details=arm_c_ep_dev50["independent_rise_corrected"],
        per_seed_a_per_video=ab_pv["independent_rise_corrected"]["arm_a_sl1_local"],
        per_seed_b_per_video=ab_pv["independent_rise_corrected"]["arm_b_sl1_dir_mag"],
        seeds=seeds,
    )
    dev50_causal_comp = compute_dev50_paired_comparisons(
        per_seed_c_details=arm_c_ep_dev50["causal_corrected"],
        per_seed_a_per_video=ab_pv["causal_corrected"]["arm_a_sl1_local"],
        per_seed_b_per_video=ab_pv["causal_corrected"]["arm_b_sl1_dir_mag"],
        seeds=seeds,
    )

    # 2. Load frozen Arm C u4096 endpoints on CPU for native N5/N15/N30 + D1
    models_by_seed: dict[int, Any] = {}
    for seed in seeds:
        sk = str(seed)
        ep_ckpt_rel = train_summary["per_seed_results"][sk]["final_checkpoint_dir"]
        ckpt_dir = Path(ep_ckpt_rel) if Path(ep_ckpt_rel).is_absolute() else (train_out_dir / ep_ckpt_rel)
        ms_path = ckpt_dir / "model_state.pt"
        if not ms_path.is_file():
            raise T057EvalError(f"Missing Arm C checkpoint: {ms_path}")
        m = core_v1.build_v3_ladder_model("v3c", d_model=d_model, transition_hidden_dim=min(128, d_model)).to(dev)
        m.load_state_dict(torch.load(ms_path, map_location=dev, weights_only=False), strict=True)
        m.eval()
        models_by_seed[seed] = m

    prior_prompts = load_t055b_prior_prompts(prior_embeds_npz, prompt_ids=PROMPT_IDS_ORDER, device=dev)
    native_res = run_arm_c_native_cpu_rollouts(
        models_by_seed=models_by_seed,
        prior_prompts=prior_prompts,
        seeds=seeds,
        prompt_ids=PROMPT_IDS_ORDER,
    )
    ab_trajs = load_frozen_t056_ab_trajectories(
        seed42_npz_path=seed42_npz_path,
        seed17_101_npz_path=seed17_101_npz_path,
        seeds=seeds,
        prompt_ids=PROMPT_IDS_ORDER,
    )
    d1_rates = _extract_native_d1_from_frozen_csv(
        d1_arrays_dir / "t056_d1_rate_pairs.csv", seeds=seeds, prompt_ids=PROMPT_IDS_ORDER
    )
    d1_grams = _extract_gram_from_frozen_csv(
        d1_arrays_dir / "t056_d1_gram_spectral_cohorts.csv", seeds=seeds
    )
    d1_res = run_arm_c_d1_cpu_protocol(
        models_by_seed=models_by_seed,
        prior_prompts=prior_prompts,
        arm_b_trajs=ab_trajs,
        arm_c_trajs=native_res["traj_store"],
        frozen_d1_rate_pairs=d1_rates,
        frozen_d1_gram_cohorts=d1_grams,
        seeds=seeds,
        prompt_ids=PROMPT_IDS_ORDER,
    )
    gates = evaluate_t057_acceptance_gates(
        train_summary=train_summary,
        dev50_comparisons=dev50_indep_comp,
        d1_result=d1_res,
        seeds=seeds,
    )

    eval_out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(eval_out_dir / "t057_sad_arm_c_native_trajectories.npz", **native_res["traj_arrays_npz"])
    np.savez_compressed(
        eval_out_dir / "t057_sad_d1_raw_vectors.npz",
        **d1_res["raw_delta_npz"],
        **d1_res["raw_rate_npz"],
    )
    _write_csv(
        eval_out_dir / "t057_sad_d1_step_metrics.csv",
        d1_res["step_csv_rows"],
        ["seed", "arm_short", "input_regime", "prompt_id", "context_id", "history_len", "step_id", "h", "delta_norm", "rate_norm", "valid", "c1_energy", "c5_energy", "top1_coord_index", "top1_coord_sign"],
    )
    _write_csv(
        eval_out_dir / "t057_sad_d1_rate_pairs.csv",
        d1_res["pair_rows"],
        ["seed", "arm_short", "input_regime", "prompt_id", "context_id", "valid", "q_L", "q_S", "qS_over_qL", "gamma", "D", "cos_rS_rL", "angle_deg", "c1_L", "c1_S"],
    )
    _write_csv(
        eval_out_dir / "t057_sad_d1_history_contrasts.csv",
        d1_res["contrast_rows"],
        ["seed", "arm_short", "input_regime", "prompt_id", "contrast_id", "valid_all", "H_L", "H_S", "D_base", "D_alt", "I", "I_from_H", "vec_I_norm"],
    )
    _write_csv(
        eval_out_dir / "t057_sad_d1_gram_spectral_cohorts.csv",
        d1_res["gram_cohorts"],
        ["seed", "arm_short", "input_regime", "context_id", "step_id", "complete", "n_prompts_total", "n_prompts_valid", "mean_off_diag_cos", "R", "effective_rank", "spectral_dominance", "c1_energy_mean"],
    )

    summary_payload = t044.sanitize_host_text_or_obj(
        {
            "schema": T057_EVAL_SCHEMA,
            "generated_at_utc": _utc_now_iso(),
            "zero_training_updates_during_post_eval": True,
            "dev50_independent_rise_corrected": dev50_indep_comp,
            "dev50_causal_corrected": dev50_causal_comp,
            "native_cpu_rollouts": {
                "physical_forward_calls": native_res["physical_forward_calls"],
                "max_cpu_forwards": native_res["max_cpu_forwards"],
                "by_seed_horizon_summary": native_res["by_seed_horizon_summary"],
                "records": native_res["records"],
            },
            "d1_cpu_protocol": {
                "physical_forward_calls": d1_res["physical_forward_calls"],
                "max_total_forwards": d1_res["max_total_forwards"],
                "all_zero_step_exact": d1_res["all_zero_step_exact"],
                "all_repeats_exact": d1_res["all_repeats_exact"],
                "native_c0_c1_qS_over_qL_lt_2_count": d1_res["native_c0_c1_qS_over_qL_lt_2_count"],
                "native_c0_c1_pair_count": d1_res["native_c0_c1_pair_count"],
                "excess_reduction_separate_contexts": d1_res["excess_reduction_separate_contexts"],
                "c0_qL_over_arm_a_by_seed": d1_res["c0_qL_over_arm_a_by_seed"],
                "native_c1_hs_gram_by_seed": d1_res["native_c1_hs_gram_by_seed"],
                "fixed_b_gram_summary": d1_res["fixed_b_gram_summary"],
                "fixed_b_angle_change_mean_deg": d1_res["fixed_b_angle_change_mean_deg"],
            },
            "acceptance_gates": gates,
        }
    )
    t044.atomic_write_json(eval_out_dir / "t057_sad_post_eval_summary.json", summary_payload)
    return summary_payload


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="STC-T057-SAD Pinned Eval & Gate Evaluator v1")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_desc = sub.add_parser("describe-eval-protocol", help="Print offline T057 evaluation contract (stdlib only).")
    sp_desc.add_argument("--out", default=None)

    sp_post = sub.add_parser("run-post-eval", help="Run post-training DEV50 + CPU native + D1 + gates evaluation.")
    sp_post.add_argument("--train-out-dir", required=True)
    sp_post.add_argument("--eval-out-dir", required=True)
    sp_post.add_argument("--t053-run-out-dir", required=True)
    sp_post.add_argument("--prior-embeds-npz", required=True)
    sp_post.add_argument("--seed42-npz", required=True)
    sp_post.add_argument("--seed17-101-npz", required=True)
    sp_post.add_argument("--d1-arrays-dir", required=True)
    sp_post.add_argument("--adapter-dir", required=True)
    sp_post.add_argument("--splits-dir", required=True)
    sp_post.add_argument("--exclusion-manifest", required=True)
    sp_post.add_argument("--rem215-manifest", required=True)
    sp_post.add_argument("--skip-canonical-sha-check", action="store_true")
    sp_post.add_argument("--baseline-per-video-cache", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "describe-eval-protocol":
        payload = t044.sanitize_host_text_or_obj(describe_eval_protocol())
        if args.out:
            t044.atomic_write_json(Path(args.out), payload)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    if args.cmd == "run-post-eval":
        payload = run_post_eval_pipeline(
            train_out_dir=Path(args.train_out_dir),
            eval_out_dir=Path(args.eval_out_dir),
            t053_run_out_dir=Path(args.t053_run_out_dir),
            prior_embeds_npz=Path(args.prior_embeds_npz),
            seed42_npz_path=Path(args.seed42_npz),
            seed17_101_npz_path=Path(args.seed17_101_npz),
            d1_arrays_dir=Path(args.d1_arrays_dir),
            adapter_dir=Path(args.adapter_dir),
            splits_dir=Path(args.splits_dir),
            exclusion_manifest_path=Path(args.exclusion_manifest),
            rem215_manifest_path=Path(args.rem215_manifest),
            skip_canonical_sha_check=bool(args.skip_canonical_sha_check),
            baseline_per_video_cache=Path(args.baseline_per_video_cache) if args.baseline_per_video_cache else None,
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
