#!/usr/bin/env python3
"""T049 Exposure-Matched Policy Control Core & Group-Disjoint Evaluator (v1).

Minimal additive adapter over frozen `core_v1`, `core_v22`, and `t048_wp2_core`:
- Reuses immutable T048 Fit80/Probe40 caches, mismatch map, and 6 u256 warmup checkpoints.
- Executes ONLY B00M (l1_natural) and B01M (l1_typed) under `a0_matched_stage2_cont`
  on exact Stage3 ordered schedules (`K1=256, K2=128, K4=128`, `CONT_LINEAR_STEPS=32`).
- Evaluates all 18 endpoints (B00, B01, B00M, B01M, B10, B11 x seeds 17/42/101) across
  primary K4 windows and pre-declared secondary inference-only K1/K2 prefix windows.
"""

from __future__ import annotations

import copy
from pathlib import Path
import statistics
import sys
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t032_v3_ladder_core_v1 as core_v1  # noqa: E402
import stc_stage_a_t044_unified_trainer_core_v2_2 as core_v22  # noqa: E402
from stc_track_b_t048_wp2_transfer_core_v1 import (  # noqa: E402
    ARMS as T048_ARMS,
    BATCH_SIZE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_RNG_SEED,
    CAVEAT_3_VERBATIM,
    CHECKPOINT_INTERVAL,
    COARSENED_FRAMES,
    CONT_LR,
    CONT_LINEAR_STEPS,
    CONT_MIN_LR,
    CONT_UPDATES,
    GRAD_CLIP_NORM,
    HISTORY_CAP,
    HUBER_BETA,
    MIN_COS_NORM,
    SEEDS,
    WARMUP_UPDATES,
    WEIGHT_DECAY,
    atomic_torch_save,
    atomic_write_json,
    build_t048_matched_schedules,
    build_v3c_model_and_init,
    cosine_warmup_lr,
    load_wp2_tensor_store,
    materialize_wp2_batch,
    paired_group_bootstrap,
    set_opt_lr,
    sha256_file,
    sha256_json,
    verify_idx32_contract,
    verify_v3c_vs_v3b_sensitivity,
)

T049_CORE_SCHEMA = "stc-t049-matched-control-core-v1"
T049_CANON_MD_SHA256 = "ffa418f0c7edcfae7155b766fb90be5edf198bf272dac404efc0e2aac82c2208"

EXPECTED_STAGE3_SCHEDULE_SHA256: dict[str, str] = {
    "17": "83e69e20eca87d7a555a9056bbb9c77956a605cc6c1e210ef4400dc0c95211d4",
    "42": "fafeb5b241800a01aafc9c640e20d3e0e0710340adef360e05dbd71254b4e76e",
    "101": "a82f9e8c8017c8fd5807663da8f5546ec24ab9267274a193cf9313e0222047cb",
}

T049_ARMS: dict[str, dict[str, str]] = {
    "B00M": {"arm_id": "B00M", "text_variant": "l1_natural", "stage": "stage2_matched_tf", "cont_policy": "a0_matched_stage2_cont"},
    "B01M": {"arm_id": "B01M", "text_variant": "l1_typed", "stage": "stage2_matched_tf", "cont_policy": "a0_matched_stage2_cont"},
}

ALL_EVAL_ARMS: dict[str, dict[str, str]] = {
    **T048_ARMS,
    **T049_ARMS,
}

PRIMARY_EVAL_WINDOWS: dict[str, dict[str, Any]] = {
    "anchor_start_k4": {
        "name": "anchor_start_k4",
        "role": "primary",
        "k_horizon": 4,
        "prefix_ordinals": [0],
        "target_ordinals": [7, 15, 23, 31],
        "description": "Zero motion-history anchor z0 -> 4-step rollout [0->7->15->23->31]",
    },
    "prefix_warm_k4": {
        "name": "prefix_warm_k4",
        "role": "primary",
        "k_horizon": 4,
        "prefix_ordinals": [0, 2, 4],
        "target_ordinals": [10, 16, 22, 28],
        "description": "Causal history prefix [0,2,4] -> 4-step rollout [4->10->16->22->28]",
    },
}

SECONDARY_PREFIX_EVAL_WINDOWS: dict[str, dict[str, Any]] = {
    "anchor_start_k1": {
        "name": "anchor_start_k1",
        "role": "secondary_inference_only",
        "k_horizon": 1,
        "prefix_ordinals": [0],
        "target_ordinals": [7],
        "description": "Pre-declared K1 prefix of anchor_start_k4 [0->7]",
    },
    "anchor_start_k2": {
        "name": "anchor_start_k2",
        "role": "secondary_inference_only",
        "k_horizon": 2,
        "prefix_ordinals": [0],
        "target_ordinals": [7, 15],
        "description": "Pre-declared K2 prefix of anchor_start_k4 [0->7->15]",
    },
    "prefix_warm_k1": {
        "name": "prefix_warm_k1",
        "role": "secondary_inference_only",
        "k_horizon": 1,
        "prefix_ordinals": [0, 2, 4],
        "target_ordinals": [10],
        "description": "Pre-declared K1 prefix of prefix_warm_k4 [4->10]",
    },
    "prefix_warm_k2": {
        "name": "prefix_warm_k2",
        "role": "secondary_inference_only",
        "k_horizon": 2,
        "prefix_ordinals": [0, 2, 4],
        "target_ordinals": [10, 16],
        "description": "Pre-declared K2 prefix of prefix_warm_k4 [4->10->16]",
    },
}

ALL_EVAL_WINDOWS: dict[str, dict[str, Any]] = {
    **PRIMARY_EVAL_WINDOWS,
    **SECONDARY_PREFIX_EVAL_WINDOWS,
}


class T049Error(RuntimeError):
    """Fail-closed error in T049 matched control core."""


def build_t049_unit_roster(cont_updates: int = CONT_UPDATES) -> list[dict[str, Any]]:
    """Canonical ordered list of the 6 new T049 continuation units (B00M/B01M x 3 seeds = 3,072 updates)."""
    units: list[dict[str, Any]] = []
    for arm_id in ("B00M", "B01M"):
        spec = T049_ARMS[arm_id]
        for seed in SEEDS:
            units.append(
                {
                    "unit_id": f"cont_{arm_id}_s{seed}",
                    "phase": "cont",
                    "arm_id": arm_id,
                    "text_variant": spec["text_variant"],
                    "stage": spec["stage"],
                    "schedule_key": "stage3",
                    "arm_policy": spec["cont_policy"],
                    "seed": int(seed),
                    "total_updates": int(cont_updates),
                    "parent_unit_id": f"warmup_{spec['text_variant']}_s{seed}",
                }
            )
    return units


def audit_stage3_schedule_and_exposures(
    sched_bundle: Mapping[str, Any],
    *,
    expected_hashes: Mapping[str, str] = EXPECTED_STAGE3_SCHEDULE_SHA256,
    check_expected_hashes: bool = True,
) -> dict[str, Any]:
    """Verify exact ordered Stage3 schedule hashes and compute exact transition exposure counts."""
    audit_by_seed = sched_bundle.get("audit_by_seed", {})
    schedules_by_seed = sched_bundle.get("schedules_by_seed", {})
    by_seed_out: dict[str, Any] = {}
    total_exposures_all_units = 0

    for seed in SEEDS:
        skey = str(seed)
        if skey not in audit_by_seed or skey not in schedules_by_seed:
            raise T049Error(f"Missing seed={skey} in schedule bundle")
        actual_sha = str(audit_by_seed[skey]["stage3_sha256"])
        if actual_sha != sha256_json(schedules_by_seed[skey]["stage3"]):
            raise T049Error(f"Corrupt stage3_sha256 for seed={skey}")
        if check_expected_hashes:
            exp_sha = str(expected_hashes[skey])
            if actual_sha != exp_sha:
                raise T049Error(f"Stage3 schedule SHA mismatch for seed={skey}: {actual_sha} != {exp_sha}")

        s3_steps = schedules_by_seed[skey]["stage3"]
        k_update_counts: dict[int, int] = {}
        k_transition_counts: dict[int, int] = {}
        exposures_per_unit = 0
        ordered_clip_steps: list[list[str]] = []

        for step_idx, step_specs in enumerate(s3_steps):
            if not step_specs:
                raise T049Error(f"Empty batch at seed={skey} step={step_idx}")
            k_vals = {int(sp["k_steps"]) for sp in step_specs}
            if len(k_vals) != 1:
                raise T049Error(f"Mixed k_steps inside step={step_idx} seed={skey}: {k_vals}")
            k_val = next(iter(k_vals))
            for sp in step_specs:
                if len(sp["target_ordinals"]) != k_val or len(sp["transitions_coords"]) != k_val:
                    raise T049Error(f"Malformed target/coords length at seed={skey} step={step_idx}")
                if not sp["prefix_ordinals"] or int(sp["start_ordinal"]) != int(sp["prefix_ordinals"][-1]):
                    raise T049Error(f"Malformed prefix_ordinals at seed={skey} step={step_idx}")
            step_exp = len(step_specs) * k_val
            exposures_per_unit += step_exp
            k_update_counts[k_val] = k_update_counts.get(k_val, 0) + 1
            k_transition_counts[k_val] = k_transition_counts.get(k_val, 0) + step_exp
            ordered_clip_steps.append([str(sp["id_movi"]) for sp in step_specs])

        # Each seed runs for B00M and B01M (2 units per seed)
        total_exposures_all_units += 2 * exposures_per_unit
        by_seed_out[skey] = {
            "stage3_sha256": actual_sha,
            "stage3_sha256_matched_t048": (actual_sha == expected_hashes.get(skey)) if check_expected_hashes else None,
            "updates_per_unit": len(s3_steps),
            "transition_exposures_per_unit": exposures_per_unit,
            "k_update_counts": {str(k): v for k, v in sorted(k_update_counts.items())},
            "k_transition_exposures": {str(k): v for k, v in sorted(k_transition_counts.items())},
            "ordered_batches_sha256": sha256_json(ordered_clip_steps),
        }

    return {
        "schema_version": "stc-t049-schedule-exposure-audit-v1",
        "matched_t048_expected_hashes": bool(check_expected_hashes),
        "total_planned_logical_updates_6_units": sum(v["updates_per_unit"] * 2 for v in by_seed_out.values()),
        "total_planned_transition_exposures_6_units": total_exposures_all_units,
        "by_seed": by_seed_out,
    }


def verify_t048_immutable_assets(
    t048_unit_receipts_path: Path,
    t048_units_dir: Path,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification of all 18 preserved T048 checkpoints (6 u256 warmups + 12 endpoints)."""
    receipts_raw = json_load_strict_dict_or_list(t048_unit_receipts_path)
    units_list = receipts_raw if isinstance(receipts_raw, list) else receipts_raw.get("units", receipts_raw.get("unit_receipts", []))
    if len(units_list) != 18:
        raise T049Error(f"Expected 18 T048 unit receipts, got {len(units_list)}")

    verified_rows: list[dict[str, Any]] = []
    warmup_count = 0
    cont_count = 0
    for rec in units_list:
        uid = str(rec["unit_id"])
        expected_sha = str(rec["model_final_sha256"])
        model_pt = t048_units_dir / uid / "model_final.pt"
        comp_json = t048_units_dir / uid / f"completed_{uid}.json"
        if not model_pt.is_file() or not comp_json.is_file():
            raise T049Error(f"Missing immutable T048 asset for unit {uid}")
        actual_sha = sha256_file(model_pt)
        if actual_sha != expected_sha:
            raise T049Error(f"T048 checkpoint SHA256 mismatch on {uid}: {actual_sha} != {expected_sha}")
        comp_doc = json_load_strict_dict_or_list(comp_json)
        if str(comp_doc.get("model_final_sha256")) != expected_sha or comp_doc.get("completed") is not True:
            raise T049Error(f"Corrupt T048 completion receipt for {uid}")
        if rec["phase"] == "warmup":
            warmup_count += 1
        elif rec["phase"] == "cont":
            cont_count += 1
        verified_rows.append(
            {
                "unit_id": uid,
                "phase": str(rec["phase"]),
                "arm_id": str(rec["arm_id"]),
                "text_variant": str(rec["text_variant"]),
                "seed": int(rec["seed"]),
                "bytes": int(model_pt.stat().st_size),
                "model_final_sha256": actual_sha,
                "verified": True,
            }
        )

    if warmup_count != 6 or cont_count != 12:
        raise T049Error(f"Unexpected T048 warmup/cont split: {warmup_count}/{cont_count}")

    return {
        "schema_version": "stc-t049-parent-checkpoint-audit-v1",
        "verified_total": len(verified_rows),
        "verified_warmups_u256": warmup_count,
        "verified_t048_endpoints": cont_count,
        "units": verified_rows,
    }


def json_load_strict_dict_or_list(path: Path) -> Any:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def verify_t049_tf_vs_stage3_mechanics(seed: int = 17, *, device: str = "cpu") -> dict[str, Any]:
    """Prove TF (`a0_matched_stage2_cont`) vs Stage3 (`a1_stage3_detached_closed_loop`) semantics & K1 parity."""
    dev = torch.device(device)
    base_model, _ = build_v3c_model_and_init(seed)
    base_sd = copy.deepcopy(base_model.state_dict())

    torch.manual_seed(seed + 4900)
    vis = torch.randn((2, 32, 1280), dtype=torch.float32) * 0.25
    pri = torch.randn((2, 1, 1280), dtype=torch.float32) * 0.25
    th = torch.randn((2, 1, 77, 1280), dtype=torch.float32) * 0.25
    tm = torch.ones((2, 1, 77), dtype=torch.bool)
    tm[:, :, 18:] = False

    def _make_batch(k_steps: int) -> list[dict[str, Any]]:
        out_items: list[dict[str, Any]] = []
        for b in range(2):
            sp = core_v22._sample_t044_rollout_item(
                f"synth_clip_{b}",
                list(range(COARSENED_FRAMES)),
                k_steps=k_steps,
                step_offset=256 + k_steps + b,
                item_idx=b,
                seed=seed,
                history_cap=HISTORY_CAP,
            )
            item = core_v22.build_rollout_item_tensors(sp, image_f32=vis[b], unclip_f32=pri[b], text_hidden_f32=th[b])
            item["causal_prefix_inputs"]["text_valid_mask"] = tm[b].clone()
            out_items.append(item)
        return out_items

    # 1. K=1 strict equivalence (loss, gradients, updated weights)
    batch_k1 = _make_batch(1)
    step_results_k1: dict[str, dict[str, Any]] = {}
    for pol in ("a0_matched_stage2_cont", "a1_stage3_detached_closed_loop"):
        m, _ = build_v3c_model_and_init(seed)
        m.load_state_dict(copy.deepcopy(base_sd))
        m.to(dev)
        opt, _, active_p = core_v22.create_t044_adamw(m, head_mode="local_only", lr=CONT_LR, weight_decay=WEIGHT_DECAY)
        torch.manual_seed(seed + 777)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed + 777)
        res = core_v22.run_unified_training_step(
            m,
            opt,
            active_p,
            batch_k1,
            arm_policy=pol,
            head_mode="local_only",
            anchor_param="hold_relative",
            history_cap=HISTORY_CAP,
            huber_beta=HUBER_BETA,
            clip_grad_norm=GRAD_CLIP_NORM,
            device=dev,
        )
        grads = {n: p.grad.detach().cpu().clone() for n, p in m.named_parameters() if p.grad is not None}
        weights = {n: p.detach().cpu().clone() for n, p in m.named_parameters()}
        step_results_k1[pol] = {"loss": float(res["loss"]), "grads": grads, "weights": weights}

    k1_loss_diff = abs(
        step_results_k1["a0_matched_stage2_cont"]["loss"]
        - step_results_k1["a1_stage3_detached_closed_loop"]["loss"]
    )
    k1_grad_diff = max(
        float((g - step_results_k1["a1_stage3_detached_closed_loop"]["grads"][n]).abs().max().item())
        for n, g in step_results_k1["a0_matched_stage2_cont"]["grads"].items()
    )
    k1_weight_diff = max(
        float((w - step_results_k1["a1_stage3_detached_closed_loop"]["weights"][n]).abs().max().item())
        for n, w in step_results_k1["a0_matched_stage2_cont"]["weights"].items()
    )
    if k1_loss_diff > 1e-7 or k1_grad_diff > 1e-7 or k1_weight_diff > 1e-7:
        raise T049Error(f"K=1 equivalence failed: loss={k1_loss_diff}, grad={k1_grad_diff}, wt={k1_weight_diff}")

    # 2. K=2 and K=4 input-state, detached-history, and loss-reduction audit
    k_mechanics: dict[str, Any] = {}
    for k_val in (2, 4):
        batch_k = _make_batch(k_val)
        col = core_v22._collate_rollout_batch(batch_k, device=dev)
        true_cur_seq = col["true_step_current_latents_proxy"]
        tgt_proxy = col["target_latents_proxy"]

        seen_inputs: dict[str, list[dict[str, Any]]] = {}
        losses_by_pol: dict[str, float] = {}
        manual_loss_diffs: dict[str, float] = {}
        sem_grad_counts: dict[str, int] = {}

        for pol in ("a0_matched_stage2_cont", "a1_stage3_detached_closed_loop"):
            m, _ = build_v3c_model_and_init(seed)
            m.load_state_dict(copy.deepcopy(base_sd))
            m.to(dev).eval()
            recorded: list[dict[str, Any]] = []
            orig_forward = m.forward

            def _hooked_forward(*args: Any, **kwargs: Any) -> Any:
                hl = kwargs["history_latents"]
                hm = kwargs["history_valid_mask"]
                last_hist = torch.stack([hl[i, hm[i].nonzero(as_tuple=True)[0][-1]].detach().clone() for i in range(hl.size(0))], dim=0)
                out = orig_forward(*args, **kwargs)
                recorded.append(
                    {
                        "current_latent": kwargs["current_latent"].detach().clone(),
                        "current_requires_grad": bool(kwargs["current_latent"].requires_grad),
                        "last_history_latent": last_hist,
                        "history_requires_grad": bool(hl.requires_grad),
                        "delta_local": out["delta_local"].detach().clone(),
                    }
                )
                return out

            m.forward = _hooked_forward  # type: ignore[method-assign]
            fwd = core_v22.run_unified_forward_rollout(
                m,
                batch_k,
                arm_policy=pol,
                head_mode="local_only",
                anchor_param="hold_relative",
                history_cap=HISTORY_CAP,
                huber_beta=HUBER_BETA,
                device=dev,
            )
            m.forward = orig_forward  # type: ignore[method-assign]
            if len(recorded) != k_val:
                raise T049Error(f"Expected {k_val} forward calls, got {len(recorded)}")

            # Verify input state + history provenance at every rollout step
            for step_i in range(k_val):
                cur_in = recorded[step_i]["current_latent"]
                if pol == "a0_matched_stage2_cont":
                    cur_err = float((cur_in - true_cur_seq[:, step_i, :]).abs().max().item())
                    if cur_err > 1e-6:
                        raise T049Error(f"TF K={k_val} step={step_i} current_latent != GT proxy ({cur_err})")
                    if step_i > 0:
                        hist_err = float((recorded[step_i]["last_history_latent"] - tgt_proxy[:, step_i - 1, :]).abs().max().item())
                        if hist_err > 1e-6:
                            raise T049Error(f"TF K={k_val} step={step_i} history != prev GT target ({hist_err})")
                else:
                    if step_i > 0:
                        prev_pred = recorded[step_i - 1]["current_latent"] + recorded[step_i - 1]["delta_local"]
                        prev_pred_err = float((cur_in - prev_pred).abs().max().item())
                        gt_diff = float((cur_in - true_cur_seq[:, step_i, :]).abs().max().item())
                        hist_err = float((recorded[step_i]["last_history_latent"] - prev_pred).abs().max().item())
                        if prev_pred_err > 1e-6 or hist_err > 1e-6 or gt_diff <= 1e-5:
                            raise T049Error(
                                f"Stage3 K={k_val} step={step_i} detached state invalid: pred_err={prev_pred_err}, hist_err={hist_err}, gt_diff={gt_diff}"
                            )
                    if recorded[step_i]["current_requires_grad"] or recorded[step_i]["history_requires_grad"]:
                        raise T049Error(f"Stage3 K={k_val} step={step_i} leaked autograd graph through detached history")

            # Independent manual SmoothL1 reduction check (mean over D=1280 -> item-mean over K -> batch-mean over B)
            item_losses = []
            for b in range(2):
                k_losses = []
                for step_i in range(k_val):
                    pred_d = recorded[step_i]["delta_local"][b]
                    if pol == "a0_matched_stage2_cont":
                        tgt_d = col["true_step_delta_local"][b, step_i]
                    else:
                        tgt_d = tgt_proxy[b, step_i] - recorded[step_i]["current_latent"][b]
                    k_losses.append(F.smooth_l1_loss(pred_d, tgt_d, reduction="mean", beta=HUBER_BETA))
                item_losses.append(torch.stack(k_losses).mean())
            manual_loss = float(torch.stack(item_losses).mean().item())
            manual_loss_diff = abs(manual_loss - float(fwd["loss"].item()))
            if manual_loss_diff > 1e-6:
                raise T049Error(f"Reduction mismatch for {pol} K={k_val}: {manual_loss_diff}")

            # Verify semantic gradients + inactive heads zero-frozen during full training step
            m.train()
            opt, _, active_p = core_v22.create_t044_adamw(m, head_mode="local_only", lr=CONT_LR, weight_decay=WEIGHT_DECAY)
            opt.zero_grad(set_to_none=True)
            fwd_tr = core_v22.run_unified_forward_rollout(
                m, batch_k, arm_policy=pol, head_mode="local_only", anchor_param="hold_relative",
                history_cap=HISTORY_CAP, huber_beta=HUBER_BETA, device=dev,
            )
            fwd_tr["loss"].backward()
            core_v22.verify_inactive_heads_frozen(m, head_mode="local_only", check_zero=True)
            s_grads = [
                float(p.grad.abs().max().item())
                for n, p in m.named_parameters()
                if p.grad is not None and any(tok in n for tok in ("text_", "semantic", "cross_attn", "context"))
            ]
            if not s_grads or max(s_grads) <= 0.0:
                raise T049Error(f"Missing semantic gradients for {pol} K={k_val}")

            seen_inputs[pol] = recorded
            losses_by_pol[pol] = float(fwd["loss"].item())
            manual_loss_diffs[pol] = manual_loss_diff
            sem_grad_counts[pol] = len(s_grads)

        k_mechanics[f"K{k_val}"] = {
            "tf_uses_gt_current_and_history": True,
            "stage3_uses_detached_generated_current_and_history": True,
            "manual_reduction_max_abs_diff": max(manual_loss_diffs.values()),
            "semantic_grad_counts": sem_grad_counts,
            "inactive_heads_zero_frozen": True,
        }

    return {
        "schema_version": "stc-t049-tf-vs-stage3-mechanics-v1",
        "ok": True,
        "device": str(dev),
        "k1_equivalence": {
            "loss_abs_diff": k1_loss_diff,
            "grad_max_abs_diff": k1_grad_diff,
            "post_step_weight_max_abs_diff": k1_weight_diff,
        },
        "multistep_mechanics": k_mechanics,
    }


def evaluate_model_on_probe_windows(
    model: torch.nn.Module,
    *,
    arm_id: str,
    seed: int,
    text_variant: str,
    tensor_store: Mapping[str, Mapping[str, Any]],
    mismatch_map: Mapping[str, Any],
    device: torch.device,
    eval_windows: Mapping[str, Mapping[str, Any]] = ALL_EVAL_WINDOWS,
) -> list[dict[str, Any]]:
    """Evaluate one trained checkpoint on all 40 Probe clips across declared windows (exact T048 estimator)."""
    if arm_id not in ALL_EVAL_ARMS:
        raise T049Error(f"Unknown eval arm_id={arm_id!r}")
    model.to(device).eval()
    fit_moving = [r for r in tensor_store.values() if r["cohort_bucket"] != "probe" and not r["is_static_counterfactual"]]
    probe_clips = sorted((r for r in tensor_store.values() if r["cohort_bucket"] == "probe"), key=lambda r: r["sample_id"])
    donor_by_sid = {str(e["sample_id"]): str(e["donor_sample_id"]) for e in mismatch_map["entries"]}

    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for w_name, w_spec in eval_windows.items():
            pref_ords: list[int] = list(w_spec["prefix_ordinals"])
            tgt_ords: list[int] = list(w_spec["target_ordinals"])
            start_ord = pref_ords[-1]

            fit_disps = [r["vis_32"][tgt_ords[-1]] - r["vis_32"][start_ord] for r in fit_moving]
            mean_fit_disp = torch.stack(fit_disps, dim=0).mean(dim=0).to(device)
            mean_fit_norm = float(torch.linalg.vector_norm(mean_fit_disp).item())

            for clip in probe_clips:
                sid = str(clip["sample_id"])
                donor_sid = donor_by_sid[sid]
                donor_clip = tensor_store[donor_sid]

                e0 = clip["vis_32"][0:1].to(device)
                z0 = clip["prior"].to(device)
                pref_proxy = (z0 + (clip["vis_32"][pref_ords].to(device) - e0)).unsqueeze(0)
                pref_prog = torch.tensor([[float(o) / float(COARSENED_FRAMES - 1) for o in pref_ords]], dtype=torch.float32, device=device)
                pref_mask = torch.ones((1, len(pref_ords)), dtype=torch.bool, device=device)
                cur_start = pref_proxy[:, -1, :]

                tgt_proxy_seq = z0 + (clip["vis_32"][tgt_ords].to(device) - e0)
                gt_cum_disp = tgt_proxy_seq[-1] - cur_start[0]
                gt_disp_norm = float(torch.linalg.vector_norm(gt_cum_disp).item())

                def _rollout_with_text(th: torch.Tensor, tm: torch.Tensor) -> torch.Tensor:
                    h_lat, h_prog, h_mask = pref_proxy.clone(), pref_prog.clone(), pref_mask.clone()
                    cur_l = cur_start.clone()
                    c_ord = start_ord
                    preds: list[torch.Tensor] = []
                    for t_ord in tgt_ords:
                        coords = core_v1.schedule_coords_5tuple(COARSENED_FRAMES, c_ord, t_ord)
                        tr_t = torch.tensor([coords], dtype=torch.float32, device=device)
                        out = model(
                            anchor_latent=z0,
                            current_latent=cur_l,
                            history_latents=h_lat,
                            history_progress=h_prog,
                            history_valid_mask=h_mask,
                            text_hidden_states=th,
                            text_valid_mask=tm,
                            transition=tr_t,
                            mode="local",
                            anchor_param="hold_relative",
                        )
                        nxt = cur_l + out["delta_local"]
                        preds.append(nxt[0])
                        h_lat, h_prog, h_mask = core_v22._append_capped_history(
                            h_lat, h_prog, h_mask, nxt, torch.tensor([float(t_ord) / float(COARSENED_FRAMES - 1)], dtype=torch.float32, device=device), history_cap=HISTORY_CAP
                        )
                        cur_l = nxt
                        c_ord = t_ord
                    return torch.stack(preds, dim=0)

                txt_corr = clip["texts"][text_variant]
                txt_wrong = donor_clip["texts"][text_variant]
                pred_corr = _rollout_with_text(txt_corr["hidden"].to(device), txt_corr["mask"].to(device))
                pred_wrong = _rollout_with_text(txt_wrong["hidden"].to(device), txt_wrong["mask"].to(device))

                sl1_corr = float(F.smooth_l1_loss(pred_corr, tgt_proxy_seq, reduction="mean", beta=HUBER_BETA).item())
                sl1_wrong = float(F.smooth_l1_loss(pred_wrong, tgt_proxy_seq, reduction="mean", beta=HUBER_BETA).item())
                pers_seq = cur_start.expand(len(tgt_ords), -1)
                sl1_pers = float(F.smooth_l1_loss(pers_seq, tgt_proxy_seq, reduction="mean", beta=HUBER_BETA).item())

                disp_corr = pred_corr[-1] - cur_start[0]
                disp_wrong = pred_wrong[-1] - cur_start[0]
                norm_corr = float(torch.linalg.vector_norm(disp_corr).item())
                norm_wrong = float(torch.linalg.vector_norm(disp_wrong).item())

                def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
                    na = float(torch.linalg.vector_norm(a).item())
                    nb = float(torch.linalg.vector_norm(b).item())
                    if na <= MIN_COS_NORM or nb <= MIN_COS_NORM:
                        return 0.0
                    return float(torch.dot(a, b).item() / (na * nb))

                cos_corr = _cos(disp_corr, gt_cum_disp)
                cos_wrong = _cos(disp_wrong, gt_cum_disp)
                cos_mean_fit = _cos(mean_fit_disp, gt_cum_disp)
                cos_corr_vs_wrong = _cos(disp_corr, disp_wrong)

                step_cos_list: list[float] = []
                prev_gt = cur_start[0]
                prev_pr = cur_start[0]
                for k_i in range(len(tgt_ords)):
                    step_cos_list.append(_cos(pred_corr[k_i] - prev_pr, tgt_proxy_seq[k_i] - prev_gt))
                    prev_pr = pred_corr[k_i]
                    prev_gt = tgt_proxy_seq[k_i]

                mag_ratio = float(norm_corr / max(gt_disp_norm, MIN_COS_NORM))
                mag_mae = float(abs(norm_corr - gt_disp_norm))

                rows.append(
                    {
                        "arm_id": arm_id,
                        "text_variant": text_variant,
                        "stage": ALL_EVAL_ARMS[arm_id]["stage"],
                        "seed": int(seed),
                        "window": w_name,
                        "sample_id": sid,
                        "group_id": str(clip["group_id"]),
                        "role": str(clip["role"]),
                        "is_static_counterfactual": bool(clip["is_static_counterfactual"]),
                        "donor_sample_id": donor_sid,
                        "gt_disp_norm": gt_disp_norm,
                        "pred_disp_norm_correct": norm_corr,
                        "pred_disp_norm_wrong": norm_wrong,
                        "mean_fit_disp_norm": mean_fit_norm,
                        "sl1_correct": sl1_corr,
                        "sl1_wrong": sl1_wrong,
                        "sl1_persistence": sl1_pers,
                        "dir_cos_correct": cos_corr,
                        "dir_cos_wrong": cos_wrong,
                        "dir_cos_mean_fit": cos_mean_fit,
                        "spec_cos_diff": float(cos_corr - cos_wrong),
                        "pred_correct_vs_wrong_cos": cos_corr_vs_wrong,
                        "step_dir_cos_mean": float(statistics.mean(step_cos_list)),
                        "mag_ratio_correct": mag_ratio,
                        "mag_mae_correct": mag_mae,
                    }
                )
    return rows


def compute_t049_probe_statistics(
    per_clip_rows: Sequence[Mapping[str, Any]],
    *,
    window: str = "anchor_start_k4",
) -> dict[str, Any]:
    """Compute 6-arm metrics, corrected matched policy contrasts, interactions, and exploratory package contrasts."""
    w_rows = [r for r in per_clip_rows if r["window"] == window]
    arms_present = [a for a in ("B00", "B01", "B00M", "B01M", "B10", "B11") if any(r["arm_id"] == a for r in w_rows)]
    probe_groups = sorted(set(str(r["group_id"]) for r in w_rows))

    arm_seed_metrics: dict[str, dict[str, Any]] = {}
    for arm_id in arms_present:
        arm_seed_metrics[arm_id] = {}
        for seed in SEEDS:
            sub = [r for r in w_rows if r["arm_id"] == arm_id and int(r["seed"]) == seed]
            mov = [r for r in sub if not r["is_static_counterfactual"]]
            sta = [r for r in sub if r["is_static_counterfactual"]]
            arm_seed_metrics[arm_id][str(seed)] = {
                "all_40_sl1_correct": float(statistics.mean(r["sl1_correct"] for r in sub)),
                "all_40_sl1_persistence": float(statistics.mean(r["sl1_persistence"] for r in sub)),
                "all_40_sl1_delta_vs_persistence": float(statistics.mean(r["sl1_correct"] - r["sl1_persistence"] for r in sub)),
                "moving_32_dir_cos_correct": float(statistics.mean(r["dir_cos_correct"] for r in mov)),
                "moving_32_dir_cos_wrong": float(statistics.mean(r["dir_cos_wrong"] for r in mov)),
                "moving_32_dir_cos_mean_fit": float(statistics.mean(r["dir_cos_mean_fit"] for r in mov)),
                "moving_32_spec_cos_diff": float(statistics.mean(r["spec_cos_diff"] for r in mov)),
                "moving_32_pred_correct_vs_wrong_cos": float(statistics.mean(r["pred_correct_vs_wrong_cos"] for r in mov)),
                "moving_32_step_dir_cos_mean": float(statistics.mean(r["step_dir_cos_mean"] for r in mov)),
                "moving_32_mag_ratio_correct": float(statistics.mean(r["mag_ratio_correct"] for r in mov)),
                "moving_32_mag_mae_correct": float(statistics.mean(r["mag_mae_correct"] for r in mov)),
                "moving_32_sl1_correct": float(statistics.mean(r["sl1_correct"] for r in mov)),
                "moving_32_sl1_persistence": float(statistics.mean(r["sl1_persistence"] for r in mov)),
                "static_8_gt_disp_norm_mean": float(statistics.mean(r["gt_disp_norm"] for r in sta)),
                "static_8_pred_norm_correct": float(statistics.mean(r["pred_disp_norm_correct"] for r in sta)),
                "static_8_pred_norm_false_motion": float(statistics.mean(r["pred_disp_norm_wrong"] for r in sta)),
                "static_8_false_motion_excess_norm": float(statistics.mean(r["pred_disp_norm_wrong"] - r["pred_disp_norm_correct"] for r in sta)),
                "static_8_sl1_correct": float(statistics.mean(r["sl1_correct"] for r in sta)),
                "static_8_sl1_persistence": float(statistics.mean(r["sl1_persistence"] for r in sta)),
            }

    def _grp_val(arm_id: str, seed: int, gid: str, field: str, stratum: str) -> float:
        vals = [
            float(r[field])
            for r in w_rows
            if r["arm_id"] == arm_id
            and int(r["seed"]) == seed
            and r["group_id"] == gid
            and (
                stratum == "all"
                or (stratum == "moving" and not r["is_static_counterfactual"])
                or (stratum == "static" and bool(r["is_static_counterfactual"]))
            )
        ]
        return float(statistics.mean(vals))

    def _contrast(metric_name: str, fn_grp: Any, *, favorable_sign: str) -> dict[str, Any]:
        per_group = [float(statistics.mean(fn_grp(gid, s) for s in SEEDS)) for gid in probe_groups]
        boot = paired_group_bootstrap(per_group, n_resamples=BOOTSTRAP_RESAMPLES, rng_seed=BOOTSTRAP_RNG_SEED)
        per_seed = {str(s): float(statistics.mean(fn_grp(gid, s) for gid in probe_groups)) for s in SEEDS}
        if favorable_sign == "gt0":
            seed_signs = all(v > 0.0 for v in per_seed.values())
        elif favorable_sign == "lt0":
            seed_signs = all(v < 0.0 for v in per_seed.values())
        else:
            seed_signs = all(v > 0.0 for v in per_seed.values()) or all(v < 0.0 for v in per_seed.values())
        return {
            "metric": metric_name,
            "favorable_sign": favorable_sign,
            "bootstrap": boot,
            "per_group_values": dict(zip(probe_groups, per_group)),
            "per_seed_means": per_seed,
            "all_3_seeds_same_favorable_sign": bool(seed_signs),
        }

    matched_contrasts: dict[str, Any] = {}
    if all(a in arms_present for a in ("B10", "B11")):
        matched_contrasts["typed_vs_natural_stage3_dir_cos"] = _contrast(
            "dir_cos(B11 - B10) on Probe moving",
            lambda g, s: _grp_val("B11", s, g, "dir_cos_correct", "moving") - _grp_val("B10", s, g, "dir_cos_correct", "moving"),
            favorable_sign="gt0",
        )
    if all(a in arms_present for a in ("B00M", "B01M", "B10", "B11")):
        matched_contrasts.update({
            "stage3_vs_stage2_matched_natural_dir_cos": _contrast(
                "dir_cos(B10 - B00M) on Probe moving",
                lambda g, s: _grp_val("B10", s, g, "dir_cos_correct", "moving") - _grp_val("B00M", s, g, "dir_cos_correct", "moving"),
                favorable_sign="gt0",
            ),
            "stage3_vs_stage2_matched_typed_dir_cos": _contrast(
                "dir_cos(B11 - B01M) on Probe moving",
                lambda g, s: _grp_val("B11", s, g, "dir_cos_correct", "moving") - _grp_val("B01M", s, g, "dir_cos_correct", "moving"),
                favorable_sign="gt0",
            ),
            "typed_vs_natural_stage2_matched_dir_cos": _contrast(
                "dir_cos(B01M - B00M) on Probe moving",
                lambda g, s: _grp_val("B01M", s, g, "dir_cos_correct", "moving") - _grp_val("B00M", s, g, "dir_cos_correct", "moving"),
                favorable_sign="gt0",
            ),
            "factorial_interaction_matched_dir_cos": _contrast(
                "(B11 - B01M) - (B10 - B00M) dir_cos on Probe moving",
                lambda g, s: (_grp_val("B11", s, g, "dir_cos_correct", "moving") - _grp_val("B01M", s, g, "dir_cos_correct", "moving"))
                - (_grp_val("B10", s, g, "dir_cos_correct", "moving") - _grp_val("B00M", s, g, "dir_cos_correct", "moving")),
                favorable_sign="two_sided",
            ),
            "factorial_interaction_matched_sl1": _contrast(
                "(B11 - B01M) - (B10 - B00M) SL1 on Probe all40",
                lambda g, s: (_grp_val("B11", s, g, "sl1_correct", "all") - _grp_val("B01M", s, g, "sl1_correct", "all"))
                - (_grp_val("B10", s, g, "sl1_correct", "all") - _grp_val("B00M", s, g, "sl1_correct", "all")),
                favorable_sign="two_sided",
            ),
            "stage3_vs_stage2_matched_natural_sl1": _contrast(
                "SL1(B10 - B00M) on Probe all40",
                lambda g, s: _grp_val("B10", s, g, "sl1_correct", "all") - _grp_val("B00M", s, g, "sl1_correct", "all"),
                favorable_sign="lt0",
            ),
            "stage3_vs_stage2_matched_typed_sl1": _contrast(
                "SL1(B11 - B01M) on Probe all40",
                lambda g, s: _grp_val("B11", s, g, "sl1_correct", "all") - _grp_val("B01M", s, g, "sl1_correct", "all"),
                favorable_sign="lt0",
            ),
            "stage3_vs_stage2_matched_natural_spec": _contrast(
                "spec(B10 - B00M) on Probe moving",
                lambda g, s: _grp_val("B10", s, g, "spec_cos_diff", "moving") - _grp_val("B00M", s, g, "spec_cos_diff", "moving"),
                favorable_sign="gt0",
            ),
            "stage3_vs_stage2_matched_typed_spec": _contrast(
                "spec(B11 - B01M) on Probe moving",
                lambda g, s: _grp_val("B11", s, g, "spec_cos_diff", "moving") - _grp_val("B01M", s, g, "spec_cos_diff", "moving"),
                favorable_sign="gt0",
            ),
            "stage3_vs_stage2_matched_natural_mag_ratio": _contrast(
                "mag_ratio(B10 - B00M) on Probe moving",
                lambda g, s: _grp_val("B10", s, g, "mag_ratio_correct", "moving") - _grp_val("B00M", s, g, "mag_ratio_correct", "moving"),
                favorable_sign="two_sided",
            ),
            "stage3_vs_stage2_matched_typed_mag_ratio": _contrast(
                "mag_ratio(B11 - B01M) on Probe moving",
                lambda g, s: _grp_val("B11", s, g, "mag_ratio_correct", "moving") - _grp_val("B01M", s, g, "mag_ratio_correct", "moving"),
                favorable_sign="two_sided",
            ),
            "stage3_vs_stage2_matched_natural_static_norm": _contrast(
                "static_pred_norm(B10 - B00M) on Probe static",
                lambda g, s: _grp_val("B10", s, g, "pred_disp_norm_correct", "static") - _grp_val("B00M", s, g, "pred_disp_norm_correct", "static"),
                favorable_sign="lt0",
            ),
            "stage3_vs_stage2_matched_typed_static_norm": _contrast(
                "static_pred_norm(B11 - B01M) on Probe static",
                lambda g, s: _grp_val("B11", s, g, "pred_disp_norm_correct", "static") - _grp_val("B01M", s, g, "pred_disp_norm_correct", "static"),
                favorable_sign="lt0",
            ),
            "stage3_vs_stage2_matched_natural_static_excess": _contrast(
                "static_wrong_minus_correct_excess(B10 - B00M) on Probe static",
                lambda g, s: (_grp_val("B10", s, g, "pred_disp_norm_wrong", "static") - _grp_val("B10", s, g, "pred_disp_norm_correct", "static"))
                - (_grp_val("B00M", s, g, "pred_disp_norm_wrong", "static") - _grp_val("B00M", s, g, "pred_disp_norm_correct", "static")),
                favorable_sign="lt0",
            ),
            "stage3_vs_stage2_matched_typed_static_excess": _contrast(
                "static_wrong_minus_correct_excess(B11 - B01M) on Probe static",
                lambda g, s: (_grp_val("B11", s, g, "pred_disp_norm_wrong", "static") - _grp_val("B11", s, g, "pred_disp_norm_correct", "static"))
                - (_grp_val("B01M", s, g, "pred_disp_norm_wrong", "static") - _grp_val("B01M", s, g, "pred_disp_norm_correct", "static")),
                favorable_sign="lt0",
            ),
        })

    for arm_id in arms_present:
        matched_contrasts[f"{arm_id}_vs_train_mean_dir_cos"] = _contrast(
            f"{arm_id} (correct - fit_mean_baseline) dir_cos on Probe moving",
            lambda g, s, a=arm_id: _grp_val(a, s, g, "dir_cos_correct", "moving") - _grp_val(a, s, g, "dir_cos_mean_fit", "moving"),
            favorable_sign="gt0",
        )
        matched_contrasts[f"{arm_id}_specificity_correct_minus_wrong_cos"] = _contrast(
            f"{arm_id} (correct - wrong caption) dir_cos on Probe moving",
            lambda g, s, a=arm_id: _grp_val(a, s, g, "dir_cos_correct", "moving") - _grp_val(a, s, g, "dir_cos_wrong", "moving"),
            favorable_sign="gt0",
        )
        matched_contrasts[f"{arm_id}_sl1_vs_persistence"] = _contrast(
            f"{arm_id} (model_sl1 - persistence_sl1) on Probe all40",
            lambda g, s, a=arm_id: _grp_val(a, s, g, "sl1_correct", "all") - _grp_val(a, s, g, "sl1_persistence", "all"),
            favorable_sign="lt0",
        )

    exploratory_contrasts: dict[str, Any] = {}
    if all(a in arms_present for a in ("B00", "B01", "B00M", "B01M", "B10", "B11")):
        exploratory_contrasts.update({
            "exposure_only_natural_B00M_minus_B00_dir_cos": _contrast(
                "dir_cos(B00M - B00) TF K1/2/4 vs K1-only package delta",
                lambda g, s: _grp_val("B00M", s, g, "dir_cos_correct", "moving") - _grp_val("B00", s, g, "dir_cos_correct", "moving"),
                favorable_sign="two_sided",
            ),
            "exposure_only_typed_B01M_minus_B01_dir_cos": _contrast(
                "dir_cos(B01M - B01) TF K1/2/4 vs K1-only package delta",
                lambda g, s: _grp_val("B01M", s, g, "dir_cos_correct", "moving") - _grp_val("B01", s, g, "dir_cos_correct", "moving"),
                favorable_sign="two_sided",
            ),
            "exposure_only_natural_B00M_minus_B00_sl1": _contrast(
                "SL1(B00M - B00) TF K1/2/4 vs K1-only package delta",
                lambda g, s: _grp_val("B00M", s, g, "sl1_correct", "all") - _grp_val("B00", s, g, "sl1_correct", "all"),
                favorable_sign="lt0",
            ),
            "exposure_only_typed_B01M_minus_B01_sl1": _contrast(
                "SL1(B01M - B01) TF K1/2/4 vs K1-only package delta",
                lambda g, s: _grp_val("B01M", s, g, "sl1_correct", "all") - _grp_val("B01", s, g, "sl1_correct", "all"),
                favorable_sign="lt0",
            ),
            "t048_original_unmatched_B10_minus_B00_dir_cos": _contrast(
                "dir_cos(B10 - B00) original T048 exploratory package contrast",
                lambda g, s: _grp_val("B10", s, g, "dir_cos_correct", "moving") - _grp_val("B00", s, g, "dir_cos_correct", "moving"),
                favorable_sign="gt0",
            ),
            "t048_original_unmatched_B11_minus_B01_dir_cos": _contrast(
                "dir_cos(B11 - B01) original T048 exploratory package contrast",
                lambda g, s: _grp_val("B11", s, g, "dir_cos_correct", "moving") - _grp_val("B01", s, g, "dir_cos_correct", "moving"),
                favorable_sign="gt0",
            ),
        })

    pooled_by_arm: dict[str, dict[str, float]] = {}
    for arm_id in arms_present:
        keys = list(arm_seed_metrics[arm_id][str(SEEDS[0])].keys())
        pooled_by_arm[arm_id] = {
            k: float(statistics.mean(arm_seed_metrics[arm_id][str(s)][k] for s in SEEDS))
            for k in keys
        }

    return {
        "schema_version": "stc-t049-probe-stats-v1",
        "window": window,
        "arms_present": arms_present,
        "probe_groups": probe_groups,
        "arm_seed_metrics": arm_seed_metrics,
        "pooled_by_arm": pooled_by_arm,
        "matched_contrasts": matched_contrasts,
        "exploratory_package_contrasts": exploratory_contrasts,
    }
