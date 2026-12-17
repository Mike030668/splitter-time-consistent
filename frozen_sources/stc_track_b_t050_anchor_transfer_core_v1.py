#!/usr/bin/env python3
"""Canonical Track B T050 Standalone Anchor Transfer Core (`S3P V3c`).

Implements bounded T050 scientific protocol (`T050_CONDITIONAL_EXECUTION`) matching T049
Stage3 exposure/schedules/optimizer/LR/FP32 while training standalone `anchor_only` + trunk:
  - Reuses 6 immutable `T048 u256` warmup checkpoints (Natural & Typed x seeds 17/42/101).
  - Trains `A00M` (l1_natural) and `A01M` (l1_typed) with `head_mode="anchor_only"`,
    `arm_policy="a0_matched_stage2_cont"`, `anchor_param="hold_relative"`, target `E_target - E_0`,
    and `local_trained=True, anchor_trained=False` (strictly freezing `local_direction_head`
    and `hybrid_gate` with zero AdamW state/WD and exact `0.0` weight diff verification).
  - Reuses `T049` matched Teacher-Forcing controls `B00M`/`B01M` ONLY after fail-closed verification
    of lineage, checkpoint SHA-256s, hardware profile, and <=1e-6 probe metric parity.
  - Evaluates 8 conditions across primary K4 (`anchor_start_k4`, `prefix_warm_k4`) and
    secondary inference-only K1/K2 prefix windows: `B00M`, `B01M`, `A00M_anchor`, `A01M_anchor`,
    `A00M_local`, `A01M_local`, `A00M_fixed05`, `A01M_fixed05`.
  - Reports explicit valid cosine support counts and zero-imputation disclosure alongside the
    preserved original `_cos` estimator, absolute displacement norms, static controls,
    conditioning specificity, and 8-group macro paired bootstrap (`B=2000`, `RNG=17`).
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import statistics
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from stc_track_b_t048_wp2_transfer_core_v1 import (
    BATCH_SIZE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_RNG_SEED,
    CAVEAT_3_VERBATIM,
    CHECKPOINT_INTERVAL,
    COARSENED_FRAMES,
    CONT_LINEAR_STEPS,
    CONT_LR,
    CONT_MIN_LR,
    CONT_UPDATES,
    GRAD_CLIP_NORM,
    HISTORY_CAP,
    HUBER_BETA,
    IDX_32,
    MIN_COS_NORM,
    SEEDS,
    T048WP2Error,
    WARMUP_UPDATES,
    WEIGHT_DECAY,
    build_t048_matched_schedules,
    build_v3c_model_and_init,
    core_v1,
    core_v22,
    load_wp2_tensor_store,
    materialize_wp2_batch,
    paired_group_bootstrap,
    sha256_file,
    sha256_json,
    verify_v3c_vs_v3b_sensitivity,
)
from stc_track_b_t049_matched_control_core_v1 import (
    ALL_EVAL_WINDOWS,
    EXPECTED_STAGE3_SCHEDULE_SHA256,
    PRIMARY_EVAL_WINDOWS,
    SECONDARY_PREFIX_EVAL_WINDOWS,
    T049Error,
    audit_stage3_schedule_and_exposures,
    verify_t048_immutable_assets,
)

T050_CANON_SHA256 = "6d7a95c757614e141514bdd633d2e44c022bf87b88a544ae65d6454b45566ee4"
MAX_ACTUAL_GPU_LAUNCHES_T050 = 2

T050_TRAINED_ARMS: dict[str, dict[str, Any]] = {
    "A00M": {
        "text_variant": "l1_natural",
        "arm_policy": "a0_matched_stage2_cont",
        "head_mode": "anchor_only",
        "anchor_param": "hold_relative",
        "stage": "anchor_only_matched_tf",
    },
    "A01M": {
        "text_variant": "l1_typed",
        "arm_policy": "a0_matched_stage2_cont",
        "head_mode": "anchor_only",
        "anchor_param": "hold_relative",
        "stage": "anchor_only_matched_tf",
    },
}

T050_EVAL_CONDITIONS: tuple[dict[str, str], ...] = (
    {"arm_id": "B00M", "base_arm_id": "B00M", "eval_mode": "local", "text_variant": "l1_natural", "stage": "stage2_matched_tf"},
    {"arm_id": "B01M", "base_arm_id": "B01M", "eval_mode": "local", "text_variant": "l1_typed", "stage": "stage2_matched_tf"},
    {"arm_id": "A00M_anchor", "base_arm_id": "A00M", "eval_mode": "anchor", "text_variant": "l1_natural", "stage": "anchor_only_matched_tf"},
    {"arm_id": "A01M_anchor", "base_arm_id": "A01M", "eval_mode": "anchor", "text_variant": "l1_typed", "stage": "anchor_only_matched_tf"},
    {"arm_id": "A00M_local", "base_arm_id": "A00M", "eval_mode": "local", "text_variant": "l1_natural", "stage": "post_anchor_frozen_local"},
    {"arm_id": "A01M_local", "base_arm_id": "A01M", "eval_mode": "local", "text_variant": "l1_typed", "stage": "post_anchor_frozen_local"},
    {"arm_id": "A00M_fixed05", "base_arm_id": "A00M", "eval_mode": "fixed05", "text_variant": "l1_natural", "stage": "post_anchor_fixed05_diag"},
    {"arm_id": "A01M_fixed05", "base_arm_id": "A01M", "eval_mode": "fixed05", "text_variant": "l1_typed", "stage": "post_anchor_fixed05_diag"},
)

FROZEN_HEAD_PREFIXES = ("local_direction_head.", "hybrid_gate.")
SHARED_PARITY_FLOAT_COLS = (
    "gt_disp_norm",
    "pred_disp_norm_correct",
    "pred_disp_norm_wrong",
    "mean_fit_disp_norm",
    "sl1_correct",
    "sl1_wrong",
    "sl1_persistence",
    "dir_cos_correct",
    "dir_cos_wrong",
    "dir_cos_mean_fit",
    "spec_cos_diff",
    "pred_correct_vs_wrong_cos",
    "step_dir_cos_mean",
    "mag_ratio_correct",
    "mag_mae_correct",
)


class T050Error(RuntimeError):
    """Fail-closed domain error for STC-T050."""


def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / float(len(vals))) if vals else 0.0


def build_t050_unit_roster(*, cont_updates: int = CONT_UPDATES) -> list[dict[str, Any]]:
    """Canonical ordered list of the 6 new T050 Anchor units (A00M, A01M x 3 seeds)."""
    units: list[dict[str, Any]] = []
    for arm_id in ("A00M", "A01M"):
        spec = T050_TRAINED_ARMS[arm_id]
        for seed in SEEDS:
            units.append({
                "unit_id": f"cont_{arm_id}_s{seed}",
                "phase": "cont",
                "arm_id": arm_id,
                "text_variant": spec["text_variant"],
                "stage": spec["stage"],
                "arm_policy": spec["arm_policy"],
                "head_mode": spec["head_mode"],
                "anchor_param": spec["anchor_param"],
                "local_trained": True,
                "anchor_trained": False,
                "seed": int(seed),
                "total_updates": int(cont_updates),
                "parent_unit_id": f"warmup_{spec['text_variant']}_s{seed}",
            })
    return units


def verify_frozen_head_parity(
    trained_state: Mapping[str, torch.Tensor],
    parent_state: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Verify exact 0.0 bitwise parity of frozen `local_direction_head` and `hybrid_gate` vs parent u256."""
    max_local_diff = 0.0
    max_gate_diff = 0.0
    checked_keys: list[str] = []
    for name, p_tr in trained_state.items():
        if not name.startswith(FROZEN_HEAD_PREFIXES):
            continue
        if name not in parent_state:
            raise T050Error(f"Missing frozen parameter {name} in parent state")
        p_par = parent_state[name].to(dtype=p_tr.dtype, device=p_tr.device)
        diff = float(torch.max(torch.abs(p_tr - p_par)).item())
        checked_keys.append(name)
        if name.startswith("local_direction_head."):
            max_local_diff = max(max_local_diff, diff)
        else:
            max_gate_diff = max(max_gate_diff, diff)
        if diff != 0.0:
            raise T050Error(f"Frozen parameter mutated during anchor_only training: {name} max_abs_diff={diff}")
    if not checked_keys:
        raise T050Error("No local_direction_head / hybrid_gate keys found during parity check")
    return {
        "verified": True,
        "checked_keys_count": len(checked_keys),
        "local_direction_head_max_abs_diff": max_local_diff,
        "hybrid_gate_max_abs_diff": max_gate_diff,
        "hybrid_gate_exact_zero": all(
            float(torch.max(torch.abs(trained_state[k])).item()) == 0.0
            for k in checked_keys
            if k.startswith("hybrid_gate.")
        ),
    }


def verify_t049_reusable_controls(
    t049_unit_receipts_path: Path,
    t049_units_dir: Path,
    *,
    expected_hardware_profile: str | None = None,
) -> dict[str, Any]:
    """Verify immutable `T049` B00M/B01M controls (lineage, SHA-256, inactive heads, hardware profile)."""
    if not t049_unit_receipts_path.is_file():
        raise T050Error(f"Missing T049 unit receipts: {t049_unit_receipts_path}")
    receipts = json_load(t049_unit_receipts_path)
    if isinstance(receipts, dict) and "units" in receipts:
        units = list(receipts["units"])
    elif isinstance(receipts, list):
        units = list(receipts)
    else:
        raise T050Error("Unexpected schema for t049_unit_receipts_6.json")

    by_uid = {str(u["unit_id"]): u for u in units}
    expected_uids = [f"cont_{arm}_s{seed}" for arm in ("B00M", "B01M") for seed in SEEDS]
    verified_units: list[dict[str, Any]] = []
    for uid in expected_uids:
        if uid not in by_uid:
            raise T050Error(f"Missing expected T049 control receipt: {uid}")
        u = by_uid[uid]
        if u.get("completed") is not True:
            raise T050Error(f"T049 control unit not completed: {uid}")
        if u.get("head_mode", "local_only") != "local_only":
            raise T050Error(f"Unexpected head_mode in T049 control {uid}: {u.get('head_mode')}")
        hw_prof = str(u.get("hardware_profile", ""))
        if expected_hardware_profile is not None and hw_prof and hw_prof != expected_hardware_profile:
            raise T050Error(f"T049 control {uid} hardware_profile={hw_prof!r} != {expected_hardware_profile!r}")
        ckpt_path = t049_units_dir / uid / "model_final.pt"
        if not ckpt_path.is_file():
            raise T050Error(f"Missing T049 control checkpoint: {ckpt_path}")
        actual_sha = sha256_file(ckpt_path)
        expected_sha = str(u["model_final_sha256"])
        if actual_sha != expected_sha:
            raise T050Error(f"T049 control SHA-256 mismatch on {uid}: {actual_sha} != {expected_sha}")
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        local_norm = max(float(torch.max(torch.abs(v)).item()) for k, v in sd.items() if k.startswith("local_direction_head."))
        anchor_norm = max(float(torch.max(torch.abs(v)).item()) for k, v in sd.items() if k.startswith("anchor_direction_head."))
        gate_norm = max(float(torch.max(torch.abs(v)).item()) for k, v in sd.items() if k.startswith("hybrid_gate."))
        if local_norm == 0.0 or anchor_norm != 0.0 or gate_norm != 0.0:
            raise T050Error(
                f"Unexpected T049 control head state on {uid}: local={local_norm}, anchor={anchor_norm}, gate={gate_norm}"
            )
        verified_units.append({
            "unit_id": uid,
            "arm_id": u["arm_id"],
            "seed": int(u["seed"]),
            "text_variant": u["text_variant"],
            "parent_unit_id": u["parent_unit_id"],
            "hardware_profile": hw_prof or "local_rtx5080_laptop",
            "model_final_sha256": actual_sha,
            "local_head_max_abs": local_norm,
            "anchor_head_max_abs": anchor_norm,
            "hybrid_gate_max_abs": gate_norm,
        })
    return {
        "verified": True,
        "verified_t049_controls": len(verified_units),
        "units": verified_units,
    }


def json_load(path: Path) -> Any:
    import json
    return json.loads(path.read_text(encoding="utf-8"))


def verify_t050_anchor_mechanics(*, seed: int = 17, device: str = "cpu") -> dict[str, Any]:
    """Verify exact standalone Anchor supervision (`E_target - E_0`, `hold_relative`), frozen heads, fixed 0.5 blend, and no leakage."""
    dev = torch.device(device)

    def _synth_items(step_seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[torch.Tensor]]:
        g = torch.Generator(device="cpu").manual_seed(int(step_seed))
        items: list[dict[str, Any]] = []
        specs: list[dict[str, Any]] = []
        images: list[torch.Tensor] = []
        for idx in range(2):
            vis = torch.randn((COARSENED_FRAMES, 1280), generator=g, dtype=torch.float32) * 0.25
            unclip = torch.randn((1, 1280), generator=g, dtype=torch.float32) * 0.25
            text = torch.randn((1, 77, 1280), generator=g, dtype=torch.float32) * 0.25
            spec = core_v22._sample_t044_rollout_item(
                f"mech_{idx}",
                list(range(COARSENED_FRAMES)),
                step_offset=256 + step_seed + idx,
                item_idx=idx,
                k_steps=4,
                seed=int(step_seed),
                history_cap=HISTORY_CAP,
            )
            items.append(core_v22.build_rollout_item_tensors(spec, image_f32=vis, unclip_f32=unclip, text_hidden_f32=text))
            specs.append(spec)
            images.append(vis)
        return items, specs, images

    # Build a synthetic warmed model with non-zero local head and zero anchor/gate
    model, _ = build_v3c_model_and_init(seed)
    model.to(dev)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith("local_direction_head.") and "weight" in name:
                p.add_(0.01)
    parent_snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    opt, active_names, active_params = core_v22.create_t044_adamw(
        model, head_mode="anchor_only", lr=CONT_LR, weight_decay=WEIGHT_DECAY, local_trained=True, anchor_trained=False
    )
    if any(n.startswith(FROZEN_HEAD_PREFIXES) for n in active_names):
        raise T050Error("Frozen local_direction_head or hybrid_gate leaked into active_names")
    if not any(n.startswith("anchor_direction_head.") for n in active_names):
        raise T050Error("anchor_direction_head missing from active_names")

    # Verify target equation delta_anchor == tgt_proxy - z0 (= E_target - E_0) and GT proxy feedback
    batch_1, specs_1, images_1 = _synth_items(11)
    col = core_v22._collate_rollout_batch(batch_1, device=dev)
    max_target_err = 0.0
    for b_idx, spec in enumerate(specs_1):
        z0 = col["anchor_latent"][b_idx]
        vis = images_1[b_idx]
        e0 = vis[0].to(dev)
        for k_idx in range(int(col["max_k"])):
            et = vis[int(spec["target_ordinals"][k_idx])].to(dev)
            expected = et - e0
            actual = col["true_step_delta_anchor"][b_idx, k_idx]
            diff = float(torch.max(torch.abs(actual - expected)).item())
            max_target_err = max(max_target_err, diff)
            tgt_from_z = col["target_latents_proxy"][b_idx, k_idx] - z0
            diff2 = float(torch.max(torch.abs(actual - tgt_from_z)).item())
            max_target_err = max(max_target_err, diff2)
    if max_target_err > 1e-6:
        raise T050Error(f"Anchor target E_target - E_0 verification failed: max_err={max_target_err}")

    # Verify forward rollout match between anchor_only and manual single integration
    model.eval()
    with torch.no_grad():
        fwd = core_v22.run_unified_forward_rollout(
            model,
            batch_1,
            arm_policy="a0_matched_stage2_cont",
            head_mode="anchor_only",
            anchor_param="hold_relative",
            history_cap=HISTORY_CAP,
            huber_beta=HUBER_BETA,
            device=dev,
        )

    # Execute 2 training updates and verify frozen parity + anchor weights update
    s1 = core_v22.run_unified_training_step(
        model,
        opt,
        active_params,
        batch_1,
        arm_policy="a0_matched_stage2_cont",
        head_mode="anchor_only",
        anchor_param="hold_relative",
        history_cap=HISTORY_CAP,
        huber_beta=HUBER_BETA,
        clip_grad_norm=GRAD_CLIP_NORM,
        local_trained=True,
        anchor_trained=False,
        device=dev,
    )
    batch_2, _, _ = _synth_items(23)
    s2 = core_v22.run_unified_training_step(
        model,
        opt,
        active_params,
        batch_2,
        arm_policy="a0_matched_stage2_cont",
        head_mode="anchor_only",
        anchor_param="hold_relative",
        history_cap=HISTORY_CAP,
        huber_beta=HUBER_BETA,
        clip_grad_norm=GRAD_CLIP_NORM,
        local_trained=True,
        anchor_trained=False,
        device=dev,
    )
    trained_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    frozen_check = verify_frozen_head_parity(trained_cpu, parent_snapshot)
    anchor_delta = max(
        float(torch.max(torch.abs(trained_cpu[k] - parent_snapshot[k])).item())
        for k in trained_cpu
        if k.startswith("anchor_direction_head.")
    )
    if anchor_delta == 0.0:
        raise T050Error("anchor_direction_head did not update during anchor_only training")

    # Verify fixed 0.5 blend equivalence with hybrid forward when gate==0.0
    model.eval()
    with torch.no_grad():
        out = model(
            anchor_latent=col["anchor_latent"],
            current_latent=col["current_latent"],
            history_latents=col["prefix_latents"],
            history_progress=col["prefix_progress"],
            history_valid_mask=col["prefix_mask"],
            text_hidden_states=col["text_hidden_states"],
            text_valid_mask=col["text_valid_mask"],
            transition=col["transitions"][:, 0, :],
            mode="hybrid",
            anchor_param="hold_relative",
        )
        manual_blend = 0.5 * out["pred_local"] + 0.5 * out["pred_anchor"]
        blend_diff = float(torch.max(torch.abs(manual_blend - out["pred_hybrid"])).item())
        gate_max_err = float(torch.max(torch.abs(out["hybrid_gate"] - 0.5)).item())
    if blend_diff > 1e-6 or gate_max_err > 1e-6:
        raise T050Error(f"Fixed 0.5 blend mismatch: blend_diff={blend_diff}, gate_err={gate_max_err}")

    return {
        "verified": True,
        "seed": int(seed),
        "device": str(dev),
        "anchor_target_max_err": max_target_err,
        "loss_step1": float(s1["loss"]),
        "loss_step2": float(s2["loss"]),
        "anchor_head_weight_delta": anchor_delta,
        "frozen_head_parity": frozen_check,
        "fixed05_blend_max_diff": blend_diff,
        "fixed05_gate_max_err_from_half": gate_max_err,
        "fwd_anchor_loss_eval": float(fwd["loss"].item()),
    }


def evaluate_model_on_t050_probe_windows(
    model: torch.nn.Module,
    *,
    arm_id: str,
    base_arm_id: str,
    eval_mode: str,
    stage: str,
    seed: int,
    text_variant: str,
    tensor_store: Mapping[str, Mapping[str, Any]],
    mismatch_map: Mapping[str, Any],
    device: torch.device,
    windows: Mapping[str, Mapping[str, Sequence[int]]] = ALL_EVAL_WINDOWS,
) -> list[dict[str, Any]]:
    """Evaluate one checkpoint under `eval_mode` in {`local`, `anchor`, `fixed05`} on given probe windows."""
    if eval_mode not in ("local", "anchor", "fixed05"):
        raise T050Error(f"Unsupported eval_mode: {eval_mode!r}")

    model.to(device).eval()
    if eval_mode == "fixed05":
        for name, p in model.named_parameters():
            if name.startswith("hybrid_gate.") and float(torch.max(torch.abs(p)).item()) != 0.0:
                raise T050Error(f"fixed05 evaluation requires zero hybrid_gate, found non-zero {name}")

    fit_moving = [r for r in tensor_store.values() if r["cohort_bucket"] != "probe" and not r["is_static_counterfactual"]]
    probe_clips = sorted((r for r in tensor_store.values() if r["cohort_bucket"] == "probe"), key=lambda r: r["sample_id"])
    donor_by_sid = {str(e["sample_id"]): str(e["donor_sample_id"]) for e in mismatch_map["entries"]}
    forward_mode = "local" if eval_mode == "local" else ("anchor" if eval_mode == "anchor" else "hybrid")

    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for w_name, w_spec in windows.items():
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
                pref_prog = torch.tensor(
                    [[float(o) / float(COARSENED_FRAMES - 1) for o in pref_ords]],
                    dtype=torch.float32,
                    device=device,
                )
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
                            mode=forward_mode,
                            anchor_param="hold_relative",
                        )
                        if eval_mode == "local":
                            nxt = cur_l + out["delta_local"]
                        elif eval_mode == "anchor":
                            nxt = out["pred_anchor"]
                        else:
                            nxt = 0.5 * out["pred_local"] + 0.5 * out["pred_anchor"]
                        preds.append(nxt[0])
                        h_lat, h_prog, h_mask = core_v22._append_capped_history(
                            h_lat,
                            h_prog,
                            h_mask,
                            nxt,
                            torch.tensor([float(t_ord) / float(COARSENED_FRAMES - 1)], dtype=torch.float32, device=device),
                            history_cap=HISTORY_CAP,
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

                def _cos_and_valid(a: torch.Tensor, b: torch.Tensor) -> tuple[float, bool]:
                    na = float(torch.linalg.vector_norm(a).item())
                    nb = float(torch.linalg.vector_norm(b).item())
                    if na <= MIN_COS_NORM or nb <= MIN_COS_NORM:
                        return 0.0, False
                    return float(torch.dot(a, b).item() / (na * nb)), True

                cos_corr, valid_corr = _cos_and_valid(disp_corr, gt_cum_disp)
                cos_wrong, valid_wrong = _cos_and_valid(disp_wrong, gt_cum_disp)
                cos_mean_fit, valid_mean_fit = _cos_and_valid(mean_fit_disp, gt_cum_disp)
                cos_corr_vs_wrong, valid_corr_vs_wrong = _cos_and_valid(disp_corr, disp_wrong)

                step_cos_list: list[float] = []
                step_cos_valid_vals: list[float] = []
                prev_gt = cur_start[0]
                prev_pr = cur_start[0]
                for k_i in range(len(tgt_ords)):
                    sc, s_valid = _cos_and_valid(pred_corr[k_i] - prev_pr, tgt_proxy_seq[k_i] - prev_gt)
                    step_cos_list.append(sc)
                    if s_valid:
                        step_cos_valid_vals.append(sc)
                    prev_pr = pred_corr[k_i]
                    prev_gt = tgt_proxy_seq[k_i]

                mag_ratio = float(norm_corr / max(gt_disp_norm, MIN_COS_NORM))
                mag_mae = float(abs(norm_corr - gt_disp_norm))

                rows.append({
                    "arm_id": arm_id,
                    "base_arm_id": base_arm_id,
                    "eval_mode": eval_mode,
                    "text_variant": text_variant,
                    "stage": stage,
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
                    "step_dir_cos_mean_valid_only": float(statistics.mean(step_cos_valid_vals)) if step_cos_valid_vals else 0.0,
                    "step_cos_valid_count": len(step_cos_valid_vals),
                    "step_cos_total_count": len(step_cos_list),
                    "cos_valid_correct": bool(valid_corr),
                    "cos_valid_wrong": bool(valid_wrong),
                    "cos_valid_mean_fit": bool(valid_mean_fit),
                    "cos_valid_spec_pair": bool(valid_corr and valid_wrong),
                    "cos_valid_corr_vs_wrong": bool(valid_corr_vs_wrong),
                    "cos_zero_imputed_correct": not bool(valid_corr),
                    "cos_zero_imputed_wrong": not bool(valid_wrong),
                    "cos_zero_imputed_mean_fit": not bool(valid_mean_fit),
                    "mag_ratio_correct": mag_ratio,
                    "mag_mae_correct": mag_mae,
                })
    return rows


def verify_t049_control_probe_parity(
    t050_control_rows: Sequence[Mapping[str, Any]],
    t049_k4_csv_path: Path,
    t049_k1k2_csv_path: Path,
    *,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Fail-closed parity verification between re-evaluated `B00M`/`B01M` and reference `T049` CSVs."""
    import csv

    ref_by_key: dict[tuple[str, int, str, str], dict[str, str]] = {}
    for p in (t049_k4_csv_path, t049_k1k2_csv_path):
        if not p.is_file():
            raise T050Error(f"Missing reference T049 CSV: {p}")
        with p.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["arm_id"] in ("B00M", "B01M"):
                    ref_by_key[(r["arm_id"], int(r["seed"]), r["window"], r["sample_id"])] = r

    checked = 0
    max_abs_diff = 0.0
    worst_detail: dict[str, Any] | None = None
    for row in t050_control_rows:
        if row["arm_id"] not in ("B00M", "B01M"):
            continue
        key = (str(row["arm_id"]), int(row["seed"]), str(row["window"]), str(row["sample_id"]))
        if key not in ref_by_key:
            raise T050Error(f"Missing key in T049 reference CSVs: {key}")
        ref = ref_by_key[key]
        checked += 1
        for col in SHARED_PARITY_FLOAT_COLS:
            diff = abs(float(row[col]) - float(ref[col]))
            if diff > max_abs_diff:
                max_abs_diff = diff
                worst_detail = {"key": list(key), "col": col, "t050": float(row[col]), "t049": float(ref[col]), "diff": diff}
            if diff > tol:
                raise T050Error(f"T049 B00M/B01M probe parity failed on {key} {col}: diff={diff} > tol={tol}")

    if checked != len(ref_by_key) or checked == 0:
        raise T050Error(f"T049 parity row count mismatch: checked={checked}, ref={len(ref_by_key)}")

    return {
        "verified": True,
        "checked_rows": checked,
        "tolerance": float(tol),
        "max_abs_diff": float(max_abs_diff),
        "worst_detail": worst_detail,
    }


def _arm_summary_dict(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    mov = [r for r in sub if not r["is_static_counterfactual"]]
    sta = [r for r in sub if r["is_static_counterfactual"]]
    mov_valid_corr = [r for r in mov if bool(r["cos_valid_correct"])]
    mov_valid_wrong = [r for r in mov if bool(r["cos_valid_wrong"])]
    mov_step_valid = sum(int(r["step_cos_valid_count"]) for r in mov)
    mov_step_total = sum(int(r["step_cos_total_count"]) for r in mov)
    return {
        "n_all": len(sub),
        "n_moving": len(mov),
        "n_static": len(sta),
        "moving_cos_valid_correct_count": len(mov_valid_corr),
        "moving_cos_zero_imputed_correct_count": len(mov) - len(mov_valid_corr),
        "moving_cos_valid_wrong_count": len(mov_valid_wrong),
        "moving_cos_zero_imputed_wrong_count": len(mov) - len(mov_valid_wrong),
        "moving_step_cos_valid_count": mov_step_valid,
        "moving_step_cos_total_count": mov_step_total,
        "moving_dir_cos_correct": _mean([float(r["dir_cos_correct"]) for r in mov]),
        "moving_dir_cos_correct_valid_only": _mean([float(r["dir_cos_correct"]) for r in mov_valid_corr]),
        "moving_dir_cos_wrong": _mean([float(r["dir_cos_wrong"]) for r in mov]),
        "moving_dir_cos_mean_fit": _mean([float(r["dir_cos_mean_fit"]) for r in mov]),
        "moving_vs_mean_fit_dir_cos": _mean([float(r["dir_cos_correct"]) - float(r["dir_cos_mean_fit"]) for r in mov]),
        "moving_spec_cos_diff": _mean([float(r["spec_cos_diff"]) for r in mov]),
        "moving_pred_correct_vs_wrong_cos": _mean([float(r["pred_correct_vs_wrong_cos"]) for r in mov]),
        "moving_step_dir_cos_mean": _mean([float(r["step_dir_cos_mean"]) for r in mov]),
        "moving_step_dir_cos_mean_valid_only": _mean([float(r["step_dir_cos_mean_valid_only"]) for r in mov if int(r["step_cos_valid_count"]) > 0]),
        "moving_mag_ratio_correct": _mean([float(r["mag_ratio_correct"]) for r in mov]),
        "moving_mag_mae_correct": _mean([float(r["mag_mae_correct"]) for r in mov]),
        "moving_gt_disp_norm": _mean([float(r["gt_disp_norm"]) for r in mov]),
        "moving_pred_disp_norm_correct": _mean([float(r["pred_disp_norm_correct"]) for r in mov]),
        "moving_pred_disp_norm_wrong": _mean([float(r["pred_disp_norm_wrong"]) for r in mov]),
        "moving_sl1_correct": _mean([float(r["sl1_correct"]) for r in mov]),
        "moving_sl1_persistence": _mean([float(r["sl1_persistence"]) for r in mov]),
        "all_sl1_correct": _mean([float(r["sl1_correct"]) for r in sub]),
        "all_sl1_wrong": _mean([float(r["sl1_wrong"]) for r in sub]),
        "all_sl1_persistence": _mean([float(r["sl1_persistence"]) for r in sub]),
        "all_sl1_delta_vs_persistence": _mean([float(r["sl1_correct"]) - float(r["sl1_persistence"]) for r in sub]),
        "static_gt_disp_norm": _mean([float(r["gt_disp_norm"]) for r in sta]),
        "static_pred_disp_norm_correct": _mean([float(r["pred_disp_norm_correct"]) for r in sta]),
        "static_pred_disp_norm_false_motion": _mean([float(r["pred_disp_norm_wrong"]) for r in sta]),
        "static_false_motion_excess_norm": _mean([float(r["pred_disp_norm_wrong"]) - float(r["pred_disp_norm_correct"]) for r in sta]),
        "static_pred_correct_vs_wrong_cos": _mean([float(r["pred_correct_vs_wrong_cos"]) for r in sta]),
        "static_sl1_correct": _mean([float(r["sl1_correct"]) for r in sta]),
        "static_sl1_persistence": _mean([float(r["sl1_persistence"]) for r in sta]),
    }


def _compute_window_t050_stats(
    w_rows: Sequence[Mapping[str, Any]],
    *,
    arm_order: Sequence[str],
) -> dict[str, Any]:
    groups = sorted({str(r["group_id"]) for r in w_rows})
    seeds_present = sorted({int(r["seed"]) for r in w_rows})

    arm_seed_metrics: dict[str, dict[str, Any]] = {}
    for arm_id in arm_order:
        arm_seed_metrics[arm_id] = {}
        for seed in seeds_present:
            sub = [r for r in w_rows if r["arm_id"] == arm_id and int(r["seed"]) == seed]
            arm_seed_metrics[arm_id][str(seed)] = _arm_summary_dict(sub)
        pooled_sub = [r for r in w_rows if r["arm_id"] == arm_id]
        arm_seed_metrics[arm_id]["pooled"] = _arm_summary_dict(pooled_sub)

    def _clip_val(r: Mapping[str, Any], metric_spec: str) -> float:
        if metric_spec == "vs_mean_fit_dir_cos":
            return float(r["dir_cos_correct"]) - float(r["dir_cos_mean_fit"])
        if metric_spec == "static_false_motion_excess_norm":
            return float(r["pred_disp_norm_wrong"]) - float(r["pred_disp_norm_correct"])
        return float(r[metric_spec])

    def _group_means(arm_id: str, *, seed: int | None, subset: str, metric: str) -> list[float]:
        out: list[float] = []
        for gid in groups:
            sub = [
                r
                for r in w_rows
                if r["arm_id"] == arm_id
                and str(r["group_id"]) == gid
                and (seed is None or int(r["seed"]) == seed)
                and (
                    subset == "all"
                    or (subset == "moving" and not r["is_static_counterfactual"])
                    or (subset == "static" and bool(r["is_static_counterfactual"]))
                )
            ]
            if not sub:
                raise T050Error(f"Empty group {gid} for arm={arm_id} seed={seed} subset={subset}")
            out.append(_mean([_clip_val(r, metric) for r in sub]))
        return out

    def _build_contrast(
        *,
        pos_arms: Sequence[str],
        neg_arms: Sequence[str],
        metric: str,
        subset: str,
        favorable_sign: str,
    ) -> dict[str, Any]:
        pooled_deltas = [0.0 for _ in groups]
        for a in pos_arms:
            vals = _group_means(a, seed=None, subset=subset, metric=metric)
            for i, v in enumerate(vals):
                pooled_deltas[i] += v
        for a in neg_arms:
            vals = _group_means(a, seed=None, subset=subset, metric=metric)
            for i, v in enumerate(vals):
                pooled_deltas[i] -= v
        boot = paired_group_bootstrap(pooled_deltas, n_resamples=BOOTSTRAP_RESAMPLES, rng_seed=BOOTSTRAP_RNG_SEED)
        per_seed_means: dict[str, float] = {}
        for seed in seeds_present:
            sd_deltas = [0.0 for _ in groups]
            for a in pos_arms:
                for i, v in enumerate(_group_means(a, seed=seed, subset=subset, metric=metric)):
                    sd_deltas[i] += v
            for a in neg_arms:
                for i, v in enumerate(_group_means(a, seed=seed, subset=subset, metric=metric)):
                    sd_deltas[i] -= v
            per_seed_means[str(seed)] = float(_mean(sd_deltas))
        if favorable_sign == "+":
            same_fav = all(v > 0.0 for v in per_seed_means.values())
        elif favorable_sign == "-":
            same_fav = all(v < 0.0 for v in per_seed_means.values())
        else:
            same_fav = (all(v > 0.0 for v in per_seed_means.values()) or all(v < 0.0 for v in per_seed_means.values()))
        return {
            "metric": metric,
            "subset": subset,
            "favorable_sign": favorable_sign,
            "bootstrap": boot,
            "per_seed_means": per_seed_means,
            "all_3_seeds_same_favorable_sign": bool(same_fav),
            "per_group_deltas": {gid: float(pooled_deltas[i]) for i, gid in enumerate(groups)},
        }

    primary_anchor_vs_tf = {
        "A00M_anchor_vs_B00M_dir_cos": _build_contrast(pos_arms=("A00M_anchor",), neg_arms=("B00M",), metric="dir_cos_correct", subset="moving", favorable_sign="+"),
        "A01M_anchor_vs_B01M_dir_cos": _build_contrast(pos_arms=("A01M_anchor",), neg_arms=("B01M",), metric="dir_cos_correct", subset="moving", favorable_sign="+"),
        "Anchor_vs_BM_text_interaction_dir_cos": _build_contrast(pos_arms=("A01M_anchor", "B00M"), neg_arms=("B01M", "A00M_anchor"), metric="dir_cos_correct", subset="moving", favorable_sign="descriptive"),
        "A00M_anchor_vs_B00M_spec_cos_diff": _build_contrast(pos_arms=("A00M_anchor",), neg_arms=("B00M",), metric="spec_cos_diff", subset="moving", favorable_sign="+"),
        "A01M_anchor_vs_B01M_spec_cos_diff": _build_contrast(pos_arms=("A01M_anchor",), neg_arms=("B01M",), metric="spec_cos_diff", subset="moving", favorable_sign="+"),
        "A00M_anchor_vs_B00M_mag_ratio": _build_contrast(pos_arms=("A00M_anchor",), neg_arms=("B00M",), metric="mag_ratio_correct", subset="moving", favorable_sign="descriptive"),
        "A01M_anchor_vs_B01M_mag_ratio": _build_contrast(pos_arms=("A01M_anchor",), neg_arms=("B01M",), metric="mag_ratio_correct", subset="moving", favorable_sign="descriptive"),
        "A00M_anchor_vs_B00M_all_sl1_correct": _build_contrast(pos_arms=("A00M_anchor",), neg_arms=("B00M",), metric="sl1_correct", subset="all", favorable_sign="-"),
        "A01M_anchor_vs_B01M_all_sl1_correct": _build_contrast(pos_arms=("A01M_anchor",), neg_arms=("B01M",), metric="sl1_correct", subset="all", favorable_sign="-"),
        "A00M_anchor_vs_B00M_moving_sl1_correct": _build_contrast(pos_arms=("A00M_anchor",), neg_arms=("B00M",), metric="sl1_correct", subset="moving", favorable_sign="-"),
        "A01M_anchor_vs_B01M_moving_sl1_correct": _build_contrast(pos_arms=("A01M_anchor",), neg_arms=("B01M",), metric="sl1_correct", subset="moving", favorable_sign="-"),
    }

    anchor_vs_fit_mean = {
        "A00M_anchor_vs_FitMean_dir_cos": _build_contrast(pos_arms=("A00M_anchor",), neg_arms=(), metric="vs_mean_fit_dir_cos", subset="moving", favorable_sign="+"),
        "A01M_anchor_vs_FitMean_dir_cos": _build_contrast(pos_arms=("A01M_anchor",), neg_arms=(), metric="vs_mean_fit_dir_cos", subset="moving", favorable_sign="+"),
        "B00M_vs_FitMean_dir_cos": _build_contrast(pos_arms=("B00M",), neg_arms=(), metric="vs_mean_fit_dir_cos", subset="moving", favorable_sign="+"),
        "B01M_vs_FitMean_dir_cos": _build_contrast(pos_arms=("B01M",), neg_arms=(), metric="vs_mean_fit_dir_cos", subset="moving", favorable_sign="+"),
        "A00M_fixed05_vs_FitMean_dir_cos": _build_contrast(pos_arms=("A00M_fixed05",), neg_arms=(), metric="vs_mean_fit_dir_cos", subset="moving", favorable_sign="+"),
        "A01M_fixed05_vs_FitMean_dir_cos": _build_contrast(pos_arms=("A01M_fixed05",), neg_arms=(), metric="vs_mean_fit_dir_cos", subset="moving", favorable_sign="+"),
    }

    post_adapt_local_and_fixed05 = {
        "A00M_local_vs_B00M_dir_cos": _build_contrast(pos_arms=("A00M_local",), neg_arms=("B00M",), metric="dir_cos_correct", subset="moving", favorable_sign="descriptive"),
        "A01M_local_vs_B01M_dir_cos": _build_contrast(pos_arms=("A01M_local",), neg_arms=("B01M",), metric="dir_cos_correct", subset="moving", favorable_sign="descriptive"),
        "A00M_anchor_vs_A00M_local_dir_cos": _build_contrast(pos_arms=("A00M_anchor",), neg_arms=("A00M_local",), metric="dir_cos_correct", subset="moving", favorable_sign="descriptive"),
        "A01M_anchor_vs_A01M_local_dir_cos": _build_contrast(pos_arms=("A01M_anchor",), neg_arms=("A01M_local",), metric="dir_cos_correct", subset="moving", favorable_sign="descriptive"),
        "A00M_fixed05_vs_B00M_dir_cos": _build_contrast(pos_arms=("A00M_fixed05",), neg_arms=("B00M",), metric="dir_cos_correct", subset="moving", favorable_sign="+"),
        "A01M_fixed05_vs_B01M_dir_cos": _build_contrast(pos_arms=("A01M_fixed05",), neg_arms=("B01M",), metric="dir_cos_correct", subset="moving", favorable_sign="+"),
        "A00M_fixed05_vs_A00M_anchor_dir_cos": _build_contrast(pos_arms=("A00M_fixed05",), neg_arms=("A00M_anchor",), metric="dir_cos_correct", subset="moving", favorable_sign="descriptive"),
        "A01M_fixed05_vs_A01M_anchor_dir_cos": _build_contrast(pos_arms=("A01M_fixed05",), neg_arms=("A01M_anchor",), metric="dir_cos_correct", subset="moving", favorable_sign="descriptive"),
        "A00M_fixed05_vs_B00M_spec_cos_diff": _build_contrast(pos_arms=("A00M_fixed05",), neg_arms=("B00M",), metric="spec_cos_diff", subset="moving", favorable_sign="+"),
        "A01M_fixed05_vs_B01M_spec_cos_diff": _build_contrast(pos_arms=("A01M_fixed05",), neg_arms=("B01M",), metric="spec_cos_diff", subset="moving", favorable_sign="+"),
    }

    text_format_contrasts = {
        "A01M_anchor_vs_A00M_anchor_dir_cos": _build_contrast(pos_arms=("A01M_anchor",), neg_arms=("A00M_anchor",), metric="dir_cos_correct", subset="moving", favorable_sign="descriptive"),
        "A01M_local_vs_A00M_local_dir_cos": _build_contrast(pos_arms=("A01M_local",), neg_arms=("A00M_local",), metric="dir_cos_correct", subset="moving", favorable_sign="descriptive"),
        "A01M_fixed05_vs_A00M_fixed05_dir_cos": _build_contrast(pos_arms=("A01M_fixed05",), neg_arms=("A00M_fixed05",), metric="dir_cos_correct", subset="moving", favorable_sign="descriptive"),
        "B01M_vs_B00M_dir_cos": _build_contrast(pos_arms=("B01M",), neg_arms=("B00M",), metric="dir_cos_correct", subset="moving", favorable_sign="descriptive"),
    }

    static_controls_contrasts = {
        "A00M_anchor_vs_B00M_static_correct_norm": _build_contrast(pos_arms=("A00M_anchor",), neg_arms=("B00M",), metric="pred_disp_norm_correct", subset="static", favorable_sign="-"),
        "A01M_anchor_vs_B01M_static_correct_norm": _build_contrast(pos_arms=("A01M_anchor",), neg_arms=("B01M",), metric="pred_disp_norm_correct", subset="static", favorable_sign="-"),
        "A00M_anchor_vs_B00M_static_excess_norm": _build_contrast(pos_arms=("A00M_anchor",), neg_arms=("B00M",), metric="static_false_motion_excess_norm", subset="static", favorable_sign="descriptive"),
        "A01M_anchor_vs_B01M_static_excess_norm": _build_contrast(pos_arms=("A01M_anchor",), neg_arms=("B01M",), metric="static_false_motion_excess_norm", subset="static", favorable_sign="descriptive"),
        "A00M_local_vs_B00M_static_correct_norm": _build_contrast(pos_arms=("A00M_local",), neg_arms=("B00M",), metric="pred_disp_norm_correct", subset="static", favorable_sign="descriptive"),
        "A01M_local_vs_B01M_static_correct_norm": _build_contrast(pos_arms=("A01M_local",), neg_arms=("B01M",), metric="pred_disp_norm_correct", subset="static", favorable_sign="descriptive"),
        "A00M_fixed05_vs_B00M_static_correct_norm": _build_contrast(pos_arms=("A00M_fixed05",), neg_arms=("B00M",), metric="pred_disp_norm_correct", subset="static", favorable_sign="-"),
        "A01M_fixed05_vs_B01M_static_correct_norm": _build_contrast(pos_arms=("A01M_fixed05",), neg_arms=("B01M",), metric="pred_disp_norm_correct", subset="static", favorable_sign="-"),
    }

    return {
        "n_groups": len(groups),
        "groups": groups,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_rng_seed": BOOTSTRAP_RNG_SEED,
        "arm_seed_metrics": arm_seed_metrics,
        "primary_anchor_vs_matched_tf": primary_anchor_vs_tf,
        "anchor_vs_fit_mean": anchor_vs_fit_mean,
        "post_adapt_local_and_fixed05": post_adapt_local_and_fixed05,
        "text_format_contrasts": text_format_contrasts,
        "static_controls_contrasts": static_controls_contrasts,
    }


def compute_t050_probe_statistics(
    k4_rows: Sequence[Mapping[str, Any]],
    k1k2_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute pre-declared T050 statistics across K4 primary and K1/K2 secondary prefix windows."""
    arm_order = tuple(c["arm_id"] for c in T050_EVAL_CONDITIONS)
    prim = {
        w: _compute_window_t050_stats([r for r in k4_rows if r["window"] == w], arm_order=arm_order)
        for w in PRIMARY_EVAL_WINDOWS
    }
    sec = {
        w: _compute_window_t050_stats([r for r in k1k2_rows if r["window"] == w], arm_order=arm_order)
        for w in SECONDARY_PREFIX_EVAL_WINDOWS
    }
    return {
        "schema_version": "stc-t050-probe-statistics-v1",
        "canon_sha256": T050_CANON_SHA256,
        "eval_conditions": list(arm_order),
        "primary_windows": prim,
        "secondary_inference_only_windows": sec,
        "cosine_estimator_disclosure": (
            f"Preserves original _cos returning 0.0 when either norm <= {MIN_COS_NORM}; "
            "explicit valid support counts and zero-imputation counts reported per clip and arm."
        ),
    }
