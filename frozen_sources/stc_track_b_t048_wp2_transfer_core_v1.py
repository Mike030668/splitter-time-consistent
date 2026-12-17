#!/usr/bin/env python3
"""T048 WP2 V3c 2x2 Matched Transfer Core & Group-Disjoint Evaluator (v1).

Strict reuse of frozen `stc_stage_a_t032_v3_ladder_core_v1` (`arm_v3c_dual_context`, local-only)
and `stc_stage_a_t044_unified_trainer_core_v2_2` (rollout, detached closed-loop, AdamW isolation).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t032_v3_ladder_core_v1 as core_v1  # noqa: E402
import stc_stage_a_t044_unified_trainer_core_v2_2 as core_v22  # noqa: E402

WP2_CORE_SCHEMA = "stc-t048-wp2-transfer-core-v1"
CAVEAT_3_VERBATIM = (
    "Abrupt process termination between `optimizer.step()` and durable telemetry "
    "may leave an unobserved physical update. Do not claim unconditional exact physical accounting."
)

NATIVE_FRAMES = 128
COARSENED_FRAMES = 32
IDX_32: tuple[int, ...] = tuple(math.floor(127 * i / 31) for i in range(COARSENED_FRAMES))
DT_SCALE = 127.0 / 31.0

SEEDS: tuple[int, ...] = (17, 42, 101)
ARMS: dict[str, dict[str, str]] = {
    "B00": {"arm_id": "B00", "text_variant": "l1_natural", "stage": "stage2", "cont_policy": "a0_matched_stage2_cont"},
    "B01": {"arm_id": "B01", "text_variant": "l1_typed", "stage": "stage2", "cont_policy": "a0_matched_stage2_cont"},
    "B10": {"arm_id": "B10", "text_variant": "l1_natural", "stage": "stage3", "cont_policy": "a1_stage3_detached_closed_loop"},
    "B11": {"arm_id": "B11", "text_variant": "l1_typed", "stage": "stage3", "cont_policy": "a1_stage3_detached_closed_loop"},
}

WARMUP_UPDATES = 256
CONT_UPDATES = 512
BATCH_SIZE = 16
CHECKPOINT_INTERVAL = 32
HISTORY_CAP = 16
HUBER_BETA = 0.05
GRAD_CLIP_NORM = 1.0
WEIGHT_DECAY = 1e-4

WARMUP_LR = 5e-5
WARMUP_MIN_LR = 5e-6
WARMUP_LINEAR_STEPS = 32

CONT_LR = 3e-5
CONT_MIN_LR = 3e-6
CONT_LINEAR_STEPS = 32

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_RNG_SEED = 17
MIN_COS_NORM = 1e-8

# Canonical rollout evaluation windows on 32 coarsened ordinal frames
EVAL_WINDOWS: dict[str, dict[str, Any]] = {
    "anchor_start_k4": {
        "name": "anchor_start_k4",
        "prefix_ordinals": [0],
        "target_ordinals": [7, 15, 23, 31],
        "description": "Zero motion-history anchor z0 -> 4-step rollout across full clip [0->7->15->23->31]",
    },
    "prefix_warm_k4": {
        "name": "prefix_warm_k4",
        "prefix_ordinals": [0, 2, 4],
        "target_ordinals": [10, 16, 22, 28],
        "description": "Causal history prefix [0,2,4] -> 4-step rollout [4->10->16->22->28]",
    },
}


class T048WP2Error(RuntimeError):
    """Fail-closed error in T048 WP2 core."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    with tmp.open("rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return sha256_file(path)


def cosine_warmup_lr(step_1based: int, total_steps: int, peak_lr: float, min_lr: float, warmup_steps: int) -> float:
    """Deterministic linear warmup + cosine decay LR schedule."""
    s = max(1, min(int(step_1based), int(total_steps)))
    if warmup_steps > 0 and s <= warmup_steps:
        return float(min_lr + (peak_lr - min_lr) * (float(s) / float(warmup_steps)))
    denom = max(1, total_steps - warmup_steps)
    prog = float(s - warmup_steps) / float(denom)
    prog = max(0.0, min(1.0, prog))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(min_lr + (peak_lr - min_lr) * cos_val)


def set_opt_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for pg in opt.param_groups:
        pg["lr"] = float(lr)


def verify_idx32_contract() -> dict[str, Any]:
    assert len(IDX_32) == 32
    assert IDX_32[0] == 0 and IDX_32[-1] == 127
    assert list(IDX_32) == sorted(set(IDX_32))
    return {"coarsened_frames": COARSENED_FRAMES, "native_frames": NATIVE_FRAMES, "idx_32": list(IDX_32), "dt_scale": DT_SCALE}


def load_wp2_tensor_store(
    *,
    allowlist: Mapping[str, Any],
    cache_index: Mapping[str, Any],
    cache_root: Path,
) -> dict[str, dict[str, Any]]:
    """Load and verify all 120 coarsened visual [32,1280], prior [1,1280], and L1 Natural/Typed texts."""
    verify_idx32_contract()
    ns_dir = cache_root / str(cache_index["cache_namespace"])
    idx_samples = cache_index["samples"]
    store: dict[str, dict[str, Any]] = {}

    for clip in allowlist["clips"]:
        sid = str(clip["sample_id"])
        if clip["split"] != "train":
            raise T048WP2Error(f"Non-train split rejected: {sid}")
        meta_entry = idx_samples[sid]
        v_path = ns_dir / "lanes" / "visual" / f"{meta_entry['visual_key']}.npy"
        p_path = ns_dir / "lanes" / "prior" / f"{meta_entry['prior_key']}.npy"
        nat_dir = ns_dir / "lanes" / "text" / str(meta_entry["l1_natural_text_key"])
        typ_dir = ns_dir / "lanes" / "text" / str(meta_entry["l1_typed_text_key"])

        vis_arr = np.load(v_path, allow_pickle=False)
        pri_arr = np.load(p_path, allow_pickle=False)
        if vis_arr.shape != (128, 1280) or pri_arr.shape != (1, 1280):
            raise T048WP2Error(f"Unexpected visual/prior shape on {sid}: {vis_arr.shape}, {pri_arr.shape}")

        vis_32 = torch.from_numpy(np.array(vis_arr[list(IDX_32)], dtype=np.float32, copy=True))
        pri_f32 = torch.from_numpy(np.array(pri_arr, dtype=np.float32, copy=True))
        core_v22.assert_all_finite_tensors({"vis_32": vis_32, "prior": pri_f32}, label=f"load_{sid}")

        texts: dict[str, dict[str, torch.Tensor]] = {}
        for variant, tdir in (("l1_natural", nat_dir), ("l1_typed", typ_dir)):
            h_arr = np.load(tdir / "hidden.npy", allow_pickle=False)
            m_arr = np.load(tdir / "attention_mask.npy", allow_pickle=False)
            if h_arr.shape != (77, 1280) or m_arr.shape != (1, 77):
                raise T048WP2Error(f"Unexpected text shape on {sid}/{variant}: {h_arr.shape}, {m_arr.shape}")
            h_t = torch.from_numpy(np.array(h_arr, dtype=np.float32, copy=True)).unsqueeze(0)  # [1, 77, 1280]
            m_t = torch.from_numpy(np.array(m_arr > 0, dtype=np.bool_, copy=True))  # [1, 77]
            if int(m_t.sum().item()) < 2:
                raise T048WP2Error(f"Invalid empty text mask on {sid}/{variant}")
            core_v22.assert_all_finite_tensors({"hidden": h_t}, label=f"load_{sid}_{variant}")
            texts[variant] = {"hidden": h_t, "mask": m_t}

        store[sid] = {
            "sample_id": sid,
            "group_id": str(clip["group_id"]),
            "role": str(clip["role"]),
            "cohort_bucket": str(clip["cohort_bucket"]),
            "is_static_counterfactual": bool(clip["is_static_counterfactual"]),
            "prior_key": str(meta_entry["prior_key"]),
            "vis_32": vis_32,
            "prior": pri_f32,
            "texts": texts,
        }
    return store


def build_v3c_model_and_init(seed: int) -> tuple[torch.nn.Module, dict[str, int]]:
    """Build deterministic V3c model (`d=256`, `local_only`, `hold_relative`) with inactive heads zero-frozen."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = core_v1.build_v3_ladder_model("v3c", d_model=256, transition_hidden_dim=128, dropout=0.10)
    core_v1.apply_t032_arm_init(model, arm_key="arm_v3c_dual_context", seed=int(seed), head_mode="local_only", small_init_std=1e-4)
    counts = core_v1.count_ladder_parameters(model, head_mode="local_only")
    if counts["total_params"] != 6288129 or counts["active_params"] != 5958912:
        raise T048WP2Error(f"Unexpected V3c param counts: {counts}")
    return model, counts


def verify_v3c_vs_v3b_sensitivity(seed: int = 17, *, device: str = "cpu") -> dict[str, Any]:
    """Mandatory CPU/CUDA diagnostic: V3c changes output with L1 text & has finite semantic grads; V3b ignores text."""
    dev = torch.device(device)
    model_c, counts_c = build_v3c_model_and_init(seed)
    model_c.to(dev).train()

    torch.manual_seed(seed + 1000)
    anc = torch.randn((2, 1280), dtype=torch.float32, device=dev)
    cur = torch.randn((2, 1280), dtype=torch.float32, device=dev)
    hist_l = torch.randn((2, 2, 1280), dtype=torch.float32, device=dev)
    hist_p = torch.tensor([[0.0, 0.25], [0.0, 0.25]], dtype=torch.float32, device=dev)
    hist_m = torch.ones((2, 2), dtype=torch.bool, device=dev)
    trans = torch.tensor([[0.25, 0.0, 0.25, 0.25, 0.25], [0.25, 0.0, 0.25, 0.25, 0.25]], dtype=torch.float32, device=dev)
    th_a = torch.randn((2, 77, 1280), dtype=torch.float32, device=dev)
    th_b = torch.randn((2, 77, 1280), dtype=torch.float32, device=dev)
    tm_a = torch.zeros((2, 77), dtype=torch.bool, device=dev)
    tm_a[:, :20] = True
    tm_b = torch.zeros((2, 77), dtype=torch.bool, device=dev)
    tm_b[:, :28] = True

    model_c.eval()
    with torch.no_grad():
        out_a = model_c(anchor_latent=anc, current_latent=cur, history_latents=hist_l, history_progress=hist_p, history_valid_mask=hist_m, text_hidden_states=th_a, text_valid_mask=tm_a, transition=trans, mode="local", anchor_param="hold_relative")
        out_b = model_c(anchor_latent=anc, current_latent=cur, history_latents=hist_l, history_progress=hist_p, history_valid_mask=hist_m, text_hidden_states=th_b, text_valid_mask=tm_b, transition=trans, mode="local", anchor_param="hold_relative")
    v3c_text_diff = float((out_a["delta_local"] - out_b["delta_local"]).abs().max().item())
    if v3c_text_diff <= 1e-6:
        raise T048WP2Error(f"V3c failed text sensitivity check: diff={v3c_text_diff}")

    # Gradient flow through semantic layers + frozen inactive heads
    model_c.train()
    opt, _, _ = core_v22.create_t044_adamw(model_c, head_mode="local_only", lr=CONT_LR, weight_decay=WEIGHT_DECAY)
    opt.zero_grad(set_to_none=True)
    out_tr = model_c(anchor_latent=anc, current_latent=cur, history_latents=hist_l, history_progress=hist_p, history_valid_mask=hist_m, text_hidden_states=th_a, text_valid_mask=tm_a, transition=trans, mode="local", anchor_param="hold_relative")
    tgt = torch.randn_like(out_tr["delta_local"])
    loss = F.smooth_l1_loss(out_tr["delta_local"], tgt, beta=HUBER_BETA)
    loss.backward()
    core_v22.verify_inactive_heads_frozen(model_c, head_mode="local_only", check_zero=True)
    sem_grads = [
        float(p.grad.abs().max().item())
        for n, p in model_c.named_parameters()
        if p.grad is not None and any(k in n for k in ("text_", "semantic", "cross_attn", "context"))
    ]
    if not sem_grads or max(sem_grads) <= 0.0 or not all(math.isfinite(g) for g in sem_grads):
        raise T048WP2Error(f"V3c semantic gradients missing or non-finite: {sem_grads}")

    # V3b negative control: insensitivity to text
    torch.manual_seed(seed)
    model_b = core_v1.build_v3_ladder_model("v3b", d_model=256, transition_hidden_dim=128, dropout=0.10)
    core_v1.apply_t032_arm_init(model_b, arm_key="arm_v3b_traj_context", seed=seed, head_mode="local_only", small_init_std=1e-4)
    model_b.to(dev).eval()
    with torch.no_grad():
        ob_a = model_b(anchor_latent=anc, current_latent=cur, history_latents=hist_l, history_progress=hist_p, history_valid_mask=hist_m, text_hidden_states=th_a, text_valid_mask=tm_a, transition=trans, mode="local", anchor_param="hold_relative")
        ob_b = model_b(anchor_latent=anc, current_latent=cur, history_latents=hist_l, history_progress=hist_p, history_valid_mask=hist_m, text_hidden_states=th_b, text_valid_mask=tm_b, transition=trans, mode="local", anchor_param="hold_relative")
    v3b_text_diff = float((ob_a["delta_local"] - ob_b["delta_local"]).abs().max().item())
    if v3b_text_diff != 0.0:
        raise T048WP2Error(f"V3b negative control failed (expected 0 text diff, got {v3b_text_diff})")

    return {
        "ok": True,
        "device": str(dev),
        "v3c_param_counts": counts_c,
        "v3c_uses_semantic": bool(getattr(model_c, "uses_semantic", False)),
        "v3c_text_diff_max_abs": v3c_text_diff,
        "v3c_semantic_grad_count": len(sem_grads),
        "v3c_semantic_grad_max": max(sem_grads),
        "v3b_uses_semantic": bool(getattr(model_b, "uses_semantic", True)),
        "v3b_text_diff_max_abs": v3b_text_diff,
    }


def _prng_hash(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")


def build_t048_matched_schedules(
    fit_ids: Sequence[str],
    *,
    warmup_updates: int = WARMUP_UPDATES,
    cont_updates: int = CONT_UPDATES,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    """Build deterministic per-seed warmup & Stage2/Stage3 continuation schedules strictly over Fit_16 ids."""
    sorted_fit = sorted(str(x) for x in fit_ids)
    if len(sorted_fit) != 80:
        raise T048WP2Error(f"Expected 80 Fit clip ids, got {len(sorted_fit)}")

    schedules_by_seed: dict[str, dict[str, Any]] = {}
    audit_hashes: dict[str, Any] = {}

    frames_32 = list(range(COARSENED_FRAMES))

    for seed in SEEDS:
        def _ordered_batches(phase_tag: str, n_updates: int) -> list[list[str]]:
            out: list[list[str]] = []
            pool: list[str] = []
            epoch_idx = 0
            while len(pool) < n_updates * batch_size:
                perm = sorted(sorted_fit, key=lambda sid: _prng_hash(f"T048-sched:{phase_tag}:seed={seed}:ep={epoch_idx}:{sid}"))
                pool.extend(perm)
                epoch_idx += 1
            for u in range(n_updates):
                out.append(pool[u * batch_size : (u + 1) * batch_size])
            return out

        warm_batches = _ordered_batches("warmup", warmup_updates)
        warm_steps: list[list[dict[str, Any]]] = []
        for u_idx, b_ids in enumerate(warm_batches):
            step_specs = [
                core_v22._sample_t044_rollout_item(
                    sid, frames_32, step_offset=u_idx, item_idx=i, k_steps=1, seed=seed, history_cap=HISTORY_CAP
                )
                for i, sid in enumerate(b_ids)
            ]
            warm_steps.append(step_specs)

        # Continuation: Stage3 uses K1 (0..half-1), K2 (half..3q-1), K4 (3q..cont-1)
        # Stage2 uses matched K1 across the exact same (step_offset, batch_ids)!
        half = cont_updates // 2
        qtr = cont_updates // 4
        cont_batches = _ordered_batches("cont", cont_updates)
        stage2_steps: list[list[dict[str, Any]]] = []
        stage3_steps: list[list[dict[str, Any]]] = []
        for u_idx, b_ids in enumerate(cont_batches):
            k_s3 = 1 if u_idx < half else (2 if u_idx < (half + qtr) else 4)
            step_off = warmup_updates + u_idx
            s2_row: list[dict[str, Any]] = []
            s3_row: list[dict[str, Any]] = []
            for i, sid in enumerate(b_ids):
                s2_row.append(
                    core_v22._sample_t044_rollout_item(
                        sid, frames_32, step_offset=step_off, item_idx=i, k_steps=1, seed=seed, history_cap=HISTORY_CAP
                    )
                )
                s3_row.append(
                    core_v22._sample_t044_rollout_item(
                        sid, frames_32, step_offset=step_off, item_idx=i, k_steps=k_s3, seed=seed, history_cap=HISTORY_CAP
                    )
                )
            stage2_steps.append(s2_row)
            stage3_steps.append(s3_row)

        schedules_by_seed[str(seed)] = {
            "warmup": warm_steps,
            "stage2": stage2_steps,
            "stage3": stage3_steps,
        }
        audit_hashes[str(seed)] = {
            "warmup_sha256": sha256_json(warm_steps),
            "stage2_sha256": sha256_json(stage2_steps),
            "stage3_sha256": sha256_json(stage3_steps),
            "warmup_updates": warmup_updates,
            "cont_updates": cont_updates,
            "stage3_k_counts": {
                "k1": half,
                "k2": qtr,
                "k4": cont_updates - half - qtr,
            },
        }

    return {
        "schema_version": "stc-t048-wp2-schedule-v1",
        "fit_clips_count": len(sorted_fit),
        "batch_size": batch_size,
        "coarsened_frames": COARSENED_FRAMES,
        "audit_by_seed": audit_hashes,
        "schedules_by_seed": schedules_by_seed,
    }


def materialize_wp2_batch(
    specs: Sequence[Mapping[str, Any]],
    *,
    tensor_store: Mapping[str, Mapping[str, Any]],
    text_variant: str,
) -> list[dict[str, Any]]:
    """Build causal rollout batch items using real L1 text_hidden & attention_mask (`text_valid_mask`)."""
    items: list[dict[str, Any]] = []
    for sp in specs:
        sid = str(sp["id_movi"])
        rec = tensor_store[sid]
        if rec["cohort_bucket"] == "probe":
            raise T048WP2Error(f"PROBE LEAKAGE REFUSED during training batch assembly: {sid}")
        txt = rec["texts"][text_variant]
        item = core_v22.build_rollout_item_tensors(
            dict(sp),
            image_f32=rec["vis_32"],
            unclip_f32=rec["prior"],
            text_hidden_f32=txt["hidden"],
        )
        # Replace all-ones dummy mask with exact CLIP attention_mask from L1 text bundle
        item["causal_prefix_inputs"]["text_valid_mask"] = txt["mask"].clone()
        items.append(item)
    return items


def build_unit_roster() -> list[dict[str, Any]]:
    """Canonical ordered list of all 18 WP2 units (6 warmup + 12 continuation = 7,680 updates)."""
    units: list[dict[str, Any]] = []
    for text_var in ("l1_natural", "l1_typed"):
        for seed in SEEDS:
            units.append(
                {
                    "unit_id": f"warmup_{text_var}_s{seed}",
                    "phase": "warmup",
                    "text_variant": text_var,
                    "arm_id": f"warmup_{text_var}",
                    "arm_policy": "stage2_tf",
                    "seed": int(seed),
                    "total_updates": WARMUP_UPDATES,
                    "parent_unit_id": None,
                }
            )
    for arm_id in ("B00", "B01", "B10", "B11"):
        spec = ARMS[arm_id]
        for seed in SEEDS:
            units.append(
                {
                    "unit_id": f"cont_{arm_id}_s{seed}",
                    "phase": "cont",
                    "text_variant": spec["text_variant"],
                    "arm_id": arm_id,
                    "stage": spec["stage"],
                    "arm_policy": spec["cont_policy"],
                    "seed": int(seed),
                    "total_updates": CONT_UPDATES,
                    "parent_unit_id": f"warmup_{spec['text_variant']}_s{seed}",
                }
            )
    return units


def evaluate_model_on_probe(
    model: torch.nn.Module,
    *,
    arm_id: str,
    seed: int,
    text_variant: str,
    tensor_store: Mapping[str, Mapping[str, Any]],
    mismatch_map: Mapping[str, Any],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Evaluate one trained checkpoint on all 40 Probe clips (correct, wrong-caption, train-mean, Persistence)."""
    model.to(device).eval()
    fit_moving = [r for r in tensor_store.values() if r["cohort_bucket"] != "probe" and not r["is_static_counterfactual"]]
    probe_clips = sorted((r for r in tensor_store.values() if r["cohort_bucket"] == "probe"), key=lambda r: r["sample_id"])
    donor_by_sid = {str(e["sample_id"]): str(e["donor_sample_id"]) for e in mismatch_map["entries"]}

    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for w_name, w_spec in EVAL_WINDOWS.items():
            pref_ords: list[int] = list(w_spec["prefix_ordinals"])
            tgt_ords: list[int] = list(w_spec["target_ordinals"])
            start_ord = pref_ords[-1]

            # Train-only constant mean cumulative displacement vector across Fit moving clips
            fit_disps = [r["vis_32"][tgt_ords[-1]] - r["vis_32"][start_ord] for r in fit_moving]
            mean_fit_disp = torch.stack(fit_disps, dim=0).mean(dim=0).to(device)  # [1280]
            mean_fit_norm = float(torch.linalg.vector_norm(mean_fit_disp).item())

            for clip in probe_clips:
                sid = str(clip["sample_id"])
                donor_sid = donor_by_sid[sid]
                donor_clip = tensor_store[donor_sid]

                e0 = clip["vis_32"][0:1].to(device)
                z0 = clip["prior"].to(device)  # [1, 1280]
                pref_proxy = (z0 + (clip["vis_32"][pref_ords].to(device) - e0)).unsqueeze(0)  # [1, Lp, 1280]
                pref_prog = torch.tensor([[float(o) / float(COARSENED_FRAMES - 1) for o in pref_ords]], dtype=torch.float32, device=device)
                pref_mask = torch.ones((1, len(pref_ords)), dtype=torch.bool, device=device)
                cur_start = pref_proxy[:, -1, :]  # [1, 1280]

                tgt_proxy_seq = z0 + (clip["vis_32"][tgt_ords].to(device) - e0)  # [K, 1280]
                gt_cum_disp = tgt_proxy_seq[-1] - cur_start[0]  # [1280] (equals E[tgt[-1]] - E[start])
                gt_disp_norm = float(torch.linalg.vector_norm(gt_cum_disp).item())

                def _rollout_with_text(th: torch.Tensor, tm: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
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
                    return torch.stack(preds, dim=0), preds

                txt_corr = clip["texts"][text_variant]
                txt_wrong = donor_clip["texts"][text_variant]
                pred_corr, _ = _rollout_with_text(txt_corr["hidden"].to(device), txt_corr["mask"].to(device))
                pred_wrong, _ = _rollout_with_text(txt_wrong["hidden"].to(device), txt_wrong["mask"].to(device))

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

                # Mean per-step directional cosine across k=1..4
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
                        "stage": ARMS[arm_id]["stage"],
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


def paired_group_bootstrap(
    group_deltas: Sequence[float],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    rng_seed: int = BOOTSTRAP_RNG_SEED,
) -> dict[str, Any]:
    """Deterministic B=2000 percentile bootstrap over the 8 Probe groups."""
    vals = [float(x) for x in group_deltas]
    n = len(vals)
    if n == 0:
        raise T048WP2Error("Empty group_deltas for bootstrap")
    rng = random.Random(int(rng_seed))
    boots: list[float] = []
    for _ in range(int(n_resamples)):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / float(n))
    boots.sort()
    lo_idx = max(0, int(math.floor(0.025 * (n_resamples - 1))))
    hi_idx = min(n_resamples - 1, int(math.ceil(0.975 * (n_resamples - 1))))
    return {
        "n_groups": n,
        "resamples": int(n_resamples),
        "rng_seed": int(rng_seed),
        "mean": float(sum(vals) / float(n)),
        "ci_low": float(boots[lo_idx]),
        "ci_high": float(boots[hi_idx]),
        "boot_p_gt_0": float(sum(1 for b in boots if b > 0.0) / float(n_resamples)),
        "boot_p_lt_0": float(sum(1 for b in boots if b < 0.0) / float(n_resamples)),
    }


def compute_probe_statistics(
    per_clip_rows: Sequence[Mapping[str, Any]],
    *,
    window: str = "anchor_start_k4",
) -> dict[str, Any]:
    """Compute per-arm/per-seed tables, static controls, factorial interaction, and B=2000 group CIs."""
    w_rows = [r for r in per_clip_rows if r["window"] == window]
    arms = ("B00", "B01", "B10", "B11")

    arm_seed_metrics: dict[str, dict[str, Any]] = {}
    for arm_id in arms:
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
                "moving_32_step_dir_cos_mean": float(statistics.mean(r["step_dir_cos_mean"] for r in mov)),
                "moving_32_mag_ratio_correct": float(statistics.mean(r["mag_ratio_correct"] for r in mov)),
                "moving_32_mag_mae_correct": float(statistics.mean(r["mag_mae_correct"] for r in mov)),
                "moving_32_sl1_correct": float(statistics.mean(r["sl1_correct"] for r in mov)),
                "moving_32_sl1_persistence": float(statistics.mean(r["sl1_persistence"] for r in mov)),
                "static_8_gt_disp_norm_mean": float(statistics.mean(r["gt_disp_norm"] for r in sta)),
                "static_8_false_no_motion_gt_zero_count": int(sum(1 for r in sta if r["gt_disp_norm"] < 1e-6)),
                "static_8_pred_norm_correct": float(statistics.mean(r["pred_disp_norm_correct"] for r in sta)),
                "static_8_pred_norm_false_motion": float(statistics.mean(r["pred_disp_norm_wrong"] for r in sta)),
                "static_8_false_motion_excess_norm": float(statistics.mean(r["pred_disp_norm_wrong"] - r["pred_disp_norm_correct"] for r in sta)),
                "static_8_sl1_correct": float(statistics.mean(r["sl1_correct"] for r in sta)),
                "static_8_sl1_persistence": float(statistics.mean(r["sl1_persistence"] for r in sta)),
            }

    # Index by (arm_id, seed, group_id) averaged across the group's moving clips (4/group) and all clips (5/group)
    probe_groups = sorted(set(str(r["group_id"]) for r in w_rows))

    def _grp_val(arm_id: str, seed: int, gid: str, field: str, moving_only: bool) -> float:
        vals = [
            float(r[field])
            for r in w_rows
            if r["arm_id"] == arm_id and int(r["seed"]) == seed and r["group_id"] == gid and (not moving_only or not r["is_static_counterfactual"])
        ]
        return float(statistics.mean(vals))

    def _contrast_across_groups(
        metric_name: str,
        fn_grp: Any,
        *,
        favorable_sign: str,
    ) -> dict[str, Any]:
        # Average across 3 seeds per group for pooled 8-group bootstrap + report per-seed means
        per_group = [float(statistics.mean(fn_grp(gid, s) for s in SEEDS)) for gid in probe_groups]
        boot = paired_group_bootstrap(per_group)
        per_seed = {str(s): float(statistics.mean(fn_grp(gid, s) for gid in probe_groups)) for s in SEEDS}
        if favorable_sign == "gt0":
            seed_signs = all(v > 0.0 for v in per_seed.values())
        else:
            seed_signs = all(v < 0.0 for v in per_seed.values())
        return {
            "metric": metric_name,
            "favorable_sign": favorable_sign,
            "bootstrap": boot,
            "per_group_values": dict(zip(probe_groups, per_group)),
            "per_seed_means": per_seed,
            "all_3_seeds_same_favorable_sign": bool(seed_signs),
        }

    contrasts = {
        "stage3_vs_stage2_natural_dir_cos": _contrast_across_groups(
            "dir_cos(B10 - B00) on Probe moving",
            lambda g, s: _grp_val("B10", s, g, "dir_cos_correct", True) - _grp_val("B00", s, g, "dir_cos_correct", True),
            favorable_sign="gt0",
        ),
        "stage3_vs_stage2_typed_dir_cos": _contrast_across_groups(
            "dir_cos(B11 - B01) on Probe moving",
            lambda g, s: _grp_val("B11", s, g, "dir_cos_correct", True) - _grp_val("B01", s, g, "dir_cos_correct", True),
            favorable_sign="gt0",
        ),
        "typed_vs_natural_stage2_dir_cos": _contrast_across_groups(
            "dir_cos(B01 - B00) on Probe moving",
            lambda g, s: _grp_val("B01", s, g, "dir_cos_correct", True) - _grp_val("B00", s, g, "dir_cos_correct", True),
            favorable_sign="gt0",
        ),
        "typed_vs_natural_stage3_dir_cos": _contrast_across_groups(
            "dir_cos(B11 - B10) on Probe moving",
            lambda g, s: _grp_val("B11", s, g, "dir_cos_correct", True) - _grp_val("B10", s, g, "dir_cos_correct", True),
            favorable_sign="gt0",
        ),
        "factorial_interaction_dir_cos": _contrast_across_groups(
            "(B11 - B01) - (B10 - B00) dir_cos on Probe moving",
            lambda g, s: (_grp_val("B11", s, g, "dir_cos_correct", True) - _grp_val("B01", s, g, "dir_cos_correct", True))
            - (_grp_val("B10", s, g, "dir_cos_correct", True) - _grp_val("B00", s, g, "dir_cos_correct", True)),
            favorable_sign="gt0",
        ),
        "factorial_interaction_sl1": _contrast_across_groups(
            "(B11 - B01) - (B10 - B00) SL1 on Probe all40",
            lambda g, s: (_grp_val("B11", s, g, "sl1_correct", False) - _grp_val("B01", s, g, "sl1_correct", False))
            - (_grp_val("B10", s, g, "sl1_correct", False) - _grp_val("B00", s, g, "sl1_correct", False)),
            favorable_sign="lt0",
        ),
    }

    for arm_id in arms:
        contrasts[f"{arm_id}_specificity_correct_minus_wrong_cos"] = _contrast_across_groups(
            f"{arm_id} (correct - wrong caption) dir_cos on Probe moving",
            lambda g, s, a=arm_id: _grp_val(a, s, g, "dir_cos_correct", True) - _grp_val(a, s, g, "dir_cos_wrong", True),
            favorable_sign="gt0",
        )
        contrasts[f"{arm_id}_vs_train_mean_dir_cos"] = _contrast_across_groups(
            f"{arm_id} (correct - fit_mean_baseline) dir_cos on Probe moving",
            lambda g, s, a=arm_id: _grp_val(a, s, g, "dir_cos_correct", True) - _grp_val(a, s, g, "dir_cos_mean_fit", True),
            favorable_sign="gt0",
        )
        contrasts[f"{arm_id}_sl1_vs_persistence"] = _contrast_across_groups(
            f"{arm_id} (model_sl1 - persistence_sl1) on Probe all40",
            lambda g, s, a=arm_id: _grp_val(a, s, g, "sl1_correct", False) - _grp_val(a, s, g, "sl1_persistence", False),
            favorable_sign="lt0",
        )

    pooled_by_arm: dict[str, dict[str, float]] = {}
    for arm_id in arms:
        keys = list(arm_seed_metrics[arm_id][str(SEEDS[0])].keys())
        pooled_by_arm[arm_id] = {
            k: float(statistics.mean(arm_seed_metrics[arm_id][str(s)][k] for s in SEEDS))
            for k in keys
        }

    return {
        "schema_version": "stc-t048-probe-stats-v1",
        "window": window,
        "probe_groups": probe_groups,
        "arm_seed_metrics": arm_seed_metrics,
        "pooled_by_arm": pooled_by_arm,
        "contrasts": contrasts,
    }
