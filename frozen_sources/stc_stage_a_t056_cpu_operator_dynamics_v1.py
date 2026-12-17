#!/usr/bin/env python3
"""STC-T056 Consolidated CPU-Only Operator Dynamics Diagnostics (v1).

Strict scientific & custody invariants:
- Strictly CPU-only execution (`0` GPU calls, `0` new K22 Prior calls, `0` decoder calls).
- Zero optimizer / weight updates; frozen seed=42 Arm A and Arm B endpoints only.
- Preserves prior immutable releases (T032..T055-B); zero access to sealed split tensors.
- Reuses exact verified cached inputs from T055-B (`work/t055b_prior_embeds.npz`)
  and verifies N=5 / Independent latent parity before running novel trajectories.
- Separates legal internal T032 transition control (`N=5, 15, 30`) from the intentionally
  off-contract / inconsistent `ExtAlpha` descriptor intervention (`M=15, alpha=1/3, dt_query=0.2`).
- Audits actual seed=42 TRAIN364 training-step and joint coordinate/history support, and executes
  a paired step-17 history-eviction control at `N=30` (`history_cap=16`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_unified_trainer_core_v2_2 as t044  # noqa: E402
import stc_stage_a_t053_full_trainer_core_v2 as t053  # noqa: E402
import stc_stage_a_t055_frozen_visual_core_v1 as t055_core  # noqa: E402
import stc_stage_a_t055b_historical_prompts_core_v1 as t055b  # noqa: E402

T056_CORE_SCHEMA = "stage-a-t056-cpu-operator-dynamics-v1"
T056_PLAN_SCHEMA = "stage-a-t056-frozen-execution-plan-v1"
T056_PARITY_SCHEMA = "stage-a-t056-n5-parity-receipt-v1"
T056_SUPPORT_SCHEMA = "stage-a-t056-train364-schedule-support-v1"
T056_EVICTION_SCHEMA = "stage-a-t056-eviction-paired-control-v1"
T056_METRICS_SCHEMA = "stage-a-t056-cpu-metrics-summary-v1"
T056_LEDGER_SCHEMA = "stage-a-t056-cpu-call-ledger-v1"
T056_FIGSPEC_SCHEMA = "stage-a-t056-figure-specs-v1"

COMMON_P_GRID: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
EXT_ALPHA_M = 15
EXT_ALPHA_SCALE = 1.0 / 3.0
EXT_ALPHA_DT_QUERY = 0.2
PARITY_TOL = 1e-5
PROSPECTIVE_GPU_CORE_PROMPTS: tuple[str, ...] = ("battement_frappe", "green_suit", "phoenix_monet")
PROSPECTIVE_GPU_CALL_CEILING = 92

ARM_SHORT_MAP: dict[str, str] = {
    t055b.ARM_A_KEY: "arm_a",
    t055b.ARM_B_KEY: "arm_b",
}

REGIME_SPECS: tuple[dict[str, Any], ...] = (
    {
        "regime_id": "persistence",
        "label": "Persistence (z0 hold)",
        "kind": "baseline_hold",
        "n_steps": 0,
        "legal_t032": True,
        "common_ords": (0, 1, 2, 3, 4, 5),
    },
    {
        "regime_id": "independent",
        "label": "Independent (K=1 direct from z0)",
        "kind": "independent",
        "n_steps": 5,
        "dt_actual": 0.2,
        "legal_t032": True,
        "common_ords": (0, 1, 2, 3, 4, 5),
    },
    {
        "regime_id": "internal_n5",
        "label": "Internal N=5 (dt=0.2000)",
        "kind": "internal_recursive",
        "n_steps": 5,
        "dt_actual": 0.2,
        "legal_t032": True,
        "common_ords": (0, 1, 2, 3, 4, 5),
    },
    {
        "regime_id": "internal_n15",
        "label": "Internal N=15 (dt=1/15=0.0667)",
        "kind": "internal_recursive",
        "n_steps": 15,
        "dt_actual": 1.0 / 15.0,
        "legal_t032": True,
        "common_ords": (0, 3, 6, 9, 12, 15),
    },
    {
        "regime_id": "internal_n30",
        "label": "Internal N=30 (dt=1/30=0.0333)",
        "kind": "internal_recursive",
        "n_steps": 30,
        "dt_actual": 1.0 / 30.0,
        "legal_t032": True,
        "common_ords": (0, 6, 12, 18, 24, 30),
    },
    {
        "regime_id": "ext_alpha_m15_dt02_a1_3",
        "label": "ExtAlpha (M=15, dt_query=0.2, alpha=1/3, OFF-CONTRACT)",
        "kind": "ext_alpha_inconsistent",
        "n_steps": 15,
        "dt_actual": 1.0 / 15.0,
        "dt_query": 0.2,
        "alpha": 1.0 / 3.0,
        "legal_t032": False,
        "intervention_label": "ARTIFICIAL_INCONSISTENT_DESCRIPTOR_QUERY",
        "common_ords": (0, 3, 6, 9, 12, 15),
    },
)


class T056Error(RuntimeError):
    """Fail-closed error for STC-T056 CPU diagnostics."""


def _sha256_file(path: Path) -> str:
    return t055b.sha256_file(path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    t055b.atomic_write_json(path, payload)


def _cosine_vec(a: torch.Tensor, b: torch.Tensor) -> tuple[float | None, bool]:
    a_f = a.reshape(-1).to(dtype=torch.float32)
    b_f = b.reshape(-1).to(dtype=torch.float32)
    na = float(torch.linalg.vector_norm(a_f).item())
    nb = float(torch.linalg.vector_norm(b_f).item())
    if na <= 1e-8 or nb <= 1e-8:
        return None, False
    val = float(torch.dot(a_f, b_f).item() / (na * nb))
    val = max(-1.0, min(1.0, val))
    return val, True


class CountingModelWrapper:
    """Wrap a frozen V3 model to count exact CPU forward passes by regime tag."""

    def __init__(self, model: torch.nn.Module, arm_key: str, ledger: list[dict[str, Any]]) -> None:
        self._model = model
        self._arm_key = arm_key
        self._ledger = ledger
        self.current_tag = "untagged"
        self.current_prompt_id = "none"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        tr = kwargs.get("transition")
        tr_list = [float(x) for x in tr[0].detach().cpu().tolist()] if isinstance(tr, torch.Tensor) else None
        hist_len = int(kwargs["history_latents"].size(1)) if isinstance(kwargs.get("history_latents"), torch.Tensor) else None
        is_zero = tr_list is not None and all(abs(x) == 0.0 for x in tr_list)
        tag = f"{self.current_tag}_zero_probe" if is_zero else self.current_tag
        self._ledger.append(
            {
                "call_index": len(self._ledger),
                "prompt_id": self.current_prompt_id,
                "arm_key": self._arm_key,
                "category": tag,
                "history_len": hist_len,
                "transition": tr_list,
            }
        )
        return self._model(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def build_ext_alpha_descriptor(
    core_v1: Any,
    *,
    m_steps: int,
    step_k: int,
    dt_query: float = EXT_ALPHA_DT_QUERY,
) -> tuple[list[float], list[float]]:
    """Build off-contract ExtAlpha descriptor from a copy of canonical N=m_steps coords.

    Overrides ONLY slots 0 (local_step) and 4 (abs local_step) to dt_query while keeping
    physical progress and anchor_step = k / m_steps. Never mutates the canonical descriptor.
    """
    if not (1 <= int(step_k) <= int(m_steps)):
        raise T056Error(f"Invalid step_k={step_k} for m_steps={m_steps}")
    canon = list(core_v1.schedule_coords_5tuple(int(m_steps) + 1, int(step_k) - 1, int(step_k)))
    ext = list(canon)
    ext[0] = float(dt_query)
    ext[4] = abs(float(dt_query))
    return ext, canon


def build_paired_eviction_histories(
    all_states: Sequence[torch.Tensor],
    all_progs: Sequence[float],
    *,
    history_cap: int = 16,
) -> dict[str, dict[str, Any]]:
    """Construct standard cap-16, alternate cap-16 (drop ord 8), and OOD uncapped len-17 histories.

    Intended specifically at step 17 query (where ordinals 0..16 exist: 17 states total).
    """
    if len(all_states) != len(all_progs):
        raise T056Error("all_states and all_progs length mismatch")
    n_avail = len(all_states)
    if n_avail != int(history_cap) + 1:
        raise T056Error(f"Expected exactly {history_cap + 1} states at first eviction, got {n_avail}")

    keep_tail = int(history_cap) - 1
    std_ords = [0, *list(range(n_avail - keep_tail, n_avail))]
    drop_mid = 8
    alt_ords = [i for i in range(n_avail) if i != drop_mid]
    uncapped_ords = list(range(n_avail))

    def _pack(ords: list[int], label: str) -> dict[str, Any]:
        h_lat = torch.stack([all_states[i].reshape(-1) for i in ords], dim=0).unsqueeze(0)
        h_prog = torch.tensor([[float(all_progs[i]) for i in ords]], dtype=torch.float32)
        h_mask = torch.ones((1, len(ords)), dtype=torch.bool)
        return {
            "branch_id": label,
            "retained_ordinals": ords,
            "retained_progress": [round(float(all_progs[i]), 6) for i in ords],
            "history_len": len(ords),
            "hist_lat": h_lat,
            "hist_prog": h_prog,
            "hist_mask": h_mask,
        }

    return {
        "standard_cap16_drop_ord1": _pack(std_ords, "standard_cap16_drop_ord1"),
        "alt_cap16_drop_ord8": _pack(alt_ords, "alt_cap16_drop_ord8"),
        "uncapped_len17_ood": _pack(uncapped_ords, "uncapped_len17_ood"),
    }


def rollout_internal_with_trace(
    *,
    model: Any,
    core_v1: Any,
    anchor_lat: torch.Tensor,
    text_h: torch.Tensor,
    text_m: torch.Tensor,
    n_steps: int,
    history_cap: int = 16,
) -> dict[str, Any]:
    """Run legal closed-loop V3 rollout over N uniform steps while recording full history & step telemetry."""
    dev = anchor_lat.device
    n_frames = int(n_steps) + 1
    dt_actual = 1.0 / float(n_steps)

    cur_state = anchor_lat.clone()
    all_states: list[torch.Tensor] = [anchor_lat.detach().cpu().clone()]
    all_progs: list[float] = [0.0]

    hist_lat = anchor_lat.unsqueeze(1)
    hist_prog = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    hist_mask = torch.ones((1, 1), dtype=torch.bool, device=dev)
    retained_ords: list[int] = [0]

    eviction_count = 0
    first_eviction_after_step: int | None = None
    first_affected_query_step: int | None = None
    step_records: list[dict[str, Any]] = []
    snapshots_before_step17: dict[str, Any] | None = None

    with torch.no_grad():
        for k in range(1, int(n_steps) + 1):
            # Track exact retained history before query k
            if retained_ords != [0] and len(retained_ords) == int(history_cap) and first_eviction_after_step is not None and first_affected_query_step is None:
                first_affected_query_step = int(k)

            if int(n_steps) == 30 and k == 17:
                snapshots_before_step17 = {
                    "cur_state": cur_state.detach().cpu().clone(),
                    "all_states_0_to_16": [s.clone() for s in all_states],
                    "all_progs_0_to_16": list(all_progs),
                    "standard_retained_ords": list(retained_ords),
                    "coord_5": core_v1.schedule_coords_5tuple(n_frames, k - 1, k),
                }

            expected_prog = [float(o) / float(n_steps) for o in retained_ords]
            obs_prog = [float(x) for x in hist_prog[0].detach().cpu().tolist()]
            if len(obs_prog) != len(expected_prog) or max(abs(a - b) for a, b in zip(obs_prog, expected_prog)) > 1e-6:
                raise T056Error(f"History progress tracking mismatch at step {k}: {obs_prog} != {expected_prog}")

            coord_5 = core_v1.schedule_coords_5tuple(n_frames, k - 1, k)
            coord_t = torch.tensor([coord_5], dtype=torch.float32, device=dev)
            out = model(
                anchor_latent=anchor_lat,
                current_latent=cur_state,
                history_latents=hist_lat,
                history_progress=hist_prog,
                history_valid_mask=hist_mask,
                text_hidden_states=text_h,
                text_valid_mask=text_m,
                transition=coord_t,
                mode="local",
            )
            pred_d = out["delta_local"]
            if not bool(torch.all(torch.isfinite(pred_d))):
                raise T056Error(f"Non-finite delta_local at N={n_steps} step={k}")

            next_state = (cur_state + pred_d).detach()
            delta_norm = float(torch.linalg.vector_norm(pred_d).item())

            if snapshots_before_step17 is not None and int(k) == 17:
                snapshots_before_step17["standard_delta_local"] = pred_d.detach().cpu().clone()

            # Compute post-step capped history ordinals via t044 helper
            pre_ords = list(retained_ords)
            p_next_val = float(k) / float(n_steps)
            p_next = torch.tensor([p_next_val], dtype=torch.float32, device=dev)
            hist_lat, hist_prog, hist_mask = t044._append_capped_history(
                hist_lat, hist_prog, hist_mask, next_state, p_next, history_cap=history_cap
            )
            unclipped_ords = [*pre_ords, int(k)]
            if len(unclipped_ords) > int(history_cap):
                keep_tail = int(history_cap) - 1
                post_ords = [0, *unclipped_ords[-keep_tail:]]
                evicted_now = [o for o in unclipped_ords if o not in post_ords]
                eviction_count += len(evicted_now)
                if first_eviction_after_step is None:
                    first_eviction_after_step = int(k)
            else:
                post_ords = unclipped_ords
                evicted_now = []
            retained_ords = post_ords

            cur_state = next_state
            all_states.append(cur_state.detach().cpu().clone())
            all_progs.append(p_next_val)

            step_records.append(
                {
                    "step_k": int(k),
                    "from_ord": int(k - 1),
                    "to_ord": int(k),
                    "p_prev": float(k - 1) / float(n_steps),
                    "p_next": p_next_val,
                    "coord_5": [float(x) for x in coord_5],
                    "delta_norm": delta_norm,
                    "step_norm_over_dt": delta_norm / dt_actual,
                    "state_norm": float(torch.linalg.vector_norm(cur_state).item()),
                    "l2_from_z0": float(torch.linalg.vector_norm(cur_state - anchor_lat).item()),
                    "history_len_at_query": len(pre_ords),
                    "retained_ords_at_query": pre_ords,
                    "retained_ords_after_append": post_ords,
                    "evicted_ords_after_append": evicted_now,
                }
            )

    return {
        "states_list": all_states,
        "progs_list": all_progs,
        "states_by_ordinal": {idx: s for idx, s in enumerate(all_states)},
        "step_records": step_records,
        "eviction_count": eviction_count,
        "first_eviction_after_step": first_eviction_after_step,
        "first_affected_query_step": first_affected_query_step,
        "snapshots_before_step17": snapshots_before_step17,
        "final_coord_5": step_records[-1]["coord_5"],
        "final_hist_lat": hist_lat,
        "final_hist_prog": hist_prog,
        "final_hist_mask": hist_mask,
    }


def rollout_ext_alpha_inconsistent(
    *,
    model: Any,
    core_v1: Any,
    anchor_lat: torch.Tensor,
    text_h: torch.Tensor,
    text_m: torch.Tensor,
    m_steps: int = EXT_ALPHA_M,
    alpha: float = EXT_ALPHA_SCALE,
    dt_query: float = EXT_ALPHA_DT_QUERY,
    history_cap: int = 16,
) -> dict[str, Any]:
    """Run intentionally off-contract ExtAlpha descriptor intervention on frozen V3 model."""
    dev = anchor_lat.device
    dt_actual = 1.0 / float(m_steps)
    cur_state = anchor_lat.clone()
    all_states: list[torch.Tensor] = [anchor_lat.detach().cpu().clone()]
    all_progs: list[float] = [0.0]
    hist_lat = anchor_lat.unsqueeze(1)
    hist_prog = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    hist_mask = torch.ones((1, 1), dtype=torch.bool, device=dev)
    retained_ords: list[int] = [0]
    step_records: list[dict[str, Any]] = []

    with torch.no_grad():
        for k in range(1, int(m_steps) + 1):
            p_prev = float(k - 1) / float(m_steps)
            p_next = float(k) / float(m_steps)
            if p_prev > 1.0 or p_next > 1.0:
                raise T056Error(f"Progress exceeded 1.0 in ExtAlpha: p_prev={p_prev}, p_next={p_next}")
            ext_5, canon_5 = build_ext_alpha_descriptor(
                core_v1, m_steps=int(m_steps), step_k=k, dt_query=float(dt_query)
            )
            if abs(ext_5[1] - p_next) > 1e-6 or abs(ext_5[2] - p_prev) > 1e-6 or abs(ext_5[3] - p_next) > 1e-6:
                raise T056Error(f"ExtAlpha modified wrong coordinate slots: {ext_5} vs {canon_5}")
            coord_t = torch.tensor([ext_5], dtype=torch.float32, device=dev)
            out = model(
                anchor_latent=anchor_lat,
                current_latent=cur_state,
                history_latents=hist_lat,
                history_progress=hist_prog,
                history_valid_mask=hist_mask,
                text_hidden_states=text_h,
                text_valid_mask=text_m,
                transition=coord_t,
                mode="local",
            )
            raw_delta = out["delta_local"]
            applied_delta = float(alpha) * raw_delta
            raw_norm = float(torch.linalg.vector_norm(raw_delta).item())
            app_norm = float(torch.linalg.vector_norm(applied_delta).item())
            if raw_norm > 1e-8 and abs((app_norm / raw_norm) - float(alpha)) > 1e-5:
                raise T056Error(f"ExtAlpha scaling check failed: app/raw={app_norm/raw_norm} != {alpha}")
            if not bool(torch.all(torch.isfinite(applied_delta))):
                raise T056Error(f"Non-finite applied_delta in ExtAlpha step={k}")

            cur_state = (cur_state + applied_delta).detach()
            all_states.append(cur_state.detach().cpu().clone())
            all_progs.append(p_next)
            pre_ords = list(retained_ords)
            p_tensor = torch.tensor([p_next], dtype=torch.float32, device=dev)
            hist_lat, hist_prog, hist_mask = t044._append_capped_history(
                hist_lat, hist_prog, hist_mask, cur_state, p_tensor, history_cap=history_cap
            )
            retained_ords.append(int(k))
            step_records.append(
                {
                    "step_k": int(k),
                    "p_prev": p_prev,
                    "p_next": p_next,
                    "canonical_coord_5": canon_5,
                    "ext_alpha_coord_5": ext_5,
                    "raw_delta_norm": raw_norm,
                    "applied_delta_norm": app_norm,
                    "step_norm_over_dt": app_norm / dt_actual,
                    "state_norm": float(torch.linalg.vector_norm(cur_state).item()),
                    "l2_from_z0": float(torch.linalg.vector_norm(cur_state - anchor_lat).item()),
                    "history_len_at_query": len(pre_ords),
                    "retained_ords_at_query": pre_ords,
                }
            )

    return {
        "states_list": all_states,
        "progs_list": all_progs,
        "states_by_ordinal": {idx: s for idx, s in enumerate(all_states)},
        "step_records": step_records,
    }


def compute_regime_metrics(
    *,
    anchor_lat: torch.Tensor,
    native_states: Sequence[torch.Tensor],
    native_progs: Sequence[float],
    common_ords: Sequence[int],
) -> dict[str, Any]:
    """Compute native and common-grid geometric trajectory metrics with strict validity checks."""
    if len(native_states) != len(native_progs):
        raise T056Error("native_states and native_progs length mismatch")
    anchor_f = anchor_lat.reshape(-1).to(dtype=torch.float32)
    vecs = [s.reshape(-1).to(dtype=torch.float32) for s in native_states]
    all_finite = all(bool(torch.all(torch.isfinite(v))) for v in vecs)

    native_diffs = [vecs[i] - vecs[i - 1] for i in range(1, len(vecs))]
    native_step_norms = [float(torch.linalg.vector_norm(d).item()) for d in native_diffs]
    native_dts = [float(native_progs[i]) - float(native_progs[i - 1]) for i in range(1, len(native_progs))]
    step_norm_over_dt = [
        (sn / dt if dt > 1e-12 else None) for sn, dt in zip(native_step_norms, native_dts)
    ]

    cum_native = float(sum(native_step_norms))
    net_disp = float(torch.linalg.vector_norm(vecs[-1] - anchor_f).item())
    straight_native = (net_disp / cum_native) if cum_native > 1e-8 else None

    adj_cos_native: list[dict[str, Any]] = []
    for idx in range(1, len(native_diffs)):
        c_val, valid = _cosine_vec(native_diffs[idx - 1], native_diffs[idx])
        adj_cos_native.append({"pair_index": idx, "from_step": idx, "to_step": idx + 1, "cosine": c_val, "valid": valid})
    valid_native_cos = [x["cosine"] for x in adj_cos_native if x["valid"] and x["cosine"] is not None]

    # Common grid (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    common_vecs = [vecs[o] for o in common_ords]
    common_diffs = [common_vecs[i] - common_vecs[i - 1] for i in range(1, len(common_vecs))]
    common_step_norms = [float(torch.linalg.vector_norm(d).item()) for d in common_diffs]
    cum_common = float(sum(common_step_norms))
    straight_common = (net_disp / cum_common) if cum_common > 1e-8 else None

    adj_cos_common: list[dict[str, Any]] = []
    for idx in range(1, len(common_diffs)):
        c_val, valid = _cosine_vec(common_diffs[idx - 1], common_diffs[idx])
        adj_cos_common.append({"pair_index": idx, "cosine": c_val, "valid": valid})
    valid_common_cos = [x["cosine"] for x in adj_cos_common if x["valid"] and x["cosine"] is not None]

    final_cos, final_cos_valid = _cosine_vec(anchor_f, vecs[-1])

    common_grid_norms = [
        {
            "p": float(COMMON_P_GRID[idx]),
            "ord": int(o),
            "norm": float(torch.linalg.vector_norm(common_vecs[idx]).item()),
            "l2_from_z0": float(torch.linalg.vector_norm(common_vecs[idx] - anchor_f).item()),
            "cos_vs_z0": _cosine_vec(anchor_f, common_vecs[idx])[0],
        }
        for idx, o in enumerate(common_ords)
    ]

    valid_rates = [x for x in step_norm_over_dt if x is not None]
    out: dict[str, Any] = {
        "all_finite": all_finite,
        "net_displacement_l2": net_disp,
        "cumulative_path_l2_native": cum_native,
        "cumulative_path_l2_common": cum_common,
        "straightness_native": straight_native,
        "straightness_common": straight_common,
        "final_cos_vs_z0": final_cos,
        "final_cos_valid": final_cos_valid,
        "native_step_norms": native_step_norms,
        "step_norm_over_dt": valid_rates,
        "step_norm_over_dt_mean": float(np.mean(valid_rates)) if valid_rates else None,
        "step_norm_over_dt_min": float(np.min(valid_rates)) if valid_rates else None,
        "step_norm_over_dt_max": float(np.max(valid_rates)) if valid_rates else None,
        "adjacent_cos_native": adj_cos_native,
        "adjacent_cos_native_valid_count": len(valid_native_cos),
        "adjacent_cos_native_total_pairs": len(adj_cos_native),
        "adjacent_cos_native_mean": float(np.mean(valid_native_cos)) if valid_native_cos else None,
        "adjacent_cos_native_min": float(np.min(valid_native_cos)) if valid_native_cos else None,
        "adjacent_cos_common": adj_cos_common,
        "adjacent_cos_common_valid_count": len(valid_common_cos),
        "adjacent_cos_common_total_pairs": len(adj_cos_common),
        "adjacent_cos_common_mean": float(np.mean(valid_common_cos)) if valid_common_cos else None,
        "common_grid_points": common_grid_norms,
    }

    if len(native_diffs) == 30:
        pre_rates = valid_rates[:15]  # steps 1..15 -> p <= 0.50
        post_rates = valid_rates[15:]  # steps 16..30 -> p > 0.50
        # Split adjacent cosines by boundary: pairs (1->2 .. 14->15) vs step15->16, step16->17, post (17->18 .. 29->30)
        pre_cos = [x["cosine"] for x in adj_cos_native[:14] if x["valid"] and x["cosine"] is not None]
        post_cos = [x["cosine"] for x in adj_cos_native[16:] if x["valid"] and x["cosine"] is not None]
        s16_to_17 = adj_cos_native[15]  # pair between step 16 and step 17 (first evicted query!)
        out["n30_p05_and_eviction_split"] = {
            "p_0_5_ord": 15,
            "p_0_5_state_norm": float(torch.linalg.vector_norm(vecs[15]).item()),
            "p_0_5_l2_from_z0": float(torch.linalg.vector_norm(vecs[15] - anchor_f).item()),
            "p_0_5_cos_vs_z0": _cosine_vec(anchor_f, vecs[15])[0],
            "p_le_0_5_steps_1_to_15_rate_mean": float(np.mean(pre_rates)),
            "p_gt_0_5_steps_16_to_30_rate_mean": float(np.mean(post_rates)),
            "step15_rate": float(valid_rates[14]),
            "step16_pre_eviction_rate": float(valid_rates[15]),
            "step17_first_evicted_rate": float(valid_rates[16]),
            "step18_rate": float(valid_rates[17]),
            "step16_to_17_rate_ratio": float(valid_rates[16] / max(1e-12, valid_rates[15])),
            "step15_to_16_cos": adj_cos_native[14]["cosine"],
            "step16_to_17_cos": s16_to_17["cosine"],
            "step17_to_18_cos": adj_cos_native[16]["cosine"],
            "p_le_0_5_adj_cos_mean": float(np.mean(pre_cos)) if pre_cos else None,
            "p_gt_0_5_post_eviction_adj_cos_mean": float(np.mean(post_cos)) if post_cos else None,
        }
    return out


def compute_paired_common_grid_comparison(
    states_a: Sequence[torch.Tensor],
    ords_a: Sequence[int],
    states_b: Sequence[torch.Tensor],
    ords_b: Sequence[int],
) -> dict[str, Any]:
    """Compare two trajectories at all common grid points (0.2..1.0) and endpoint (1.0)."""
    per_p: list[dict[str, Any]] = []
    for idx in range(1, len(COMMON_P_GRID)):
        va = states_a[ords_a[idx]].reshape(-1).to(dtype=torch.float32)
        vb = states_b[ords_b[idx]].reshape(-1).to(dtype=torch.float32)
        diff = va - vb
        l2_gap = float(torch.linalg.vector_norm(diff).item())
        nb = float(torch.linalg.vector_norm(vb).item())
        cos_val, cos_valid = _cosine_vec(va, vb)
        per_p.append(
            {
                "p": float(COMMON_P_GRID[idx]),
                "l2_gap": l2_gap,
                "rel_l2_gap_vs_b": float(l2_gap / max(1e-12, nb)),
                "cosine": cos_val,
                "cosine_valid": cos_valid,
            }
        )
    return {
        "common_grid_gaps": per_p,
        "endpoint_l2_gap": per_p[-1]["l2_gap"],
        "endpoint_rel_l2_gap": per_p[-1]["rel_l2_gap_vs_b"],
        "endpoint_cosine": per_p[-1]["cosine"],
        "max_common_grid_l2_gap": float(max(x["l2_gap"] for x in per_p)),
    }


def _quantiles_dict(vals: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {}
    qs = np.quantile(arr, [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0])
    keys = ("min", "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max")
    return {k: round(float(v), 6) for k, v in zip(keys, qs)}


def audit_train364_seed42_schedule_support(
    *,
    cfg: t053.T053V2TrainerConfig,
    t053_plan_path: Path,
    adapter_dir: Path,
    splits_dir: Path,
    exclusion_manifest_path: Path,
    rem215_manifest_path: Path,
) -> dict[str, Any]:
    """Reconstruct exact seed=42 Stage1/Stage2 TRAIN364 schedule and audit joint dt/history support."""
    meta_audit = t053.audit_500_1_metadata_only_v2(
        adapter_dir=adapter_dir,
        splits_dir=splits_dir,
        exclusion_manifest_path=exclusion_manifest_path,
        rem215_manifest_path=rem215_manifest_path,
        verify_canonical_shas=True,
    )
    if not (
        bool(meta_audit.get("reserve23_sealed"))
        and bool(meta_audit.get("heldout50_sealed"))
        and bool(meta_audit.get("excluded13_sealed"))
    ):
        raise T056Error("Split custody check failed: protected splits not verified sealed")

    sched = t053.build_t053_v2_stage1_stage2_schedule(
        train_ids=meta_audit["train364_ids"],
        frames_by_id=meta_audit["frames_by_id"],
        seed=t055b.TRAIN_CHECKPOINT_SEED,
        stage1_updates=int(cfg.stage1_updates),
        stage2_updates=int(cfg.stage2_updates),
        batch_size=int(cfg.batch_size),
        history_cap=int(cfg.history_cap),
    )

    plan_doc = json.loads(Path(t053_plan_path).read_text(encoding="utf-8"))
    expected_sha = str(plan_doc["per_seed_schedule_summaries"]["seed_42"]["schedule_sha256"])
    observed_sha = str(sched["summary"]["schedule_sha256"])
    if observed_sha != expected_sha:
        raise T056Error(f"TRAIN364 seed=42 schedule SHA mismatch: {observed_sha} != {expected_sha}")

    frame_counts = sorted(int(len(meta_audit["frames_by_id"][vid])) for vid in meta_audit["train364_ids"])
    videos_ge_31 = sum(1 for c in frame_counts if c >= 31)
    videos_ge_16 = sum(1 for c in frame_counts if c >= 16)

    def _collect_records(batches: list[list[dict[str, Any]]], stage_label: str) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for batch in batches:
            for it in batch:
                pref_len = len(it["prefix_ordinals"])
                k_steps = int(it["k_steps"])
                for step_j, c5 in enumerate(it["transitions_coords"]):
                    eff_hist_len = min(int(cfg.history_cap), pref_len + step_j)
                    recs.append(
                        {
                            "stage": stage_label,
                            "k_steps": k_steps,
                            "step_j": step_j,
                            "n_frames": int(it["n_frames"]),
                            "local_step": float(c5[0]),
                            "anchor_step": float(c5[1]),
                            "cur_prog": float(c5[2]),
                            "tgt_prog": float(c5[3]),
                            "history_len": eff_hist_len,
                        }
                    )
        return recs

    s1_recs = _collect_records(sched["stage1_batches"], "stage1")
    s2_recs = _collect_records(sched["stage2_batches"], "stage2")
    all_recs = s1_recs + s2_recs

    def _subset_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
        dts = [r["local_step"] for r in recs]
        anchors = [r["anchor_step"] for r in recs]
        cprogs = [r["cur_prog"] for r in recs]
        tprogs = [r["tgt_prog"] for r in recs]
        hlens = [float(r["history_len"]) for r in recs]
        hist_cap_count = sum(1 for r in recs if r["history_len"] == int(cfg.history_cap))
        return {
            "n_transitions": len(recs),
            "local_step_quantiles": _quantiles_dict(dts),
            "anchor_step_quantiles": _quantiles_dict(anchors),
            "cur_prog_quantiles": _quantiles_dict(cprogs),
            "tgt_prog_quantiles": _quantiles_dict(tprogs),
            "history_len_quantiles": _quantiles_dict(hlens),
            "history_len_eq_16_count": hist_cap_count,
            "history_len_eq_16_frac": round(float(hist_cap_count) / float(max(1, len(recs))), 6),
        }

    targets = [
        ("n5_dt_0_2", 0.2),
        ("n15_dt_1_15", 1.0 / 15.0),
        ("n30_dt_1_30", 1.0 / 30.0),
    ]
    prog_bins = [
        ("0.00_to_0.25", 0.0, 0.25),
        ("0.25_to_0.50", 0.25, 0.50),
        ("0.50_to_0.75", 0.50, 0.75),
        ("0.75_to_1.00", 0.75, 1.01),
    ]

    dt_and_joint_support: dict[str, Any] = {}
    for label, dt_t in targets:
        near_1e4 = [r for r in all_recs if abs(r["local_step"] - dt_t) <= 1e-4]
        near_1e2 = [r for r in all_recs if abs(r["local_step"] - dt_t) <= 0.01]
        near_1e2_s2 = [r for r in s2_recs if abs(r["local_step"] - dt_t) <= 0.01]
        bin_counts = {}
        for bname, lo, hi in prog_bins:
            in_b = [r for r in near_1e2 if lo <= r["cur_prog"] < hi]
            in_b_s2 = [r for r in near_1e2_s2 if lo <= r["cur_prog"] < hi]
            in_b_h16 = [r for r in in_b if r["history_len"] == int(cfg.history_cap)]
            in_b_hge8 = [r for r in in_b if r["history_len"] >= 8]
            bin_counts[bname] = {
                "all_near_1e2": len(in_b),
                "stage2_near_1e2": len(in_b_s2),
                "all_near_1e2_hist_ge8": len(in_b_hge8),
                "all_near_1e2_hist_eq16": len(in_b_h16),
            }
        dt_and_joint_support[label] = {
            "target_dt": round(float(dt_t), 6),
            "exact_1e4_total": len(near_1e4),
            "near_1e2_total": len(near_1e2),
            "near_1e2_frac_total": round(float(len(near_1e2)) / float(len(all_recs)), 6),
            "near_1e2_stage1": len(near_1e2) - len(near_1e2_s2),
            "near_1e2_stage2": len(near_1e2_s2),
            "joint_by_cur_prog_bin": bin_counts,
        }

    return {
        "schema": T056_SUPPORT_SCHEMA,
        "seed": int(t055b.TRAIN_CHECKPOINT_SEED),
        "history_cap": int(cfg.history_cap),
        "custody": {
            "reserve23_sealed": True,
            "heldout50_sealed": True,
            "excluded13_sealed": True,
            "train364_videos": len(frame_counts),
        },
        "schedule_sha256_verified": observed_sha,
        "train364_frame_counts": {
            "min": frame_counts[0],
            "p25": int(np.quantile(frame_counts, 0.25)),
            "median": int(np.quantile(frame_counts, 0.50)),
            "p75": int(np.quantile(frame_counts, 0.75)),
            "max": frame_counts[-1],
            "videos_ge_16_n15_1frame_feasible": videos_ge_16,
            "videos_ge_31_n30_1frame_feasible": videos_ge_31,
            "frac_ge_31": round(float(videos_ge_31) / float(len(frame_counts)), 6),
        },
        "closed_loop_depth_note": (
            "All recursive depths N > 4 (N=5, N=15, N=30, ExtAlpha M=15) exceed the maximum "
            "supervised teacher-forced horizon K_max=4 in Stage 2; closed-loop multi-step rollout "
            "beyond K=4 is not proven in-distribution even at N=5."
        ),
        "stage_summaries": {
            "stage1_k1": _subset_stats(s1_recs),
            "stage2_all": _subset_stats(s2_recs),
            "stage2_k1": _subset_stats([r for r in s2_recs if r["k_steps"] == 1]),
            "stage2_k2": _subset_stats([r for r in s2_recs if r["k_steps"] == 2]),
            "stage2_k4": _subset_stats([r for r in s2_recs if r["k_steps"] == 4]),
            "combined_all": _subset_stats(all_recs),
        },
        "dt_and_joint_support": dt_and_joint_support,
    }


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    )
    for fp in candidates:
        p = Path(fp)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default(size=size)


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    fill: tuple[int, int, int],
    width: int = 2,
    dash: int = 8,
    gap: int = 6,
) -> None:
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist <= 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)], fill=fill, width=width)
        pos += dash + gap


def render_t056_figures(
    *,
    figures_dir: Path,
    metrics_doc: dict[str, Any],
    eviction_doc: dict[str, Any],
    support_doc: dict[str, Any],
) -> list[dict[str, Any]]:
    """Render reproducible F1..F4 PNG figures strictly from verified CPU receipts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    f_title = _load_font(28)
    f_sub = _load_font(18)
    f_lbl = _load_font(15)
    f_sm = _load_font(13)

    bg = (252, 252, 253)
    ink = (30, 34, 42)
    muted = (105, 112, 126)
    grid_col = (224, 228, 235)
    c_indep = (110, 120, 140)
    c_n5 = (37, 99, 235)
    c_n15 = (16, 185, 129)
    c_n30 = (220, 38, 38)
    c_ext = (217, 119, 6)
    c_alt = (124, 58, 237)

    specs: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # F1: Discretization grid [0,1] + common points + step-17 eviction mark
    # ------------------------------------------------------------------
    w1, h1 = 1500, 760
    im1 = Image.new("RGB", (w1, h1), bg)
    d1 = ImageDraw.Draw(im1)
    d1.text((48, 28), "F1. STC-T056 Discretization Grids on [0, 1], Common Evaluation Points & N=30 Eviction Mark", fill=ink, font=f_title)
    n30_vids = support_doc["train364_frame_counts"]["videos_ge_31_n30_1frame_feasible"]
    d1.text(
        (48, 66),
        f"Legal T032 coordinates (N=5, 15, 30) vs off-contract ExtAlpha (M=15, dt_query=0.2, alpha=1/3) | TRAIN364 N>=31 feasible: {n30_vids}/364",
        fill=muted,
        font=f_sub,
    )

    x_left, x_right = 330, 1420
    plot_w = x_right - x_left

    # Vertical reference bands at common points + p=0.5 + first affected query 17/30
    for p in COMMON_P_GRID:
        xp = x_left + int(round(p * plot_w))
        _draw_dashed_line(d1, xp, 130, xp, 635, (190, 200, 215), width=2)
        d1.text((xp - 14, 645), f"{p:.1f}", fill=ink, font=f_lbl)
    x_p05 = x_left + int(round(0.5 * plot_w))
    _draw_dashed_line(d1, x_p05, 120, x_p05, 635, (20, 130, 140), width=2)
    d1.text((x_p05 - 52, 100), "p = 0.50 (step 15)", fill=(20, 130, 140), font=f_sm)

    x_evict = x_left + int(round((17.0 / 30.0) * plot_w))
    _draw_dashed_line(d1, x_evict, 120, x_evict, 635, c_n30, width=3)
    d1.text((x_evict + 6, 100), "First N=30 evicted query: p = 17/30 (0.5667)", fill=c_n30, font=f_lbl)

    rows_f1 = [
        ("Independent (K=1)", "direct 0 -> p", c_indep, [0.2, 0.4, 0.6, 0.8, 1.0], False),
        ("Internal N=5", "dt = 0.2000 (reuse T055-B)", c_n5, [k / 5.0 for k in range(6)], True),
        ("Internal N=15", "dt = 0.0667 (0 evictions)", c_n15, [k / 15.0 for k in range(16)], True),
        ("Internal N=30", "dt = 0.0333 (evict after step 16)", c_n30, [k / 30.0 for k in range(31)], True),
        ("ExtAlpha (off-contract)", "M=15, dt_query=0.2, alpha=1/3", c_ext, [k / 15.0 for k in range(16)], True),
    ]
    for idx, (title_r, sub_r, col, pts, seq) in enumerate(rows_f1):
        yc = 185 + idx * 96
        d1.text((48, yc - 18), title_r, fill=ink, font=f_sub)
        d1.text((48, yc + 6), sub_r, fill=muted, font=f_sm)
        if seq:
            d1.line([(x_left, yc), (x_right, yc)], fill=col, width=3)
        for p in pts:
            xp = x_left + int(round(p * plot_w))
            is_common = any(abs(p - cp) < 1e-6 for cp in COMMON_P_GRID)
            r = 8 if is_common else 5
            fill_c = col if is_common else bg
            d1.ellipse([xp - r, yc - r, xp + r, yc + r], fill=fill_c, outline=col, width=3)
            if title_r == "Internal N=30" and abs(p - 17.0 / 30.0) < 1e-6:
                d1.rectangle([xp - 9, yc - 9, xp + 9, yc + 9], outline=c_n30, width=3)

    d1.text((x_left, 680), "Filled circles = common evaluation points {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}; Open circles = internal rollout steps; All N>4 > supervised K_max=4.", fill=muted, font=f_lbl)
    p_f1 = figures_dir / "F1_discretization_grid_and_eviction_mark.png"
    im1.save(p_f1)
    specs.append({"figure_id": "F1", "filename": p_f1.name, "width": w1, "height": h1, "source": "schedule_spec_and_t056_train364_schedule_support.json"})

    prompt_order = [str(p["prompt_id"]) for p in t055b.HISTORICAL_PROMPTS]
    short_prompt = {
        "dog_grass": "dog",
        "green_suit": "woman",
        "colossal_dragon": "dragon",
        "battement_frappe": "ballerina",
        "phoenix_monet": "phoenix",
    }

    # ------------------------------------------------------------------
    # F2: Per-prompt native vs common-grid path length & net displacement
    # ------------------------------------------------------------------
    w2, h2 = 1600, 920
    im2 = Image.new("RGB", (w2, h2), bg)
    d2 = ImageDraw.Draw(im2)
    d2.text((48, 24), "F2. Per-Prompt Native Path Length, Common-Grid Path Length & Net Displacement (L2)", fill=ink, font=f_title)
    d2.text((48, 60), "Solid bar = native cumulative L2 | Hatched/Inner cap = common-grid cumulative L2 | Horizontal tick = net displacement ||s(1)-s(0)||_2", fill=muted, font=f_sub)

    regimes_f2 = [
        ("independent", "Indep", c_indep),
        ("internal_n5", "N5", c_n5),
        ("internal_n15", "N15", c_n15),
        ("internal_n30", "N30", c_n30),
        ("ext_alpha_m15_dt02_a1_3", "ExtA", c_ext),
    ]
    max_y2 = 0.0
    for pid in prompt_order:
        for ak in (t055b.ARM_A_KEY, t055b.ARM_B_KEY):
            for rid, _, _ in regimes_f2:
                rec = metrics_doc["per_prompt"][pid]["arms"][ak]["regimes"][rid]
                max_y2 = max(max_y2, float(rec["cumulative_path_l2_native"]), float(rec["net_displacement_l2"]))
    y2_ceil = max(10.0, math.ceil((max_y2 * 1.08) / 5.0) * 5.0)

    for panel_idx, (ak, arm_title) in enumerate(((t055b.ARM_A_KEY, "Arm A (seed=42)"), (t055b.ARM_B_KEY, "Arm B (seed=42)"))):
        px0, py0 = 90, 125 + panel_idx * 380
        pw, ph = 1450, 290
        d2.text((px0, py0 - 26), arm_title, fill=ink, font=f_sub)
        d2.rectangle([px0, py0, px0 + pw, py0 + ph], outline=(160, 166, 178), width=2)
        for tick in range(5):
            yv = y2_ceil * tick / 4.0
            yt = py0 + ph - int(round((yv / y2_ceil) * ph))
            d2.line([(px0, yt), (px0 + pw, yt)], fill=grid_col, width=1)
            d2.text((28, yt - 8), f"{yv:.0f}", fill=muted, font=f_sm)

        group_w = pw / len(prompt_order)
        bar_w = int(group_w / 7.2)
        for p_i, pid in enumerate(prompt_order):
            gx = px0 + int(p_i * group_w + 35)
            if panel_idx == 1:
                d2.text((gx + 65, py0 + ph + 12), f"{short_prompt[pid]} ({pid})", fill=ink, font=f_lbl)
            for r_i, (rid, r_lbl, col) in enumerate(regimes_f2):
                rec = metrics_doc["per_prompt"][pid]["arms"][ak]["regimes"][rid]
                native_v = float(rec["cumulative_path_l2_native"])
                common_v = float(rec["cumulative_path_l2_common"])
                net_v = float(rec["net_displacement_l2"])
                bx0 = gx + r_i * (bar_w + 6)
                bx1 = bx0 + bar_w
                y_nat = py0 + ph - int(round((native_v / y2_ceil) * ph))
                y_com = py0 + ph - int(round((common_v / y2_ceil) * ph))
                y_net = py0 + ph - int(round((net_v / y2_ceil) * ph))
                # Light outer bar for native path length, darker inner bar for common-grid
                tint = tuple(min(255, int(c + (255 - c) * 0.45)) for c in col)
                d2.rectangle([bx0, y_nat, bx1, py0 + ph], fill=tint, outline=col, width=2)
                d2.rectangle([bx0 + 4, y_com, bx1 - 4, py0 + ph], fill=col)
                d2.line([(bx0 - 2, y_net), (bx1 + 2, y_net)], fill=(15, 23, 42), width=3)
                d2.text((bx0 + 2, max(py0 + 2, y_nat - 16)), f"{native_v:.1f}", fill=ink, font=f_sm)

    # Legend at bottom
    lx = 90
    for rid, r_lbl, col in regimes_f2:
        d2.rectangle([lx, 875, lx + 22, 895], fill=col)
        d2.text((lx + 28, 876), r_lbl, fill=ink, font=f_lbl)
        lx += 130
    d2.line([(lx, 885), (lx + 28, 885)], fill=(15, 23, 42), width=4)
    d2.text((lx + 36, 876), "Net displacement ||s(1.0)-s(0.0)||_2", fill=ink, font=f_lbl)
    p_f2 = figures_dir / "F2_per_prompt_path_length_and_displacement.png"
    im2.save(p_f2)
    specs.append({"figure_id": "F2", "filename": p_f2.name, "width": w2, "height": h2, "source": "t056_cpu_metrics_summary.json"})

    # ------------------------------------------------------------------
    # F3: Paired projected latent endpoint gap vs N=5 (& ExtAlpha vs N=15)
    # ------------------------------------------------------------------
    w3, h3 = 1600, 880
    im3 = Image.new("RGB", (w3, h3), bg)
    d3 = ImageDraw.Draw(im3)
    d3.text((48, 24), "F3. Paired Projected Latent Endpoint Discrepancy vs Internal N=5 (and ExtAlpha vs N=15)", fill=ink, font=f_title)
    d3.text((48, 60), "Projected L2 gap at p=1.0 (not semigroup proof on full augmented history state)", fill=muted, font=f_sub)

    comp_f3 = [
        ("internal_n15_vs_internal_n5", "N15 vs N5", c_n15),
        ("internal_n30_vs_internal_n5", "N30 vs N5", c_n30),
        ("ext_alpha_vs_internal_n5", "ExtAlpha vs N5", c_ext),
        ("ext_alpha_vs_internal_n15", "ExtAlpha vs N15", c_alt),
        ("independent_vs_internal_n5", "Indep vs N5", c_indep),
    ]
    max_y3 = 0.0
    for pid in prompt_order:
        for ak in (t055b.ARM_A_KEY, t055b.ARM_B_KEY):
            for ck, _, _ in comp_f3:
                max_y3 = max(max_y3, float(metrics_doc["per_prompt"][pid]["arms"][ak]["comparisons"][ck]["endpoint_l2_gap"]))
    y3_ceil = max(2.0, math.ceil((max_y3 * 1.08) / 2.0) * 2.0)

    for panel_idx, (ak, arm_title) in enumerate(((t055b.ARM_A_KEY, "Arm A (seed=42)"), (t055b.ARM_B_KEY, "Arm B (seed=42)"))):
        px0, py0 = 90, 125 + panel_idx * 360
        pw, ph = 1450, 275
        d3.text((px0, py0 - 26), arm_title, fill=ink, font=f_sub)
        d3.rectangle([px0, py0, px0 + pw, py0 + ph], outline=(160, 166, 178), width=2)
        for tick in range(5):
            yv = y3_ceil * tick / 4.0
            yt = py0 + ph - int(round((yv / y3_ceil) * ph))
            d3.line([(px0, yt), (px0 + pw, yt)], fill=grid_col, width=1)
            d3.text((28, yt - 8), f"{yv:.1f}", fill=muted, font=f_sm)

        group_w = pw / len(prompt_order)
        bar_w = int(group_w / 7.2)
        for p_i, pid in enumerate(prompt_order):
            gx = px0 + int(p_i * group_w + 35)
            if panel_idx == 1:
                d3.text((gx + 65, py0 + ph + 12), f"{short_prompt[pid]} ({pid})", fill=ink, font=f_lbl)
            for c_i, (ck, _, col) in enumerate(comp_f3):
                val = float(metrics_doc["per_prompt"][pid]["arms"][ak]["comparisons"][ck]["endpoint_l2_gap"])
                bx0 = gx + c_i * (bar_w + 6)
                bx1 = bx0 + bar_w
                yv = py0 + ph - int(round((val / y3_ceil) * ph))
                d3.rectangle([bx0, yv, bx1, py0 + ph], fill=col, outline=ink, width=1)
                d3.text((bx0 + 1, max(py0 + 2, yv - 16)), f"{val:.2f}", fill=ink, font=f_sm)

    lx = 90
    for _, lbl, col in comp_f3:
        d3.rectangle([lx, 835, lx + 22, 855], fill=col)
        d3.text((lx + 28, 836), lbl, fill=ink, font=f_lbl)
        lx += 205
    p_f3 = figures_dir / "F3_paired_endpoint_gap_vs_n5.png"
    im3.save(p_f3)
    specs.append({"figure_id": "F3", "filename": p_f3.name, "width": w3, "height": h3, "source": "t056_cpu_metrics_summary.json"})

    # ------------------------------------------------------------------
    # F4: N=30 eviction boundary step_norm/dt & adjacent cosine + paired branch deltas
    # ------------------------------------------------------------------
    w4, h4 = 1600, 920
    im4 = Image.new("RGB", (w4, h4), bg)
    d4 = ImageDraw.Draw(im4)
    d4.text((48, 24), "F4. N=30 History-Cap=16 Eviction Boundary: Step Rate ||delta||/dt & Adjacent Cosine Across Steps 1..30", fill=ink, font=f_title)
    d4.text((48, 60), "Solid/dashed colored curves = 5 prompts; vertical markers at step 15 (p=0.50), step 16 (post-append evicts ord 1), step 17 (first evicted query)", fill=muted, font=f_sub)

    p_cols = {
        "dog_grass": (37, 99, 235),
        "green_suit": (16, 185, 129),
        "colossal_dragon": (217, 119, 6),
        "battement_frappe": (220, 38, 38),
        "phoenix_monet": (124, 58, 237),
    }

    max_rate = 0.0
    for pid in prompt_order:
        for ak in (t055b.ARM_A_KEY, t055b.ARM_B_KEY):
            max_rate = max(max_rate, max(metrics_doc["per_prompt"][pid]["arms"][ak]["regimes"]["internal_n30"]["step_norm_over_dt"]))
    rate_ceil = max(10.0, math.ceil(max_rate / 10.0) * 10.0)

    # Top row: rate ||delta||/dt for Arm A (left) and Arm B (right)
    # Bottom row: adjacent step cosine for Arm A (left) and Arm B (right)
    for col_idx, (ak, arm_title) in enumerate(((t055b.ARM_A_KEY, "Arm A"), (t055b.ARM_B_KEY, "Arm B"))):
        px0 = 90 + col_idx * 770
        pw = 690
        # Top: step_norm/dt
        py0, ph = 120, 300
        d4.text((px0, py0 - 24), f"{arm_title}: N=30 step_norm / dt (steps 1..30)", fill=ink, font=f_sub)
        d4.rectangle([px0, py0, px0 + pw, py0 + ph], outline=(160, 166, 178), width=2)
        for t_i in range(5):
            yv = rate_ceil * t_i / 4.0
            yt = py0 + ph - int(round((yv / rate_ceil) * ph))
            d4.line([(px0, yt), (px0 + pw, yt)], fill=grid_col, width=1)
            d4.text((px0 - 48, yt - 8), f"{yv:.0f}", fill=muted, font=f_sm)

        for mk_step, mk_col, mk_lbl in ((15, (20, 130, 140), "15"), (16, (120, 120, 120), "16"), (17, c_n30, "17")):
            xm = px0 + int(round(((mk_step - 1) / 29.0) * (pw - 20))) + 10
            _draw_dashed_line(d4, xm, py0, xm, py0 + ph, mk_col, width=2)
            d4.text((xm - 6, py0 + 4), mk_lbl, fill=mk_col, font=f_sm)

        for pid in prompt_order:
            rates = metrics_doc["per_prompt"][pid]["arms"][ak]["regimes"]["internal_n30"]["step_norm_over_dt"]
            pts = [
                (px0 + 10 + int(round((i / 29.0) * (pw - 20))), py0 + ph - int(round((r / rate_ceil) * ph)))
                for i, r in enumerate(rates)
            ]
            d4.line(pts, fill=p_cols[pid], width=3)

        # Bottom: adjacent increment cosine [-1, 1]
        cy0, ch = 490, 300
        d4.text((px0, cy0 - 24), f"{arm_title}: N=30 adjacent increment cosine (pairs 1..29)", fill=ink, font=f_sub)
        d4.rectangle([px0, cy0, px0 + pw, cy0 + ch], outline=(160, 166, 178), width=2)
        for yv in (-1.0, -0.5, 0.0, 0.5, 1.0):
            yt = cy0 + ch - int(round(((yv + 1.0) / 2.0) * ch))
            d4.line([(px0, yt), (px0 + pw, yt)], fill=grid_col, width=1)
            d4.text((px0 - 48, yt - 8), f"{yv:.1f}", fill=muted, font=f_sm)

        # Mark pair index 16 (step 16 -> step 17)
        x_pair16 = px0 + 10 + int(round((15.0 / 28.0) * (pw - 20)))
        _draw_dashed_line(d4, x_pair16, cy0, x_pair16, cy0 + ch, c_n30, width=2)
        d4.text((x_pair16 + 6, cy0 + ch - 26), "pair 16->17", fill=c_n30, font=f_sm)

        for pid in prompt_order:
            c_list = metrics_doc["per_prompt"][pid]["arms"][ak]["regimes"]["internal_n30"]["adjacent_cos_native"]
            pts = []
            for i, item in enumerate(c_list):
                if item["valid"] and item["cosine"] is not None:
                    px_i = px0 + 10 + int(round((i / 28.0) * (pw - 20)))
                    py_i = cy0 + ch - int(round(((float(item["cosine"]) + 1.0) / 2.0) * ch))
                    pts.append((px_i, py_i))
            if len(pts) >= 2:
                d4.line(pts, fill=p_cols[pid], width=3)

    # Bottom summary note of step-17 paired branch diffs
    lx = 90
    for pid in prompt_order:
        d4.line([(lx, 845), (lx + 24, 845)], fill=p_cols[pid], width=4)
        d4.text((lx + 30, 837), f"{short_prompt[pid]}", fill=ink, font=f_lbl)
        lx += 130
    pair_items = eviction_doc["pairs"]
    max_alt = max(p["diff_alt_cap16_drop_ord8_vs_std"]["rel_l2"] for p in pair_items)
    max_ood = max(p["diff_uncapped_len17_ood_vs_std"]["rel_l2"] for p in pair_items)
    d4.text(
        (lx + 20, 837),
        f"Step-17 paired rel L2 delta max: alt_cap16_drop_ord8={max_alt:.3e} | uncapped_len17_ood={max_ood:.3e}",
        fill=ink,
        font=f_lbl,
    )
    p_f4 = figures_dir / "F4_n30_eviction_boundary_step_norm_and_cosine.png"
    im4.save(p_f4)
    specs.append({"figure_id": "F4", "filename": p_f4.name, "width": w4, "height": h4, "source": "t056_cpu_metrics_summary.json+t056_eviction_paired_control.json"})

    return specs


def run_t056_cpu_diagnostics(
    *,
    t055b_task_dir: Path,
    t055b_release_dir: Path,
    t053_run_out_dir: Path,
    t053_config_path: Path,
    t053_plan_path: Path,
    out_dir: Path,
    adapter_dir: Path = t055_core.DEFAULT_ADAPTER_DIR,
    splits_dir: Path = t055_core.DEFAULT_SPLITS_DIR,
    exclusion_manifest_path: Path = t055_core.DEFAULT_EXCLUSION_MANIFEST,
    rem215_manifest_path: Path = t055_core.DEFAULT_REM215_MANIFEST,
) -> dict[str, Any]:
    """Execute the full STC-T056 consolidated CPU-only diagnostics pipeline."""
    if torch.cuda.is_available() and hasattr(torch, "cuda"):
        # Ensure models & inputs stay strictly on CPU even if CUDA exists in runtime.
        pass
    dev = torch.device("cpu")

    out_dir = Path(out_dir).resolve()
    receipts_dir = out_dir / "receipts"
    arrays_dir = out_dir / "arrays"
    figures_dir = out_dir / "figures"
    for d in (receipts_dir, arrays_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Verify inputs & load seed=42 Arm A/B endpoints strictly on CPU
    prior_rec, prompt_tensors, _ = t055b.load_and_verify_prior_embeds(Path(t055b_task_dir))
    cfg, core_v1, raw_endpoints, ep_receipts = t055b.load_t053_seed42_endpoints_and_verify(
        run_out_dir=Path(t053_run_out_dir),
        config_path=Path(t053_config_path),
        device=dev,
    )
    arm_keys = (t055b.ARM_A_KEY, t055b.ARM_B_KEY)
    endpoints_raw = {k: raw_endpoints[k] for k in arm_keys}

    t055b_precomp_path = Path(t055b_task_dir) / "work" / "t055b_precomputed_latents_768.npz"
    t055b_diag_path = Path(t055b_release_dir) / "receipts" / "t055b_latent_diagnostics.json"
    if not t055b_precomp_path.is_file() or not t055b_diag_path.is_file():
        raise T056Error("Missing T055-B reference precomputed latents or diagnostics receipt")

    prompt_ids = [str(p["prompt_id"]) for p in t055b.HISTORICAL_PROMPTS]
    history_cap = int(cfg.history_cap)

    # 1) Write frozen execution roster BEFORE any model forward pass
    frozen_plan = {
        "schema": T056_PLAN_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "CPU_ONLY",
        "prior_calls": 0,
        "decoder_calls": 0,
        "gpu_calls": 0,
        "checkpoint_seed": int(t055b.TRAIN_CHECKPOINT_SEED),
        "arms": list(arm_keys),
        "history_cap": history_cap,
        "prompt_roster": [{"prompt_id": str(p["prompt_id"]), "prompt": str(p["prompt"])} for p in t055b.HISTORICAL_PROMPTS],
        "prospective_gpu_status": "GPU_NOT_RELEASED",
        "prospective_gpu_ceiling_calls": PROSPECTIVE_GPU_CALL_CEILING,
        "prospective_gpu_core_prompts": list(PROSPECTIVE_GPU_CORE_PROMPTS),
        "regimes": [dict(r) for r in REGIME_SPECS],
        "pre_frozen_cpu_forward_budget": {
            "zero_step_identity_probes": 20,
            "persistence": 0,
            "independent": 50,
            "internal_n5": 50,
            "internal_n15": 150,
            "internal_n30": 300,
            "ext_alpha_m15_dt02_a1_3": 150,
            "eviction_paired_controls_step17": 20,
            "deterministic_repeatability_probes": 10,
            "total_model_forwards": 750,
            "note": "20 zero-step identity checks reflect 10 inside rollout_independent_rise + 10 inside rollout_recursive_closed_loop.",
        },
        "input_hashes": {
            "script_sha256": _sha256_file(Path(__file__).resolve()),
            "t055b_prior_embeds_npz_sha256": str(prior_rec["prior_embeds_npz_sha256"]),
            "t055b_precomputed_latents_768_npz_sha256": _sha256_file(t055b_precomp_path),
            "t055b_latent_diagnostics_json_sha256": _sha256_file(t055b_diag_path),
            "t053_config_sha256": _sha256_file(Path(t053_config_path)),
            "endpoints": [r for r in ep_receipts if r["arm_key"] in arm_keys],
        },
    }
    _atomic_write_json(receipts_dir / "t056_frozen_execution_plan.json", frozen_plan)

    # 2) Step B: TRAIN364 seed=42 schedule & joint support audit (metadata-only, sealed splits verified)
    support_doc = audit_train364_seed42_schedule_support(
        cfg=cfg,
        t053_plan_path=Path(t053_plan_path),
        adapter_dir=adapter_dir,
        splits_dir=splits_dir,
        exclusion_manifest_path=exclusion_manifest_path,
        rem215_manifest_path=rem215_manifest_path,
    )
    _atomic_write_json(receipts_dir / "t056_train364_schedule_support.json", support_doc)

    call_ledger: list[dict[str, Any]] = []
    wrapped_endpoints = {k: CountingModelWrapper(endpoints_raw[k], k, call_ledger) for k in arm_keys}
    tm = torch.ones((1, 77), dtype=torch.bool, device=dev)

    # Load reference T055-B latents & diagnostics
    with np.load(t055b_precomp_path, allow_pickle=False) as pre_npz:
        precomp_ref = {k: pre_npz[k].copy() for k in pre_npz.files}
    t055b_diag_ref = json.loads(t055b_diag_path.read_text(encoding="utf-8"))

    # 3) Step A: Run N=5 & Independent via exact T055-B helpers & verify parity BEFORE novel runs
    parity_items: list[dict[str, Any]] = []
    baseline_rollouts: dict[tuple[str, str], dict[str, Any]] = {}
    max_lat_abs = 0.0
    max_lat_l2 = 0.0
    max_met_abs = 0.0
    max_zero_err = 0.0

    for pid in prompt_ids:
        anchor_lat = prompt_tensors[pid]["unclip_emb"].to(device=dev, dtype=torch.float32)
        th = prompt_tensors[pid]["text_hidden"].to(device=dev, dtype=torch.float32)
        for ak in arm_keys:
            w_model = wrapped_endpoints[ak]
            w_model.current_prompt_id = pid
            arm_short = ARM_SHORT_MAP[ak]

            w_model.current_tag = "independent"
            indep_res = t055_core.rollout_independent_rise(
                model=w_model,
                core_v1=core_v1,
                anchor_lat=anchor_lat,
                text_h=th,
                text_m=tm,
                n_frames=6,
                target_ordinals=(1, 2, 3, 4, 5),
            )

            w_model.current_tag = "internal_n5"
            n5_res = t055_core.rollout_recursive_closed_loop(
                model=w_model,
                core_v1=core_v1,
                anchor_lat=anchor_lat,
                text_h=th,
                text_m=tm,
                n_frames=6,
                target_ordinals=(1, 2, 3, 4, 5),
                apply_geofeedback=False,
                history_cap=history_cap,
            )

            for r_err in (float(indep_res["zero_step_max_abs_err"]), float(n5_res["zero_step_max_abs_err"])):
                max_zero_err = max(max_zero_err, r_err)
                if r_err != 0.0:
                    raise T056Error(f"Zero-step identity violation for {pid} {ak}: {r_err}")

            # Verify N=5 step 1 == indep step 1
            step1_diff = float(torch.max(torch.abs(n5_res["states_by_ordinal"][1] - indep_res["states_by_ordinal"][1])).item())
            if step1_diff > PARITY_TOL:
                raise T056Error(f"N5 step1 dedup diff exceeded tol: {step1_diff}")

            # Compare latents against t055b_precomputed_latents_768.npz
            pair_max_abs = 0.0
            pair_max_l2 = 0.0
            for cond_suffix, states_map, check_ords in (
                (f"{arm_short}_s42_indep", indep_res["states_by_ordinal"], (1, 2, 3, 4, 5)),
                (f"{arm_short}_s42_rec_fixed", n5_res["states_by_ordinal"], (2, 3, 4, 5)),
            ):
                for o in check_ords:
                    p_tag = f"p{o * 2:02d}"
                    npz_key = f"emb_{pid}_s8599_{cond_suffix}_{p_tag}"
                    ref_arr = torch.from_numpy(precomp_ref[npz_key]).reshape(1, -1).to(dtype=torch.float32)
                    obs_arr = states_map[o].reshape(1, -1).to(dtype=torch.float32)
                    d_abs = float(torch.max(torch.abs(obs_arr - ref_arr)).item())
                    d_l2 = float(torch.linalg.vector_norm(obs_arr - ref_arr).item())
                    pair_max_abs = max(pair_max_abs, d_abs)
                    pair_max_l2 = max(pair_max_l2, d_l2)
                    if d_abs > PARITY_TOL:
                        raise T056Error(f"Parity check failed on {npz_key}: max_abs={d_abs} > {PARITY_TOL}")

                # Compare against t055b_latent_diagnostics.json summary metrics
                diag_ref = t055b_diag_ref["prompts"][pid]["conditions"][cond_suffix]
                obs_states = [anchor_lat] + [states_map[o] for o in range(1, 6)]
                obs_diag = compute_regime_metrics(
                    anchor_lat=anchor_lat,
                    native_states=obs_states,
                    native_progs=[k / 5.0 for k in range(6)],
                    common_ords=(0, 1, 2, 3, 4, 5),
                )
                for mk_obs, mk_ref in (
                    ("cumulative_path_l2_native", "cumulative_path_l2"),
                    ("net_displacement_l2", "net_displacement_l2"),
                    ("final_cos_vs_z0", "final_cos_vs_z0"),
                ):
                    mdiff = abs(float(obs_diag[mk_obs]) - float(diag_ref[mk_ref]))
                    max_met_abs = max(max_met_abs, mdiff)
                    if mdiff > PARITY_TOL:
                        raise T056Error(f"Metric parity failed on {pid} {cond_suffix} {mk_obs}: diff={mdiff}")

            max_lat_abs = max(max_lat_abs, pair_max_abs)
            max_lat_l2 = max(max_lat_l2, pair_max_l2)
            parity_items.append(
                {
                    "prompt_id": pid,
                    "arm_key": ak,
                    "zero_step_max_abs_err": 0.0,
                    "step1_dedup_max_abs_err": step1_diff,
                    "max_latent_abs_diff": pair_max_abs,
                    "max_latent_l2_diff": pair_max_l2,
                    "parity_pass": True,
                }
            )
            baseline_rollouts[(pid, ak)] = {"indep": indep_res, "n5": n5_res}

    parity_doc = {
        "schema": T056_PARITY_SCHEMA,
        "tolerance": PARITY_TOL,
        "all_passed": True,
        "max_zero_step_err": max_zero_err,
        "max_latent_abs_diff": max_lat_abs,
        "max_latent_l2_diff": max_lat_l2,
        "max_metric_abs_diff": max_met_abs,
        "pairs": parity_items,
    }
    _atomic_write_json(receipts_dir / "t056_n5_parity_receipt.json", parity_doc)

    # 4) Step C & D: Novel Regimes + Paired Eviction Control + Repeatability Probes
    compact_npz: dict[str, np.ndarray] = {}
    per_prompt_out: dict[str, Any] = {}
    eviction_pairs: list[dict[str, Any]] = []
    repeatability_checks: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for pid in prompt_ids:
        anchor_lat = prompt_tensors[pid]["unclip_emb"].to(device=dev, dtype=torch.float32)
        th = prompt_tensors[pid]["text_hidden"].to(device=dev, dtype=torch.float32)
        arms_out: dict[str, Any] = {}

        for ak in arm_keys:
            arm_short = ARM_SHORT_MAP[ak]
            w_model = wrapped_endpoints[ak]
            w_model.current_prompt_id = pid

            base = baseline_rollouts[(pid, ak)]
            persist_states = [anchor_lat.detach().cpu().clone() for _ in range(6)]
            indep_states = [anchor_lat.detach().cpu().clone()] + [base["indep"]["states_by_ordinal"][o].detach().cpu().clone() for o in range(1, 6)]
            n5_states = [anchor_lat.detach().cpu().clone()] + [base["n5"]["states_by_ordinal"][o].detach().cpu().clone() for o in range(1, 6)]

            w_model.current_tag = "internal_n15"
            n15_res = rollout_internal_with_trace(
                model=w_model,
                core_v1=core_v1,
                anchor_lat=anchor_lat,
                text_h=th,
                text_m=tm,
                n_steps=15,
                history_cap=history_cap,
            )
            if n15_res["eviction_count"] != 0:
                raise T056Error(f"Expected 0 evictions for internal_n15, got {n15_res['eviction_count']}")

            # Deterministic repeatability check on N=15 step 15
            w_model.current_tag = "deterministic_repeatability_probes"
            with torch.no_grad():
                # Input at step 15 had cur_state = states_list[14], hist_lat/prog = states 0..14
                s14 = n15_res["states_list"][14].to(device=dev)
                h_lat15 = torch.stack([s.reshape(-1) for s in n15_res["states_list"][:15]], dim=0).unsqueeze(0).to(device=dev)
                h_prog15 = torch.tensor([[k / 15.0 for k in range(15)]], dtype=torch.float32, device=dev)
                h_mask15 = torch.ones((1, 15), dtype=torch.bool, device=dev)
                c15 = torch.tensor([core_v1.schedule_coords_5tuple(16, 14, 15)], dtype=torch.float32, device=dev)
                rep_d = w_model(
                    anchor_latent=anchor_lat,
                    current_latent=s14,
                    history_latents=h_lat15,
                    history_progress=h_prog15,
                    history_valid_mask=h_mask15,
                    text_hidden_states=th,
                    text_valid_mask=tm,
                    transition=c15,
                    mode="local",
                )["delta_local"]
                rep_s15 = (s14 + rep_d).detach().cpu()
            rep_diff = float(torch.max(torch.abs(rep_s15 - n15_res["states_list"][15])).item())
            if rep_diff != 0.0:
                raise T056Error(f"Non-deterministic CPU forward on {pid} {ak}: diff={rep_diff}")
            repeatability_checks.append({"prompt_id": pid, "arm_key": ak, "max_abs_diff": rep_diff, "exact_parity": True})

            w_model.current_tag = "internal_n30"
            n30_res = rollout_internal_with_trace(
                model=w_model,
                core_v1=core_v1,
                anchor_lat=anchor_lat,
                text_h=th,
                text_m=tm,
                n_steps=30,
                history_cap=history_cap,
            )
            if n30_res["first_eviction_after_step"] != 16 or n30_res["first_affected_query_step"] != 17:
                raise T056Error(
                    f"Unexpected N30 eviction boundary: after_step={n30_res['first_eviction_after_step']}, "
                    f"affected={n30_res['first_affected_query_step']}"
                )

            # Bounded Paired Eviction Control at step 17
            snap17 = n30_res["snapshots_before_step17"]
            branches = build_paired_eviction_histories(
                snap17["all_states_0_to_16"],
                snap17["all_progs_0_to_16"],
                history_cap=history_cap,
            )
            std_delta = snap17["standard_delta_local"].reshape(-1).to(dtype=torch.float32)
            std_norm = float(torch.linalg.vector_norm(std_delta).item())
            cur_s16 = snap17["cur_state"].to(device=dev)
            coord17_t = torch.tensor([snap17["coord_5"]], dtype=torch.float32, device=dev)

            w_model.current_tag = "eviction_paired_controls_step17"
            branch_deltas: dict[str, torch.Tensor] = {"standard_cap16_drop_ord1": std_delta}
            branch_meta: dict[str, Any] = {
                "standard_cap16_drop_ord1": {
                    "retained_ordinals": branches["standard_cap16_drop_ord1"]["retained_ordinals"],
                    "retained_progress": branches["standard_cap16_drop_ord1"]["retained_progress"],
                    "history_len": 16,
                    "delta_norm": std_norm,
                }
            }
            for b_key in ("alt_cap16_drop_ord8", "uncapped_len17_ood"):
                b_spec = branches[b_key]
                with torch.no_grad():
                    b_out = w_model(
                        anchor_latent=anchor_lat,
                        current_latent=cur_s16,
                        history_latents=b_spec["hist_lat"].to(device=dev),
                        history_progress=b_spec["hist_prog"].to(device=dev),
                        history_valid_mask=b_spec["hist_mask"].to(device=dev),
                        text_hidden_states=th,
                        text_valid_mask=tm,
                        transition=coord17_t,
                        mode="local",
                    )["delta_local"]
                b_vec = b_out.detach().cpu().reshape(-1).to(dtype=torch.float32)
                branch_deltas[b_key] = b_vec
                branch_meta[b_key] = {
                    "retained_ordinals": b_spec["retained_ordinals"],
                    "retained_progress": b_spec["retained_progress"],
                    "history_len": b_spec["history_len"],
                    "label": "OOD_LEN17_GT_HISTORY_CAP16" if b_key == "uncapped_len17_ood" else "IN_ABI_CAP16_ALT_DROP_ORD8",
                    "delta_norm": float(torch.linalg.vector_norm(b_vec).item()),
                }

            def _diff_stats(vec_a: torch.Tensor, vec_b: torch.Tensor) -> dict[str, Any]:
                dl2 = float(torch.linalg.vector_norm(vec_a - vec_b).item())
                cos_ab, valid_ab = _cosine_vec(vec_a, vec_b)
                return {
                    "l2_diff": dl2,
                    "rel_l2": float(dl2 / max(1e-12, std_norm)),
                    "cosine": cos_ab,
                    "cosine_valid": valid_ab,
                }

            compact_npz[f"evict17_{pid}_{arm_short}_std"] = std_delta.numpy()
            compact_npz[f"evict17_{pid}_{arm_short}_alt8"] = branch_deltas["alt_cap16_drop_ord8"].numpy()
            compact_npz[f"evict17_{pid}_{arm_short}_len17"] = branch_deltas["uncapped_len17_ood"].numpy()

            eviction_pairs.append(
                {
                    "prompt_id": pid,
                    "arm_key": ak,
                    "query_step": 17,
                    "coord_5": [float(x) for x in snap17["coord_5"]],
                    "branches": branch_meta,
                    "diff_alt_cap16_drop_ord8_vs_std": _diff_stats(branch_deltas["alt_cap16_drop_ord8"], std_delta),
                    "diff_uncapped_len17_ood_vs_std": _diff_stats(branch_deltas["uncapped_len17_ood"], std_delta),
                    "diff_uncapped_len17_ood_vs_alt8": _diff_stats(branch_deltas["uncapped_len17_ood"], branch_deltas["alt_cap16_drop_ord8"]),
                }
            )

            w_model.current_tag = "ext_alpha_m15_dt02_a1_3"
            ext_res = rollout_ext_alpha_inconsistent(
                model=w_model,
                core_v1=core_v1,
                anchor_lat=anchor_lat,
                text_h=th,
                text_m=tm,
                m_steps=EXT_ALPHA_M,
                alpha=EXT_ALPHA_SCALE,
                dt_query=EXT_ALPHA_DT_QUERY,
                history_cap=history_cap,
            )

            regime_payloads = {
                "persistence": (persist_states, list(COMMON_P_GRID), (0, 1, 2, 3, 4, 5)),
                "independent": (indep_states, list(COMMON_P_GRID), (0, 1, 2, 3, 4, 5)),
                "internal_n5": (n5_states, list(COMMON_P_GRID), (0, 1, 2, 3, 4, 5)),
                "internal_n15": (n15_res["states_list"], n15_res["progs_list"], (0, 3, 6, 9, 12, 15)),
                "internal_n30": (n30_res["states_list"], n30_res["progs_list"], (0, 6, 12, 18, 24, 30)),
                "ext_alpha_m15_dt02_a1_3": (ext_res["states_list"], ext_res["progs_list"], (0, 3, 6, 9, 12, 15)),
            }

            regimes_metrics: dict[str, Any] = {}
            for rspec in REGIME_SPECS:
                rid = str(rspec["regime_id"])
                st_list, pr_list, c_ords = regime_payloads[rid]
                m_rec = compute_regime_metrics(
                    anchor_lat=anchor_lat,
                    native_states=st_list,
                    native_progs=pr_list,
                    common_ords=c_ords,
                )
                m_rec["legal_t032"] = bool(rspec["legal_t032"])
                if "intervention_label" in rspec:
                    m_rec["intervention_label"] = rspec["intervention_label"]
                if rid == "internal_n30":
                    m_rec["eviction_count"] = int(n30_res["eviction_count"])
                    m_rec["first_eviction_after_step"] = int(n30_res["first_eviction_after_step"])
                    m_rec["first_affected_query_step"] = int(n30_res["first_affected_query_step"])
                    m_rec["step16_retained_ords_before"] = n30_res["step_records"][15]["retained_ords_at_query"]
                    m_rec["step16_retained_ords_after"] = n30_res["step_records"][15]["retained_ords_after_append"]
                    m_rec["step17_retained_ords_at_query"] = n30_res["step_records"][16]["retained_ords_at_query"]
                regimes_metrics[rid] = m_rec

                compact_npz[f"traj_{pid}_{arm_short}_{rid}"] = np.stack(
                    [s.reshape(-1).numpy().astype(np.float32) for s in st_list], axis=0
                )

                csv_rows.append(
                    {
                        "prompt_id": pid,
                        "arm_key": ak,
                        "regime_id": rid,
                        "legal_t032": bool(rspec["legal_t032"]),
                        "n_steps": int(rspec["n_steps"]),
                        "net_displacement_l2": round(float(m_rec["net_displacement_l2"]), 6),
                        "cumulative_path_l2_native": round(float(m_rec["cumulative_path_l2_native"]), 6),
                        "cumulative_path_l2_common": round(float(m_rec["cumulative_path_l2_common"]), 6),
                        "straightness_native": "" if m_rec["straightness_native"] is None else round(float(m_rec["straightness_native"]), 6),
                        "straightness_common": "" if m_rec["straightness_common"] is None else round(float(m_rec["straightness_common"]), 6),
                        "final_cos_vs_z0": "" if m_rec["final_cos_vs_z0"] is None else round(float(m_rec["final_cos_vs_z0"]), 6),
                        "step_norm_over_dt_mean": "" if m_rec["step_norm_over_dt_mean"] is None else round(float(m_rec["step_norm_over_dt_mean"]), 6),
                        "adj_cos_native_mean": "" if m_rec["adjacent_cos_native_mean"] is None else round(float(m_rec["adjacent_cos_native_mean"]), 6),
                        "adj_cos_native_valid_count": m_rec["adjacent_cos_native_valid_count"],
                        "adj_cos_native_total_pairs": m_rec["adjacent_cos_native_total_pairs"],
                        "all_finite": m_rec["all_finite"],
                    }
                )

            # Paired common-grid comparisons (projected latent endpoint discrepancies, not full-state semigroup equality)
            comparisons = {
                "internal_n15_vs_internal_n5": compute_paired_common_grid_comparison(
                    n15_res["states_list"], (0, 3, 6, 9, 12, 15), n5_states, (0, 1, 2, 3, 4, 5)
                ),
                "internal_n30_vs_internal_n5": compute_paired_common_grid_comparison(
                    n30_res["states_list"], (0, 6, 12, 18, 24, 30), n5_states, (0, 1, 2, 3, 4, 5)
                ),
                "internal_n30_vs_internal_n15": compute_paired_common_grid_comparison(
                    n30_res["states_list"], (0, 6, 12, 18, 24, 30), n15_res["states_list"], (0, 3, 6, 9, 12, 15)
                ),
                "ext_alpha_vs_internal_n5": compute_paired_common_grid_comparison(
                    ext_res["states_list"], (0, 3, 6, 9, 12, 15), n5_states, (0, 1, 2, 3, 4, 5)
                ),
                "ext_alpha_vs_internal_n15": compute_paired_common_grid_comparison(
                    ext_res["states_list"], (0, 3, 6, 9, 12, 15), n15_res["states_list"], (0, 3, 6, 9, 12, 15)
                ),
                "independent_vs_internal_n5": compute_paired_common_grid_comparison(
                    indep_states, (0, 1, 2, 3, 4, 5), n5_states, (0, 1, 2, 3, 4, 5)
                ),
                "independent_vs_internal_n15": compute_paired_common_grid_comparison(
                    indep_states, (0, 1, 2, 3, 4, 5), n15_res["states_list"], (0, 3, 6, 9, 12, 15)
                ),
            }
            arms_out[ak] = {"regimes": regimes_metrics, "comparisons": comparisons}

        per_prompt_out[pid] = {
            "prompt": str(next(p["prompt"] for p in t055b.HISTORICAL_PROMPTS if str(p["prompt_id"]) == pid)),
            "z0_norm": float(torch.linalg.vector_norm(anchor_lat).item()),
            "arms": arms_out,
        }

    # Aggregate call ledger by category & check exact budget parity
    category_counts: dict[str, int] = {}
    for row in call_ledger:
        cat = str(row["category"])
        category_counts[cat] = category_counts.get(cat, 0) + 1

    zero_probes = sum(v for k, v in category_counts.items() if k.endswith("_zero_probe"))
    actual_total = len(call_ledger)
    expected_total = int(frozen_plan["pre_frozen_cpu_forward_budget"]["total_model_forwards"])
    if actual_total != expected_total:
        raise T056Error(f"CPU call ledger mismatch: actual={actual_total} != expected={expected_total}")

    ledger_doc = {
        "schema": T056_LEDGER_SCHEMA,
        "execution_mode": "CPU_ONLY",
        "prior_calls": 0,
        "decoder_calls": 0,
        "gpu_calls": 0,
        "total_model_forwards": actual_total,
        "zero_step_identity_probes_total": zero_probes,
        "counts_by_category": category_counts,
        "repeatability_checks": repeatability_checks,
        "reserve23_opened": False,
        "heldout50_opened": False,
        "excluded13_opened": False,
    }
    _atomic_write_json(receipts_dir / "t056_call_ledger.json", ledger_doc)

    eviction_doc = {
        "schema": T056_EVICTION_SCHEMA,
        "history_cap": history_cap,
        "first_eviction_after_step": 16,
        "first_affected_query_step": 17,
        "note": (
            "Observational step-17 paired control isolates history-window composition under identical "
            "prefix states [s_0..s_16] and canonical descriptor [1/30, 17/30, 16/30, 17/30, 1/30]. "
            "uncapped_len17_ood is explicitly out-of-distribution (> history_cap=16)."
        ),
        "pairs": eviction_pairs,
    }
    _atomic_write_json(receipts_dir / "t056_eviction_paired_control.json", eviction_doc)

    # Compute across-prompt summary aggregates per arm & regime
    aggregates: dict[str, Any] = {}
    for ak in arm_keys:
        arm_agg: dict[str, Any] = {"regimes": {}, "comparisons": {}}
        for rspec in REGIME_SPECS:
            rid = str(rspec["regime_id"])
            nets = [per_prompt_out[pid]["arms"][ak]["regimes"][rid]["net_displacement_l2"] for pid in prompt_ids]
            cnat = [per_prompt_out[pid]["arms"][ak]["regimes"][rid]["cumulative_path_l2_native"] for pid in prompt_ids]
            ccom = [per_prompt_out[pid]["arms"][ak]["regimes"][rid]["cumulative_path_l2_common"] for pid in prompt_ids]
            fcos = [per_prompt_out[pid]["arms"][ak]["regimes"][rid]["final_cos_vs_z0"] for pid in prompt_ids]
            arm_agg["regimes"][rid] = {
                "net_displacement_l2_mean": float(np.mean(nets)),
                "cumulative_path_l2_native_mean": float(np.mean(cnat)),
                "cumulative_path_l2_common_mean": float(np.mean(ccom)),
                "final_cos_vs_z0_mean": float(np.mean(fcos)),
            }
        comp_keys = tuple(per_prompt_out[prompt_ids[0]]["arms"][ak]["comparisons"].keys())
        for ck in comp_keys:
            gaps = [per_prompt_out[pid]["arms"][ak]["comparisons"][ck]["endpoint_l2_gap"] for pid in prompt_ids]
            coss = [per_prompt_out[pid]["arms"][ak]["comparisons"][ck]["endpoint_cosine"] for pid in prompt_ids]
            arm_agg["comparisons"][ck] = {
                "endpoint_l2_gap_mean": float(np.mean(gaps)),
                "endpoint_l2_gap_min": float(np.min(gaps)),
                "endpoint_l2_gap_max": float(np.max(gaps)),
                "endpoint_cosine_mean": float(np.mean(coss)),
            }
        aggregates[ak] = arm_agg

    metrics_doc = {
        "schema": T056_METRICS_SCHEMA,
        "common_p_grid": list(COMMON_P_GRID),
        "n5_parity_max_abs_diff": max_lat_abs,
        "deterministic_repeatability_max_abs_diff": max(x["max_abs_diff"] for x in repeatability_checks),
        "aggregates_by_arm": aggregates,
        "per_prompt": per_prompt_out,
    }
    _atomic_write_json(receipts_dir / "t056_cpu_metrics_summary.json", metrics_doc)

    # Save CSV
    csv_path = receipts_dir / "t056_per_prompt_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Save compact trajectories NPZ
    arrays_path = arrays_dir / "t056_cpu_trajectories_compact.npz"
    np.savez(arrays_path, **compact_npz)

    # Render F1..F4 PNGs
    fig_specs = render_t056_figures(
        figures_dir=figures_dir,
        metrics_doc=metrics_doc,
        eviction_doc=eviction_doc,
        support_doc=support_doc,
    )
    _atomic_write_json(
        receipts_dir / "t056_figure_specs.json",
        {"schema": T056_FIGSPEC_SCHEMA, "figures": fig_specs},
    )

    return {
        "schema": T056_CORE_SCHEMA,
        "out_dir": str(out_dir),
        "total_model_forwards": actual_total,
        "n5_parity_max_abs_diff": max_lat_abs,
        "repeatability_max_abs_diff": max(x["max_abs_diff"] for x in repeatability_checks),
        "figures": [f["filename"] for f in fig_specs],
    }


def _parse_args() -> argparse.Namespace:
    reports_dir = t055_core.DEFAULT_SPLITS_DIR.parent.parent
    parser = argparse.ArgumentParser(description="STC-T056 Consolidated CPU Operator Dynamics Diagnostics")
    parser.add_argument("--t055b-task-dir", type=Path, default=CONTROL_ROOT / "tasks" / "T055B_HISTORICAL_PROMPTS")
    parser.add_argument(
        "--t055b-release-dir",
        type=Path,
        default=reports_dir / "STC_STAGE_A_T055B_HISTORICAL_PROMPTS_VISUAL_V1_20261211",
    )
    parser.add_argument("--t053-run-out-dir", type=Path, default=t055_core.DEFAULT_T053_RUN_OUT_DIR)
    parser.add_argument("--t053-config-path", type=Path, default=t055_core.DEFAULT_T053_CONFIG_PATH)
    parser.add_argument(
        "--t053-plan-path",
        type=Path,
        default=reports_dir / "STC_STAGE_A_T053_FULL_TRAINER_FINAL_EXECUTION_RELEASE_V2_20261210" / "t053_v2_prospective_plan.json",
    )
    parser.add_argument("--out-dir", type=Path, default=CONTROL_ROOT / "tasks" / "T056_CPU_OPERATOR_DYNAMICS")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    res = run_t056_cpu_diagnostics(
        t055b_task_dir=args.t055b_task_dir,
        t055b_release_dir=args.t055b_release_dir,
        t053_run_out_dir=args.t053_run_out_dir,
        t053_config_path=args.t053_config_path,
        t053_plan_path=args.t053_plan_path,
        out_dir=args.out_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
