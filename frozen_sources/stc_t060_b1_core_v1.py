#!/usr/bin/env python3
"""STC-T060-B1 Core — Controlled Motion Learning (Frozen / Fine-tune / Scratch on 120 S3P TRAIN Clips).

Binding scientific & custody invariants:
- Strictly 120 admissible cached S3P TRAIN clips (16 Fit80 groups / 80 clips; 8 Probe40 groups / 40 clips).
- S3P QA Gate B remains CLOSED; DEV8/TEST8 sealed; 0 Prior / 0 Vision / 0 K22 decoder calls.
- Exact 32-frame uniform on-grid mapping: frame_indices = [0, 4, 8, ..., 124], ord=0..31,
  dt_sec = 4/24 = 0.166667 s, span_sec = 124/24 = 5.166667 s, p_k = k/31.0, h = 1/31 (0 off-grid, 0 future).
- Primary endpoint: paired group-macro (8 Probe40 groups) recursive endpoint SmoothL1 at prefix_warm K=30 (ord 1 -> 31).
- Non-neural baselines: Hold (zero disp -> cosine explicitly None/NA), ConstVel (prefix-warm ONLY), Fit-Mean (Fit80 ONLY).
- Predeclared positive bounded prediction criterion: beats min(Hold, ConstVel, Fit-Mean) by >= 0.005 SmoothL1
  across 3/3 seeds with 95% group-bootstrap CI upper < 0 AND static false-motion excess <= +0.05 above matched empirical floor.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

T060_B1_CORE_SCHEMA = "stc-t060-b1-core-v1"
T060_B1_MANIFEST_SCHEMA = "stc-t060-b1-execution-manifest-v1"

EXPECTED_ARM_A_S42_U4096_SHA256 = "d483fe17ff9188b49cbe0a9685de139d6e9b6ce40aa8ba33c87312278243c35e"
EXPECTED_K22_PRIOR_REV = "9fc51ad5732afc5d031724219d22e6c42179c5a8"

FRAME_INDICES_32: tuple[int, ...] = tuple(range(0, 128, 4))  # 0, 4, 8, ..., 124 (32 on-grid frames)
N_GRID_FRAMES = 32
FPS_S3P = 24.0
DT_SEC_STEP = 4.0 / FPS_S3P
TOTAL_SPAN_SEC = 124.0 / FPS_S3P
HISTORY_CAP = 16

SEEDS: tuple[int, ...] = (17, 42, 101)
UPDATES_PER_UNIT = 1024
MAX_TOTAL_TRAINING_UPDATES = 6144  # 6 units (3 FT + 3 Scratch) x 1024
MAX_TEXT_ENCODE_CLIPS = 80
MAX_TEXT_ENCODE_BATCHES = 10
TEXT_ENCODE_BATCH_SIZE = 8
MAX_EVAL_FORWARDS_CEILING = 25000

BATCH_SIZE = 32
LR_MAX = 3e-5
LR_MIN = 3e-6
WARMUP_UPDATES = 48
SL1_BETA = 1.0
WEIGHT_DECAY = 1e-2
GRAD_CLIP_NORM = 1.0

PRIMARY_HORIZON_TAG = "prefix_warm_k30"  # ord 1 -> 31 (exact 30 recursive steps, prefix=[0, 1])
MEANINGFUL_SL1_MARGIN = 0.005
MAX_STATIC_FALSE_MOTION_EXCESS = 0.05
ZERO_DENOM_TOL = 1e-12

FIT80_GROUPS: tuple[str, ...] = (
    "grp_000", "grp_010", "grp_020", "grp_026",
    "grp_030", "grp_032", "grp_040", "grp_050",
    "grp_056", "grp_060", "grp_062", "grp_064",
    "grp_065", "grp_070", "grp_074", "grp_075",
)
PROBE40_GROUPS: tuple[str, ...] = (
    "grp_001", "grp_006", "grp_014", "grp_023",
    "grp_035", "grp_037", "grp_041", "grp_076",
)

MANDATORY_PINNED_SCRIPTS_B1: tuple[str, ...] = (
    "stc_t060_b1_core_v1.py",
    "stc_t060_b1_runner_v1.py",
    "stc_t060_b1_supervisor_v1.py",
    "stc_stage_a_t032_v3_ladder_core_v1.py",
    "stc_stage_a_t044_unified_trainer_core_v2_2.py",
    "stc_stage_a_t055_frozen_visual_runner_v1.py",
    "stc_stage_a_t058_vis_external_supervisor_v2.py",
)


class T060B1Error(RuntimeError):
    """Fail-closed domain error for STC-T060-B1."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class BoundedCountLedger:
    """File-locked monotonic fail-closed budget ledger (texts, updates, or eval forwards)."""

    def __init__(self, path: Path, *, ledger_kind: str, max_count: int) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.ledger_kind = str(ledger_kind)
        self.max_count = int(max_count)

    def _read_unlocked(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "schema": f"stc-t060-b1-{self.ledger_kind}-ledger-v1",
                "max_count": self.max_count,
                "used_count": 0,
                "events": [],
            }
        return json.loads(self.path.read_text(encoding="utf-8"))

    def reserve(self, count: int, *, tag: str, nonce: str) -> dict[str, Any]:
        n = int(count)
        if n < 0:
            raise T060B1Error(f"NEGATIVE_RESERVE:{self.ledger_kind}:{n}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_unlocked()
                used = int(data.get("used_count", 0))
                if used + n > self.max_count:
                    raise T060B1Error(f"BUDGET_EXCEEDED:{self.ledger_kind}:{used}+{n}>{self.max_count}")
                data["used_count"] = used + n
                data.setdefault("events", []).append({
                    "ts_utc": utc_now_iso(),
                    "nonce": str(nonce),
                    "tag": str(tag),
                    "delta": n,
                    "cumulative": data["used_count"],
                })
                atomic_write_json(self.path, data)
                return data
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def snapshot(self) -> dict[str, Any]:
        return self._read_unlocked()


def build_hybrid_proxy_32(visual_128: np.ndarray, prior_z0: np.ndarray, *, pure_e: bool = False) -> np.ndarray:
    """Subsample 128-frame visual CLIP array onto exact 32-frame grid [0,4,...,124] and shift to z_0 (or pure E_t)."""
    v = np.asarray(visual_128, dtype=np.float32)
    if v.shape != (128, 1280):
        raise T060B1Error(f"INVALID_VISUAL_SHAPE:{v.shape}")
    e32 = v[list(FRAME_INDICES_32)]  # (32, 1280)
    if pure_e:
        return e32.copy()
    z0 = np.asarray(prior_z0, dtype=np.float32).reshape(1, 1280)
    return (z0 + (e32 - e32[0:1])).astype(np.float32)


def smooth_l1_np(pred: np.ndarray, target: np.ndarray, beta: float = SL1_BETA) -> float:
    diff = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64))
    b = float(beta)
    loss = np.where(diff < b, 0.5 * (diff * diff) / b, diff - 0.5 * b)
    return float(np.mean(loss))


def safe_cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    """Return cosine similarity or None (NA/undefined) if either vector norm <= ZERO_DENOM_TOL."""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= ZERO_DENOM_TOL or nb <= ZERO_DENOM_TOL or not (math.isfinite(na) and math.isfinite(nb)):
        return None
    return float(np.dot(va, vb) / (na * nb))


def step_gram_entropy_rank_and_r(deltas: np.ndarray) -> tuple[float | None, float | None, int]:
    """Within-trajectory step Gram entropy rank and resultant R on valid nonzero increments."""
    x = np.asarray(deltas, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        return None, None, 0
    norms = np.linalg.norm(x, axis=-1)
    valid = norms > ZERO_DENOM_TOL
    n_valid = int(np.sum(valid))
    if n_valid < 2:
        return None, None, n_valid
    u = x[valid] / norms[valid, None]
    gram = (u @ u.T) / float(n_valid)
    eigs = np.linalg.eigvalsh(gram)
    pos = eigs[eigs > 1e-15]
    if pos.size == 0:
        return None, None, n_valid
    p = pos / float(np.sum(pos))
    eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    res_r = float(np.linalg.norm(np.mean(u, axis=0)))
    return eff_rank, res_r, n_valid


def cross_clip_e_common_and_rank(net_disps: np.ndarray) -> tuple[float | None, float | None]:
    """Cross-clip common NET displacement energy and cross-clip Gram entropy rank (distinct from within-traj rank)."""
    x = np.asarray(net_disps, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        return None, None
    mean_d = np.mean(x, axis=0)
    tot_e = float(np.mean(np.sum(x * x, axis=-1)))
    e_common = float(np.sum(mean_d * mean_d) / tot_e) if tot_e > ZERO_DENOM_TOL else None
    rank, _, _ = step_gram_entropy_rank_and_r(x)
    return e_common, rank


def compute_baselines_for_interval(
    *,
    trajs_probe: Mapping[str, np.ndarray],
    fit_mean_disp: np.ndarray,
    start_ord: int,
    k_steps: int,
    allow_const_vel: bool,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute Hold, Fit-Mean, and (for prefix_warm only) ConstVel endpoint predictions on identical prefix."""
    end_ord = int(start_ord) + int(k_steps)
    if end_ord >= N_GRID_FRAMES or start_ord < 0 or k_steps <= 0:
        raise T060B1Error(f"OFF_GRID_INTERVAL:start={start_ord},k={k_steps}")
    if allow_const_vel and start_ord < 1:
        raise T060B1Error("CONST_VEL_REQUIRES_OBSERVED_PREVIOUS_STEP")

    out: dict[str, dict[str, np.ndarray]] = {"hold": {}, "fit_mean": {}}
    if allow_const_vel:
        out["const_vel"] = {}

    fmd = np.asarray(fit_mean_disp, dtype=np.float32).reshape(1280)
    for sid, tr in trajs_probe.items():
        z_start = np.asarray(tr[start_ord], dtype=np.float32)
        out["hold"][sid] = z_start.copy()
        out["fit_mean"][sid] = (z_start + fmd).astype(np.float32)
        if allow_const_vel:
            # Observed previous step tangent: (z[start_ord] - z[start_ord - 1]) scaled by k_steps
            v_obs = np.asarray(tr[start_ord] - tr[start_ord - 1], dtype=np.float32)
            out["const_vel"][sid] = (z_start + float(k_steps) * v_obs).astype(np.float32)
    return out


def paired_group_bootstrap(
    group_diffs: Sequence[float],
    *,
    n_boot: int = 2000,
    rng_seed: int = 17,
) -> dict[str, float]:
    """Paired group-macro bootstrap CI over group-level differences."""
    arr = np.asarray(list(group_diffs), dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_lt_0": float("nan")}
    rng = np.random.default_rng(int(rng_seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": round(float(np.mean(arr)), 6),
        "ci_low": round(float(np.quantile(means, 0.025)), 6),
        "ci_high": round(float(np.quantile(means, 0.975)), 6),
        "p_lt_0": round(float(np.mean(means < 0.0)), 6),
    }


def evaluate_prediction_vs_gt(
    *,
    pred_end: np.ndarray,
    z_start: np.ndarray,
    gt_end: np.ndarray,
) -> dict[str, Any]:
    """Single-clip endpoint SmoothL1, L2 error, displacement norm, magnitude ratio, and safe direction cosine."""
    sl1 = smooth_l1_np(pred_end, gt_end)
    l2_err = float(np.linalg.norm(np.asarray(pred_end, dtype=np.float64) - np.asarray(gt_end, dtype=np.float64)))
    pred_disp = np.asarray(pred_end, dtype=np.float64) - np.asarray(z_start, dtype=np.float64)
    gt_disp = np.asarray(gt_end, dtype=np.float64) - np.asarray(z_start, dtype=np.float64)
    p_norm = float(np.linalg.norm(pred_disp))
    g_norm = float(np.linalg.norm(gt_disp))
    mag_ratio = (p_norm / g_norm) if g_norm > ZERO_DENOM_TOL else None
    d_cos = safe_cosine(pred_disp, gt_disp)  # None/NA for Hold (p_norm == 0) or zero GT
    return {
        "endpoint_sl1": round(sl1, 6),
        "endpoint_l2_err": round(l2_err, 6),
        "pred_disp_norm": round(p_norm, 6),
        "gt_disp_norm": round(g_norm, 6),
        "mag_ratio": round(mag_ratio, 6) if mag_ratio is not None else None,
        "dir_cos": round(d_cos, 6) if d_cos is not None else None,
        "dir_cos_defined": d_cos is not None,
    }


def compute_physical_law_diagnostics(
    *,
    clip_pred_norms: Mapping[str, float],
    clip_pred_disps: Mapping[str, np.ndarray],
    clip_meta: Mapping[str, Mapping[str, Any]],
    privileged_stats: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Separate evaluation-only physical diagnostics (correlation/contrast alone != physical-law proof)."""
    by_group: dict[str, dict[str, str]] = {}
    for sid, meta in clip_meta.items():
        if sid in clip_pred_disps:
            by_group.setdefault(str(meta["group_id"]), {})[str(meta["role"])] = sid

    app_cos: list[float] = []
    dyn_l2: list[float] = []
    int_l2: list[float] = []
    mov_norms: list[float] = []
    stat_norms: list[float] = []
    for gid, roles in sorted(by_group.items()):
        if "base" in roles and "appearance" in roles:
            c = safe_cosine(clip_pred_disps[roles["base"]], clip_pred_disps[roles["appearance"]])
            if c is not None:
                app_cos.append(c)
        if "base" in roles and "dynamics" in roles:
            dyn_l2.append(float(np.linalg.norm(clip_pred_disps[roles["base"]] - clip_pred_disps[roles["dynamics"]])))
        if "base" in roles and "intervention" in roles:
            int_l2.append(float(np.linalg.norm(clip_pred_disps[roles["base"]] - clip_pred_disps[roles["intervention"]])))
        for r, sid in roles.items():
            if r == "counterfactual":
                stat_norms.append(float(clip_pred_norms[sid]))
            else:
                mov_norms.append(float(clip_pred_norms[sid]))

    speed_corr = None
    speed_n = 0
    if privileged_stats:
        xs, ys = [], []
        for sid, pnorm in clip_pred_norms.items():
            st = privileged_stats.get(sid)
            if st is not None and st.get("mean_3d_speed_mps") is not None:
                xs.append(float(pnorm))
                ys.append(float(st["mean_3d_speed_mps"]))
        speed_n = len(xs)
        if speed_n >= 3 and np.std(xs) > ZERO_DENOM_TOL and np.std(ys) > ZERO_DENOM_TOL:
            speed_corr = round(float(np.corrcoef(xs, ys)[0, 1]), 6)

    return {
        "disclaimer": "Evaluation-only physical diagnostics on admissible TRAIN groups; correlation or contrast alone is not proof of physical-law recovery.",
        "group_count_total": len(by_group),
        "base_vs_appearance_cos_mean": round(float(np.mean(app_cos)), 6) if app_cos else None,
        "base_vs_appearance_n": len(app_cos),
        "base_vs_dynamics_disp_l2_mean": round(float(np.mean(dyn_l2)), 6) if dyn_l2 else None,
        "base_vs_dynamics_n": len(dyn_l2),
        "base_vs_intervention_disp_l2_mean": round(float(np.mean(int_l2)), 6) if int_l2 else None,
        "base_vs_intervention_n": len(int_l2),
        "moving_mean_pred_norm": round(float(np.mean(mov_norms)), 6) if mov_norms else None,
        "static_mean_pred_norm": round(float(np.mean(stat_norms)), 6) if stat_norms else None,
        "moving_minus_static_pred_norm": round(float(np.mean(mov_norms) - np.mean(stat_norms)), 6) if (mov_norms and stat_norms) else None,
        "speed_3d_pearson_r": speed_corr,
        "speed_3d_n": speed_n,
    }
