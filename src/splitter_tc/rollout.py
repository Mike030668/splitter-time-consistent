"""Closed-loop recursive rollout with anchor-preserving history_cap and FP64 geometry diagnostics."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ofl_core import GeometryDiagnostics
from splitter_tc.model import SplitterV3cModel


def schedule_coords_5tuple(n_frames: int, src_ord: int, dst_ord: int) -> tuple[float, float, float, float, float]:
    """Canonical Article 3 5-tuple transition descriptor on normalized progress p in [0, 1]."""
    denom = float(max(1, int(n_frames) - 1))
    p_src = float(src_ord) / denom
    p_dst = float(dst_ord) / denom
    dt = p_dst - p_src
    return (dt, p_dst, p_src, p_dst, abs(dt))


def _append_capped_history(
    hist_lat: torch.Tensor,
    hist_prog: torch.Tensor,
    new_lat: torch.Tensor,
    new_prog: float,
    *,
    history_cap: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append next latent state while preserving anchor at index 0 when len > history_cap."""
    next_l = torch.cat([hist_lat, new_lat.unsqueeze(1)], dim=1)
    p_t = torch.full((hist_prog.size(0), 1), float(new_prog), dtype=hist_prog.dtype, device=hist_prog.device)
    next_p = torch.cat([hist_prog, p_t], dim=1)
    if next_l.size(1) > int(history_cap):
        keep = int(history_cap) - 1
        next_l = torch.cat([next_l[:, :1, :], next_l[:, -keep:, :]], dim=1)
        next_p = torch.cat([next_p[:, :1], next_p[:, -keep:]], dim=1)
    return next_l, next_p


def rollout_v3c_n_steps(
    *,
    model: SplitterV3cModel,
    anchor_latent: torch.Tensor,
    text_hidden_states: torch.Tensor,
    text_valid_mask: torch.Tensor | None = None,
    n_steps: int = 30,
    alpha: float = 1.0,
    history_cap: int = 16,
) -> dict[str, Any]:
    """Run closed-loop causal rollout z_{k+1} = z_k + alpha * delta_k (zero clipping/normalization)."""
    model.eval()
    dev = next(model.parameters()).device
    z0 = anchor_latent.to(dev, dtype=torch.float32).reshape(1, -1)
    th = text_hidden_states.to(dev, dtype=torch.float32)
    tm = text_valid_mask.to(dev, dtype=torch.bool) if text_valid_mask is not None else torch.ones(th.shape[:2], dtype=torch.bool, device=dev)

    z_cur = z0.clone()
    hist_l = z0.unsqueeze(1).clone()
    hist_p = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    states = [z0[0].detach().cpu().numpy().copy()]
    raw_deltas: list[np.ndarray] = []

    n_frames = int(n_steps) + 1
    with torch.no_grad():
        for k in range(int(n_steps)):
            c5 = schedule_coords_5tuple(n_frames, k, k + 1)
            tr = torch.tensor([c5], dtype=torch.float32, device=dev)
            h_mask = torch.ones(hist_l.shape[:2], dtype=torch.bool, device=dev)
            out = model(
                anchor_latent=z0,
                current_latent=z_cur,
                history_latents=hist_l,
                history_progress=hist_p,
                history_valid_mask=h_mask,
                text_hidden_states=th,
                text_valid_mask=tm,
                transition=tr,
                mode="local",
            )
            d_loc = out["delta_local"]
            raw_deltas.append(d_loc[0].detach().cpu().numpy().copy())
            z_cur = z_cur + float(alpha) * d_loc
            states.append(z_cur[0].detach().cpu().numpy().copy())
            hist_l, hist_p = _append_capped_history(hist_l, hist_p, z_cur, c5[1], history_cap=history_cap)

    traj = np.stack(states, axis=0)
    deltas_np = np.stack(raw_deltas, axis=0) if raw_deltas else np.zeros((0, z0.size(-1)), dtype=np.float32)
    z64 = traj.astype(np.float64)
    step_norms = np.linalg.norm(np.diff(z64, axis=0), axis=-1) if traj.shape[0] > 1 else np.array([0.0])
    path_len = float(np.sum(step_norms))
    net_disp = float(np.linalg.norm(z64[-1] - z64[0]))
    gram = GeometryDiagnostics.gram_and_resultant(deltas_np) if deltas_np.shape[0] > 0 else {}
    return {
        "trajectory": traj,
        "raw_deltas": deltas_np,
        "metrics": {
            "max_state_norm": round(float(np.max(np.linalg.norm(z64, axis=-1))), 6),
            "net_disp_l2": round(net_disp, 6),
            "path_length_l2": round(path_len, 6),
            "straightness": round(net_disp / path_len, 6) if path_len > 1e-12 else None,
            "step_gram_effective_rank": round(float(gram.get("effective_rank", 0.0)), 6),
            "step_resultant_r": round(float(gram.get("resultant_R", 0.0)), 6),
        },
    }
