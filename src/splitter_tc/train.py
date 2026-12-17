"""Config-driven teacher-forced SmoothL1 trainer with fail-closed CUDA policy."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from splitter_tc.config import TrainConfig, resolve_device, set_deterministic_seed
from splitter_tc.model import SplitterV3cModel


def run_synthetic_training_smoke(
    *,
    model: SplitterV3cModel,
    train_cfg: TrainConfig,
) -> dict[str, Any]:
    """Run a bounded teacher-forced SmoothL1 training loop on synthetic tensors (no datasets)."""
    set_deterministic_seed(train_cfg.seed)
    dev = resolve_device(
        train_cfg.device,
        is_training=True,
        allow_cpu_fallback_for_training=train_cfg.allow_cpu_fallback_for_training,
    )
    model = model.to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=float(train_cfg.lr))

    losses: list[float] = []
    ld = model.config.latent_dim
    td = model.config.text_dim
    bsz = int(train_cfg.batch_size)
    for _ in range(int(train_cfg.updates)):
        z0 = torch.randn(bsz, ld, device=dev)
        z_cur = z0 + 0.05 * torch.randn(bsz, ld, device=dev)
        target_delta = 0.02 * torch.randn(bsz, ld, device=dev)
        hist = torch.stack([z0, z_cur], dim=1)
        hprog = torch.tensor([[0.0, 0.2]] * bsz, dtype=torch.float32, device=dev)
        hmask = torch.ones(bsz, 2, dtype=torch.bool, device=dev)
        th = torch.randn(bsz, 16, td, device=dev)
        tm = torch.ones(bsz, 16, dtype=torch.bool, device=dev)
        tr = torch.tensor([[0.1, 0.3, 0.2, 0.3, 0.1]] * bsz, dtype=torch.float32, device=dev)

        opt.zero_grad(set_to_none=True)
        out = model(
            anchor_latent=z0,
            current_latent=z_cur,
            history_latents=hist,
            history_progress=hprog,
            history_valid_mask=hmask,
            text_hidden_states=th,
            text_valid_mask=tm,
            transition=tr,
            mode="local",
        )
        loss = F.smooth_l1_loss(out["delta_local"], target_delta, beta=float(train_cfg.huber_beta))
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    model.eval()
    return {
        "updates_completed": len(losses),
        "device": str(dev),
        "initial_loss": round(losses[0], 6) if losses else None,
        "final_loss": round(losses[-1], 6) if losses else None,
    }
