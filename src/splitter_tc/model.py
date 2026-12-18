"""Clean, self-contained Splitter V3c PyTorch model with exact 80-key parity and safetensors I/O."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from splitter_tc.config import SplitterV3cConfig


class ScalarFourierEmbedding(nn.Module):
    def __init__(self, d_model: int, num_frequencies: int = 16):
        super().__init__()
        freqs = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("frequencies", freqs, persistent=False)
        self.proj = nn.Linear(1 + 2 * num_frequencies, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phase = 2.0 * torch.pi * x.unsqueeze(-1) * self.frequencies
        feats = torch.cat([x.unsqueeze(-1), torch.sin(phase), torch.cos(phase)], dim=-1)
        return self.proj(feats)


class TransitionEncoder(nn.Module):
    INPUT_DIM = 5

    def __init__(self, d_model: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(self.INPUT_DIM + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, descriptor: torch.Tensor) -> torch.Tensor:
        if descriptor.ndim != 2 or descriptor.size(-1) != self.INPUT_DIM:
            raise ValueError(f"transition must have shape [B, 5], got {tuple(descriptor.shape)}")
        local_step = descriptor[:, :1]
        engineered = torch.cat([descriptor, local_step.abs(), torch.sign(local_step)], dim=-1)
        return self.norm(self.net(engineered))


class ConditionalCausalBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ff_mult: int, dropout: float):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * d_model, d_model),
        )
        self.film_attn = nn.Linear(d_model, 2 * d_model)
        self.film_ffn = nn.Linear(d_model, 2 * d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _modulate(x: torch.Tensor, cond: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        gamma, beta = layer(cond).chunk(2, dim=-1)
        return x * (1.0 + torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        attn_mask: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_in = self._modulate(self.norm1(x), cond, self.film_attn)
        attn_out, _ = self.attn(
            attn_in,
            attn_in,
            attn_in,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(attn_out)
        ffn_in = self._modulate(self.norm2(x), cond, self.film_ffn)
        x = x + self.dropout(self.ffn(ffn_in))
        return x


class SplitterV3cModel(nn.Module):
    """Splitter V3c explicit step-scaled latent increment operator.

    Exact 80-key state-dict parity with `frozen_sources/stc_stage_a_t032_v3_ladder_core_v1.py`.
    In the canonical Article 3 (`T053`–`T061-B`) regime (`mode="local"`):
      - `local_direction_head` predicts unconstrained local rate `v` (w.r.t. normalized progress
        `p in [0, 1]`, not unit-normalized), scaled by `h = transition[:, 0:1]` so
        `delta_local = h * v` and `pred_local = current + delta_local`.
      - `anchor_direction_head` and `hybrid_gate` are present in the 80-key ABI for ladder
        compatibility, but are INACTIVE (untrained) in all canonical local-only runs.
    """

    def __init__(self, config: SplitterV3cConfig = SplitterV3cConfig()):
        super().__init__()
        if config.arch_variant != "v3c":
            raise ValueError(f"SplitterV3cModel expects arch_variant='v3c', got {config.arch_variant!r}")
        self.config = config
        d = config.d_model
        ld = config.latent_dim

        # Exact parameter creation order matching frozen V3c ABI
        self.state_proj = nn.Linear(ld, d)
        self.delta_proj = nn.Linear(ld, d)
        self.accel_proj = nn.Linear(ld, d)
        self.anchor_proj = nn.Linear(ld, d)
        self.text_proj = nn.Linear(config.text_dim, d)
        self.progress_embed = ScalarFourierEmbedding(d, config.fourier_features)
        self.transition_encoder = TransitionEncoder(d, config.transition_hidden_dim)

        self.trajectory_blocks = nn.ModuleList(
            [
                ConditionalCausalBlock(
                    d_model=d,
                    num_heads=config.num_heads,
                    ff_mult=config.ff_mult,
                    dropout=config.dropout,
                )
                for _ in range(config.num_trajectory_layers)
            ]
        )

        self.semantic_query_norm = nn.LayerNorm(d)
        self.text_norm = nn.LayerNorm(d)
        self.semantic_attn = nn.MultiheadAttention(d, num_heads=config.num_heads, dropout=config.dropout, batch_first=True)

        self.traj_film = nn.Linear(d, 2 * d)
        self.sem_film = nn.Linear(d, 2 * d)

        self.fusion = nn.Sequential(
            nn.Linear(5 * d, 2 * d),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(2 * d, d),
            nn.LayerNorm(d),
        )

        self.writer_norm = nn.LayerNorm(d)
        self.writer = nn.Sequential(
            nn.Linear(d, config.ff_mult * d),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ff_mult * d, d),
        )

        self.local_direction_head = nn.Linear(d, ld)
        # Inactive in canonical Article 3 local-only training (preserved for 80-key checkpoint ABI)
        self.anchor_direction_head = nn.Linear(d, ld)
        self.hybrid_gate = nn.Linear(d, 1)

    @staticmethod
    def _to_2d_latent(x: torch.Tensor, name: str) -> torch.Tensor:
        if x.ndim == 3 and x.size(1) == 1:
            x = x[:, 0, :]
        if x.ndim != 2:
            raise ValueError(f"{name} must have shape [B, D] or [B, 1, D], got {tuple(x.shape)}")
        return x

    @staticmethod
    def _apply_film(x: torch.Tensor, cond: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        gamma, beta = layer(cond).chunk(2, dim=-1)
        return x * (1.0 + torch.tanh(gamma)) + beta

    @staticmethod
    def _last_valid_token(sequence: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
        if valid_mask is None:
            return sequence[:, -1]
        lengths = valid_mask.long().sum(dim=1).clamp(min=1) - 1
        batch_idx = torch.arange(sequence.size(0), device=sequence.device)
        return sequence[batch_idx, lengths]

    def encode_trajectory(
        self,
        history_latents: torch.Tensor,
        history_progress: torch.Tensor,
        *,
        transition_embedding: torch.Tensor,
        history_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if history_latents.ndim != 3:
            raise ValueError(f"history_latents must be [B, L, D], got {tuple(history_latents.shape)}")
        deltas = torch.zeros_like(history_latents)
        if history_latents.size(1) > 1:
            deltas[:, 1:] = history_latents[:, 1:] - history_latents[:, :-1]
        accels = torch.zeros_like(history_latents)
        if history_latents.size(1) > 2:
            accels[:, 2:] = deltas[:, 2:] - deltas[:, 1:-1]
        x = (
            self.state_proj(history_latents)
            + self.progress_embed(history_progress)
            + self.delta_proj(deltas)
            + self.accel_proj(accels)
        )
        length = history_latents.size(1)
        attn_mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1)
        key_padding_mask = None
        if history_valid_mask is not None:
            key_padding_mask = ~history_valid_mask.bool()
            if key_padding_mask.all(dim=1).any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[:, 0] = False
        for blk in self.trajectory_blocks:
            x = blk(x, transition_embedding, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        return x

    def forward(
        self,
        *,
        anchor_latent: torch.Tensor,
        current_latent: torch.Tensor,
        transition: torch.Tensor,
        text_hidden_states: torch.Tensor,
        history_latents: torch.Tensor,
        history_progress: torch.Tensor,
        mode: Literal["local", "anchor", "hybrid"] = "local",
        history_valid_mask: torch.Tensor | None = None,
        text_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if mode not in ("local", "anchor", "hybrid"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        anchor = self._to_2d_latent(anchor_latent, "anchor_latent")
        current = self._to_2d_latent(current_latent, "current_latent")
        step = self.transition_encoder(transition)
        current_h = self.state_proj(current)
        anchor_h = self.anchor_proj(anchor)

        traj_seq = self.encode_trajectory(
            history_latents,
            history_progress,
            transition_embedding=step,
            history_valid_mask=history_valid_mask,
        )
        traj_ctx = self._apply_film(self._last_valid_token(traj_seq, history_valid_mask), step, self.traj_film)

        text_h = self.text_norm(self.text_proj(text_hidden_states))
        sem_query = self.semantic_query_norm(current_h + step).unsqueeze(1)
        text_kpm = (~text_valid_mask.bool()) if text_valid_mask is not None else None
        sem_ctx, _ = self.semantic_attn(sem_query, text_h, text_h, key_padding_mask=text_kpm, need_weights=False)
        sem_ctx = self._apply_film(sem_ctx[:, 0], step, self.sem_film)
        if text_valid_mask is not None:
            sem_ctx = torch.where(text_valid_mask.any(dim=1).unsqueeze(-1), sem_ctx, torch.zeros_like(sem_ctx))

        fused = self.fusion(torch.cat([current_h, anchor_h, traj_ctx, sem_ctx, step], dim=-1))
        writer_state = fused + self.writer(self.writer_norm(fused))

        local_rate = self.local_direction_head(writer_state)
        anchor_rate = self.anchor_direction_head(writer_state)
        local_step = transition[:, 0:1]
        anchor_step = transition[:, 1:2]
        delta_local = local_step * local_rate
        pred_local = current + delta_local
        delta_anchor = anchor_step * anchor_rate
        pred_anchor = anchor + delta_anchor
        gate = torch.sigmoid(self.hybrid_gate(writer_state))
        pred_hybrid = gate * pred_local + (1.0 - gate) * pred_anchor

        pred = pred_local if mode == "local" else (pred_anchor if mode == "anchor" else pred_hybrid)
        return {
            "pred": pred,
            "pred_local": pred_local,
            "pred_anchor": pred_anchor,
            "pred_hybrid": pred_hybrid,
            "delta_local": delta_local,
            "delta_anchor": delta_anchor,
            "local_direction": local_rate,
            "anchor_direction": anchor_rate,
            "hybrid_gate": gate,
        }

    def save_pretrained(self, out_dir: str | Path, *, metadata: dict[str, str] | None = None) -> Path:
        """Save model config + safetensors weights (custom splitter_tc API, not Transformers AutoModel)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        safetensors_save_file(tensors, str(out / "model.safetensors"), metadata=metadata or {"format": "pt", "library": "splitter-time-consistent"})
        return out

    @classmethod
    def from_pretrained(
        cls,
        pretrained_dir_or_repo: str | Path,
        *,
        revision: str | None = None,
        device: str | torch.device = "cpu",
        local_files_only: bool = True,
    ) -> "SplitterV3cModel":
        """Load SplitterV3cModel from a local directory or a pinned Hugging Face Hub repository."""
        p = Path(pretrained_dir_or_repo)
        if p.is_dir():
            cfg_path = p / "config.json"
            wt_path = p / "model.safetensors"
        else:
            from huggingface_hub import hf_hub_download

            cfg_path = Path(hf_hub_download(str(pretrained_dir_or_repo), "config.json", revision=revision, local_files_only=local_files_only))
            wt_path = Path(hf_hub_download(str(pretrained_dir_or_repo), "model.safetensors", revision=revision, local_files_only=local_files_only))

        cfg = SplitterV3cConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        model = cls(cfg)
        state = safetensors_load_file(str(wt_path), device=str(device))
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        return model
