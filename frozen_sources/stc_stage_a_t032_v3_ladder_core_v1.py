#!/usr/bin/env python3
"""Stage A T032 V3 Architecture Ladder, Sampler v3, Staged Curriculum & Reusable Closed-Loop Core.

Pure additive successor (schema `stage-a-t032-v3-ladder-core-v1`) implementing DS Decision
`STC_T031_DS_CONVERGENCE_REVIEW_20261127.md` (`4775a13129c7b88984b0e9b59cf81e071416c5cdee18d9569c116312fe540367`) amendments 1-9 without touching
T030 v1 (`107526122e85363603221c140469fcd7f1766f04e42ee4106de61306ef91e067`), T028 v2.2.1 (`817e5f5eafe7388a09c51dabf6a5557be9611d676ff1120e3fcbee0260d6a428`), or public repo `pinned_splitter_v3.py`.

Strict invariants:
- Scope fixed to historical 1280-D unCLIP / Vision CLIP representation spaces.
- Zero `clearml` imports anywhere in core; zero GPU/corpus payload access at import.
- Architecture ladder (`v3a`, `v3b`, `v3b_state_only`, `v3c`) explicitly records
  `PACKAGE_EFFECT_NOT_ISOLATED_CAUSAL_COMPONENT_EFFECT` when parameter counts differ.
- Explicit head training modes (`local_only`, `anchor_only`, `local_and_anchor`, `hybrid`):
  inactive heads have `requires_grad=False`, zero weights/biases until trained, are excluded
  from AdamW parameter groups (zero WD, zero state), and never report untrained averages as
  learned predictors.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Literal, Sequence

CORE_SCHEMA = "stage-a-t032-v3-ladder-core-v1"
LADDER_EFFECT_INTERPRETATION = "PACKAGE_EFFECT_NOT_ISOLATED_CAUSAL_COMPONENT_EFFECT"
CANONICAL_TEMPORAL_SEMANTICS = "HISTORICAL_STORED_FRAME_LABELS_ORDINAL_ONLY_NO_FPS_NO_PHYSICAL_TIME"
PHYSICAL_ACCOUNTING_CAVEAT = (
    "Abrupt process termination between `optimizer.step()` and durable telemetry "
    "may leave an unobserved physical update. Do not claim unconditional exact physical accounting."
)

WIDTH = 1280
TEXT_DIM = 1280
MIN_FRAMES_REQUIRED = 16
HUBER_BETA = 0.05
SMALL_INIT_STD = 1e-4
TAU_MIN_GUARD = 1e-8
BOOTSTRAP_SEED = 17
BOOTSTRAP_SAMPLES = 2000
PRACTICAL_REL_REDUCTION_THRESHOLD = 0.05

FROZEN_C3_A = -0.08144761070496213
FROZEN_C3_B = -0.21039192925692224

HISTORICAL_T028_SUMMARY_SHA256 = "76f03f527eba6ab7927d96f34335b3e7bbb552125ade1d7a94e6824812b538c5"
HISTORICAL_T028_ARM_A_TABLE_SHA256 = "caf1b40e16a933dc8ff40342530c373c0582d5bfafd137d3d698d410ba6d61cc"

ArchVariant = Literal["v3a", "v3b", "v3b_state_only", "v3c"]
TrainingHeadMode = Literal["local_only", "anchor_only", "local_and_anchor", "hybrid"]
AnchorParamMode = Literal["anchor_direct", "hold_relative"]

ARM_KEYS = (
    "arm_v3a_delta_only",
    "arm_v3b_traj_context",
    "arm_v3c_dual_context",
)

ARM_SPECS: dict[str, dict[str, Any]] = {
    "arm_v3a_delta_only": {
        "short_id": "V3a",
        "arch_variant": "v3a",
        "d_model": 256,
        "transition_hidden_dim": 128,
        "label": "V3a (d=256): Delta-Only Current+Anchor+Step",
        "head_mode": "local_only",
        "anchor_param": "hold_relative",
        "init_std": SMALL_INIT_STD,
        "expected_total_params": 2_400_257,
        "expected_active_params_local_only": 2_071_040,
        "causal_inputs": ["anchor_latent", "current_latent", "transition"],
        "excluded_branches": ["trajectory_blocks", "delta_proj", "accel_proj", "progress_embed", "traj_film", "semantic_attn", "text_proj", "sem_film"],
    },
    "arm_v3b_traj_context": {
        "short_id": "V3b",
        "arch_variant": "v3b",
        "d_model": 256,
        "transition_hidden_dim": 128,
        "label": "V3b (d=256): Causal Trajectory Context (No Text)",
        "head_mode": "local_only",
        "anchor_param": "hold_relative",
        "init_std": SMALL_INIT_STD,
        "expected_total_params": 5_433_345,
        "expected_active_params_local_only": 5_104_128,
        "causal_inputs": ["anchor_latent", "current_latent", "history_latents", "history_progress", "history_valid_mask", "transition"],
        "excluded_branches": ["semantic_attn", "text_proj", "text_norm", "semantic_query_norm", "sem_film"],
    },
    "arm_v3c_dual_context": {
        "short_id": "V3c",
        "arch_variant": "v3c",
        "d_model": 256,
        "transition_hidden_dim": 128,
        "label": "V3c (d=256): Full Dual Trajectory+Semantic V3-S",
        "head_mode": "local_only",
        "anchor_param": "hold_relative",
        "init_std": SMALL_INIT_STD,
        "expected_total_params": 6_288_129,
        "expected_active_params_local_only": 5_958_912,
        "causal_inputs": [
            "anchor_latent",
            "current_latent",
            "history_latents",
            "history_progress",
            "history_valid_mask",
            "text_hidden_states",
            "text_valid_mask",
            "transition",
        ],
        "excluded_branches": [],
    },
}

HORIZON_ORDER = ("near", "mid", "far")
BALANCED_CELL_SPECS: list[dict[str, Any]] = [
    {"slot": "B1", "horizon": "near", "history_mode": "anchor_only", "spacing": "dense"},
    {"slot": "B2", "horizon": "near", "history_mode": "has_prev", "spacing": "dense"},
    {"slot": "B3", "horizon": "near", "history_mode": "has_prev", "spacing": "sparse"},
    {"slot": "B4", "horizon": "mid", "history_mode": "anchor_only", "spacing": "skip"},
    {"slot": "B5", "horizon": "mid", "history_mode": "has_prev", "spacing": "dense"},
    {"slot": "B6", "horizon": "mid", "history_mode": "has_prev", "spacing": "sparse"},
    {"slot": "B7", "horizon": "far", "history_mode": "anchor_only", "spacing": "skip"},
    {"slot": "B8", "horizon": "far", "history_mode": "has_prev", "spacing": "dense"},
]
LEGACY_SIX_SLOTS = ("P1", "P2", "P3", "P4", "P5", "P6")


def _prng_int(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(obj: Any) -> str:
    import json

    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return _sha256_bytes(raw)


@dataclass
class SplitterV3LadderConfig:
    arch_variant: ArchVariant = "v3c"
    latent_dim: int = WIDTH
    text_dim: int = TEXT_DIM
    d_model: int = 256
    num_heads: int = 8
    num_trajectory_layers: int = 2
    ff_mult: int = 4
    dropout: float = 0.10
    transition_hidden_dim: int = 128
    fourier_features: int = 16


def _build_torch_ladder_classes():
    import torch
    import torch.nn as nn

    class ScalarFourierEmbedding(nn.Module):
        def __init__(self, d_model: int, num_frequencies: int = 16):
            super().__init__()
            if num_frequencies < 1:
                raise ValueError("num_frequencies must be >= 1")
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
            engineered_dim = self.INPUT_DIM + 2
            self.net = nn.Sequential(
                nn.Linear(engineered_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, d_model),
            )
            self.norm = nn.LayerNorm(d_model)

        def forward(self, descriptor: torch.Tensor) -> torch.Tensor:
            if descriptor.ndim != 2 or descriptor.size(-1) != self.INPUT_DIM:
                raise ValueError(
                    f"transition descriptor must have shape [B, {self.INPUT_DIM}], got {tuple(descriptor.shape)}"
                )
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
            self.dropout = nn.Dropout(dropout)
            self.film_attn = nn.Linear(d_model, 2 * d_model)
            self.film_ffn = nn.Linear(d_model, 2 * d_model)

        @staticmethod
        def _film(x: torch.Tensor, cond: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
            gamma, beta = layer(cond).chunk(2, dim=-1)
            gamma = torch.tanh(gamma).unsqueeze(1)
            beta = beta.unsqueeze(1)
            return x * (1.0 + gamma) + beta

        def forward(
            self,
            x: torch.Tensor,
            transition: torch.Tensor,
            causal_mask: torch.Tensor,
            key_padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            qkv = self._film(self.norm1(x), transition, self.film_attn)
            attn_mask = causal_mask
            empty = None
            pad = key_padding_mask
            if key_padding_mask is not None:
                blocked = causal_mask.unsqueeze(0) | key_padding_mask[:, None, :]
                empty = blocked.logical_not().sum(dim=-1) == 0
                if empty.any():
                    heads = self.attn.num_heads
                    attn_mask = blocked[:, None, :, :].expand(-1, heads, -1, -1).contiguous()
                    b_idx, q_idx = empty.nonzero(as_tuple=True)
                    attn_mask[b_idx, :, q_idx, q_idx] = False
                    attn_mask = attn_mask.reshape(attn_mask.size(0) * heads, causal_mask.size(0), causal_mask.size(0))
                    pad = None
            attn_out, _ = self.attn(
                qkv,
                qkv,
                qkv,
                attn_mask=attn_mask,
                key_padding_mask=pad,
                need_weights=False,
            )
            if empty is not None:
                attn_out = torch.where(empty.unsqueeze(-1), torch.zeros_like(attn_out), attn_out)
            x = x + self.dropout(attn_out)
            ffn_in = self._film(self.norm2(x), transition, self.film_ffn)
            x = x + self.dropout(self.ffn(ffn_in))
            return x

    class SplitterV3Ladder(nn.Module):
        """Matched V3 architecture ladder (`v3a`, `v3b`, `v3b_state_only`, `v3c`).

        When `arch_variant == "v3c"` and `d_model == 256`, module layout and 80-key state-dict
        tensor shapes match `pinned_splitter_v3.SplitterV3` (float32 forward equivalence within
        `~2.4e-7` across addition reduction order).
        """

        def __init__(self, config: SplitterV3LadderConfig = SplitterV3LadderConfig()):
            super().__init__()
            if config.arch_variant not in ("v3a", "v3b", "v3b_state_only", "v3c"):
                raise ValueError(f"Unsupported arch_variant: {config.arch_variant!r}")
            self.config = config
            self.arch_variant = config.arch_variant
            self.uses_trajectory = config.arch_variant in ("v3b", "v3b_state_only", "v3c")
            self.uses_traj_diffs = config.arch_variant in ("v3b", "v3c")
            self.uses_semantic = config.arch_variant == "v3c"

            d = config.d_model
            ld = config.latent_dim

            # Parameter creation order matches pinned_splitter_v3.SplitterV3 for v3c RNG/state_dict parity.
            self.state_proj = nn.Linear(ld, d)
            if self.uses_traj_diffs:
                self.delta_proj = nn.Linear(ld, d)
                self.accel_proj = nn.Linear(ld, d)
            self.anchor_proj = nn.Linear(ld, d)
            if self.uses_semantic:
                self.text_proj = nn.Linear(config.text_dim, d)
            if self.uses_trajectory:
                self.progress_embed = ScalarFourierEmbedding(d, config.fourier_features)
            self.transition_encoder = TransitionEncoder(d, config.transition_hidden_dim)

            if self.uses_trajectory:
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

            if self.uses_semantic:
                self.semantic_query_norm = nn.LayerNorm(d)
                self.text_norm = nn.LayerNorm(d)
                self.semantic_attn = nn.MultiheadAttention(
                    d,
                    num_heads=config.num_heads,
                    dropout=config.dropout,
                    batch_first=True,
                )

            if self.uses_trajectory:
                self.traj_film = nn.Linear(d, 2 * d)
            if self.uses_semantic:
                self.sem_film = nn.Linear(d, 2 * d)

            fusion_mult = 3 + (1 if self.uses_trajectory else 0) + (1 if self.uses_semantic else 0)
            self.fusion = nn.Sequential(
                nn.Linear(fusion_mult * d, 2 * d),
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
            self.anchor_direction_head = nn.Linear(d, ld)
            self.hybrid_gate = nn.Linear(d, 1)

        @staticmethod
        def _to_2d_latent(x: torch.Tensor, name: str) -> torch.Tensor:
            if x.ndim == 3 and x.size(1) == 1:
                x = x[:, 0, :]
            if x.ndim != 2:
                raise ValueError(f"{name} must have shape [B,D] or [B,1,D], got {tuple(x.shape)}")
            return x

        @staticmethod
        def _causal_mask(length: int, device: torch.device) -> torch.Tensor:
            return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

        @staticmethod
        def _apply_film(x: torch.Tensor, cond: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
            gamma, beta = layer(cond).chunk(2, dim=-1)
            return x * (1.0 + torch.tanh(gamma)) + beta

        @staticmethod
        def _last_valid_token(sequence: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
            if valid_mask is None:
                return sequence[:, -1]
            if not bool(valid_mask.any(dim=1).all()):
                raise ValueError("history_valid_mask is all False")
            last = valid_mask.size(1) - 1 - valid_mask.long().flip(1).argmax(dim=1)
            return sequence[torch.arange(sequence.size(0), device=sequence.device), last]

        def build_trajectory_tokens(
            self,
            history_latents: torch.Tensor,
            history_progress: torch.Tensor,
            history_valid_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if history_latents.ndim != 3:
                raise ValueError(f"history_latents must have shape [B,L,D], got {tuple(history_latents.shape)}")
            if history_progress.ndim != 2 or history_progress.shape[:2] != history_latents.shape[:2]:
                raise ValueError("history_progress must have shape [B,L] matching history_latents")
            if history_latents.size(-1) != self.config.latent_dim:
                raise ValueError(f"history latent dim must be {self.config.latent_dim}, got {history_latents.size(-1)}")

            states = history_latents
            if history_valid_mask is not None:
                states = torch.where(history_valid_mask.bool().unsqueeze(-1), history_latents, torch.zeros_like(history_latents))

            tok = self.state_proj(states) + self.progress_embed(history_progress)
            if self.uses_traj_diffs:
                delta = torch.zeros_like(states)
                if states.size(1) > 1:
                    delta[:, 1:] = states[:, 1:] - states[:, :-1]
                    if history_valid_mask is not None:
                        keep = (history_valid_mask[:, 1:] & history_valid_mask[:, :-1]).unsqueeze(-1)
                        delta[:, 1:] = torch.where(keep, delta[:, 1:], torch.zeros_like(delta[:, 1:]))
                accel = torch.zeros_like(states)
                if states.size(1) > 2:
                    accel[:, 2:] = delta[:, 2:] - delta[:, 1:-1]
                    if history_valid_mask is not None:
                        keep = (
                            history_valid_mask[:, 2:]
                            & history_valid_mask[:, 1:-1]
                            & history_valid_mask[:, :-2]
                        ).unsqueeze(-1)
                        accel[:, 2:] = torch.where(keep, accel[:, 2:], torch.zeros_like(accel[:, 2:]))
                tok = tok + self.delta_proj(delta) + self.accel_proj(accel)
            return tok

        def encode_trajectory(
            self,
            history_latents: torch.Tensor,
            history_progress: torch.Tensor,
            transition_embedding: torch.Tensor,
            history_valid_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            x = self.build_trajectory_tokens(history_latents, history_progress, history_valid_mask)
            _, length, _ = x.shape
            causal = self._causal_mask(length, x.device)
            key_padding_mask = None
            if history_valid_mask is not None:
                if history_valid_mask.shape != history_progress.shape:
                    raise ValueError("history_valid_mask must have shape [B,L]")
                key_padding_mask = ~history_valid_mask.bool()
            for block in self.trajectory_blocks:
                x = block(
                    x,
                    transition=transition_embedding,
                    causal_mask=causal,
                    key_padding_mask=key_padding_mask,
                )
            return x

        def forward(
            self,
            *,
            anchor_latent: torch.Tensor,
            current_latent: torch.Tensor,
            transition: torch.Tensor,
            text_hidden_states: torch.Tensor | None = None,
            history_latents: torch.Tensor | None = None,
            history_progress: torch.Tensor | None = None,
            mode: Literal["local", "anchor", "hybrid"] = "local",
            anchor_param: AnchorParamMode = "anchor_direct",
            history_valid_mask: torch.Tensor | None = None,
            text_valid_mask: torch.Tensor | None = None,
            return_attention: bool = False,
        ) -> dict[str, torch.Tensor]:
            if mode not in ("local", "anchor", "hybrid"):
                raise ValueError(f"unknown mode: {mode}")
            if anchor_param not in ("anchor_direct", "hold_relative"):
                raise ValueError(f"unknown anchor_param: {anchor_param}")

            anchor = self._to_2d_latent(anchor_latent, "anchor_latent")
            current = self._to_2d_latent(current_latent, "current_latent")
            if anchor.shape != current.shape:
                raise ValueError("anchor_latent and current_latent must have the same shape")

            step = self.transition_encoder(transition)
            current_h = self.state_proj(current)
            anchor_h = self.anchor_proj(anchor)
            fusion_parts = [current_h, anchor_h]

            traj_context = None
            if self.uses_trajectory:
                if history_latents is None or history_progress is None:
                    raise ValueError(f"{self.arch_variant} requires history_latents and history_progress")
                if history_latents.size(0) != current.size(0):
                    raise ValueError("history batch size must match current_latent")
                trajectory_seq = self.encode_trajectory(
                    history_latents,
                    history_progress,
                    transition_embedding=step,
                    history_valid_mask=history_valid_mask,
                )
                traj_context = self._last_valid_token(trajectory_seq, history_valid_mask)
                traj_context = self._apply_film(traj_context, step, self.traj_film)
                fusion_parts.append(traj_context)

            semantic_context = None
            semantic_weights = None
            if self.uses_semantic:
                if text_hidden_states is None:
                    raise ValueError("v3c requires text_hidden_states")
                if text_hidden_states.ndim != 3 or text_hidden_states.size(-1) != self.config.text_dim:
                    raise ValueError(f"text_hidden_states must have shape [B,T,{self.config.text_dim}]")
                text_h = self.text_norm(self.text_proj(text_hidden_states))
                semantic_query = self.semantic_query_norm(current_h + step).unsqueeze(1)
                text_key_padding_mask = None
                if text_valid_mask is not None:
                    if text_valid_mask.shape != text_hidden_states.shape[:2]:
                        raise ValueError("text_valid_mask must have shape [B,T_text]")
                    text_key_padding_mask = ~text_valid_mask.bool()
                semantic_context, semantic_weights = self.semantic_attn(
                    semantic_query,
                    text_h,
                    text_h,
                    key_padding_mask=text_key_padding_mask,
                    need_weights=return_attention,
                    average_attn_weights=False if return_attention else True,
                )
                semantic_context = semantic_context[:, 0]
                semantic_context = self._apply_film(semantic_context, step, self.sem_film)
                if text_valid_mask is not None:
                    semantic_context = torch.where(
                        text_valid_mask.any(dim=1).unsqueeze(-1),
                        semantic_context,
                        torch.zeros_like(semantic_context),
                    )
                fusion_parts.append(semantic_context)

            fusion_parts.append(step)
            fused = self.fusion(torch.cat(fusion_parts, dim=-1))
            writer_state = fused + self.writer(self.writer_norm(fused))

            local_direction = self.local_direction_head(writer_state)
            anchor_direction = self.anchor_direction_head(writer_state)

            local_step = transition[:, 0:1]
            anchor_step = transition[:, 1:2]
            delta_local = local_step * local_direction
            pred_local = current + delta_local

            if anchor_param == "anchor_direct":
                delta_anchor = anchor_step * anchor_direction
                pred_anchor = anchor + delta_anchor
            else:
                pred_anchor = compute_hold_relative_anchor_pred(anchor, current, transition, anchor_direction)
                delta_anchor = pred_anchor - anchor

            gate = torch.sigmoid(self.hybrid_gate(writer_state))
            pred_hybrid = gate * pred_local + (1.0 - gate) * pred_anchor

            if mode == "local":
                pred = pred_local
            elif mode == "anchor":
                pred = pred_anchor
            else:
                pred = pred_hybrid

            out: dict[str, torch.Tensor] = {
                "pred": pred,
                "pred_local": pred_local,
                "pred_anchor": pred_anchor,
                "pred_hybrid": pred_hybrid,
                "delta_local": delta_local,
                "delta_anchor": delta_anchor,
                "local_direction": local_direction,
                "anchor_direction": anchor_direction,
                "hybrid_gate": gate,
                "transition_embedding": step,
                "writer_state": writer_state,
            }
            if traj_context is not None:
                out["trajectory_context"] = traj_context
            if semantic_context is not None:
                out["semantic_context"] = semantic_context
            if return_attention and semantic_weights is not None:
                out["semantic_attention_weights"] = semantic_weights
            return out

    return SplitterV3Ladder


def compute_hold_relative_anchor_pred(
    anchor_latent: Any,
    current_latent: Any,
    transition: Any,
    anchor_direction: Any,
    *,
    eps: float = 1e-6,
) -> Any:
    """Continuous, division-by-zero-free Hold-relative anchor parameterization.

    Preserves exact ``anchor_latent`` at ``anchor_step == 0``, exact ``current_latent`` when
    ``local_step == 0`` and ``current_progress > 0``, continuity as ``current_progress -> 0+``,
    and forward transition ``current_latent + local_step * anchor_direction`` when
    ``target_progress > current_progress``.
    """
    import torch

    tau_loc = transition[:, 0:1]
    tau_anc = transition[:, 1:2]
    p_cur = transition[:, 2:3]
    has_cur = p_cur > 0.0
    s_blend = torch.where(
        has_cur,
        (tau_anc / p_cur.clamp_min(float(eps))).clamp(0.0, 1.0),
        torch.zeros_like(tau_anc),
    )
    base = anchor_latent + s_blend * (current_latent - anchor_latent)
    step_eff = torch.where(
        has_cur,
        torch.where(tau_anc <= 0.0, tau_anc, s_blend * tau_loc),
        tau_anc,
    )
    return base + step_eff * anchor_direction


def build_v3_ladder_model(
    arch_variant: ArchVariant = "v3c",
    *,
    d_model: int = 256,
    transition_hidden_dim: int | None = None,
    dropout: float = 0.10,
) -> Any:
    cls = _build_torch_ladder_classes()
    ht = int(transition_hidden_dim) if transition_hidden_dim is not None else (128 if int(d_model) >= 128 else 64)
    cfg = SplitterV3LadderConfig(
        arch_variant=arch_variant,
        d_model=int(d_model),
        transition_hidden_dim=ht,
        dropout=float(dropout),
    )
    return cls(cfg)


def count_ladder_parameters(model: Any, *, head_mode: TrainingHeadMode = "local_only") -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    active_names = active_head_prefixes(head_mode)
    inactive = 0
    for name, p in model.named_parameters():
        prefix = name.split(".", 1)[0]
        if prefix in ("local_direction_head", "anchor_direction_head", "hybrid_gate") and prefix not in active_names:
            inactive += int(p.numel())
    return {
        "total_params": int(total),
        "active_params": int(total - inactive),
        "inactive_head_params": int(inactive),
    }


def active_head_prefixes(head_mode: TrainingHeadMode) -> frozenset[str]:
    if head_mode == "local_only":
        return frozenset({"local_direction_head"})
    if head_mode == "anchor_only":
        return frozenset({"anchor_direction_head"})
    if head_mode == "local_and_anchor":
        return frozenset({"local_direction_head", "anchor_direction_head"})
    if head_mode == "hybrid":
        return frozenset({"local_direction_head", "anchor_direction_head", "hybrid_gate"})
    raise ValueError(f"Unknown head_mode: {head_mode!r}")


def validate_hybrid_preconditions(*, head_mode: TrainingHeadMode, local_trained: bool, anchor_trained: bool) -> None:
    if head_mode == "hybrid" and not (local_trained and anchor_trained):
        raise ValueError(
            "head_mode='hybrid' is forbidden until both local_direction_head and anchor_direction_head are trained"
        )


def configure_active_heads(
    model: Any,
    head_mode: TrainingHeadMode,
    *,
    local_trained: bool = False,
    anchor_trained: bool = False,
) -> dict[str, bool]:
    validate_hybrid_preconditions(head_mode=head_mode, local_trained=local_trained, anchor_trained=anchor_trained)
    allowed_heads = active_head_prefixes(head_mode)
    for name, p in model.named_parameters():
        prefix = name.split(".", 1)[0]
        if prefix in ("local_direction_head", "anchor_direction_head", "hybrid_gate"):
            p.requires_grad_(prefix in allowed_heads)
        else:
            p.requires_grad_(True)
    return {
        "local_direction_head": "local_direction_head" in allowed_heads,
        "anchor_direction_head": "anchor_direction_head" in allowed_heads,
        "hybrid_gate": "hybrid_gate" in allowed_heads,
    }


def build_active_param_groups(
    model: Any,
    head_mode: TrainingHeadMode,
    *,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    local_trained: bool = False,
    anchor_trained: bool = False,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Build optimizer param groups strictly EXCLUDING inactive heads so zero WD / zero state applies."""
    configure_active_heads(model, head_mode, local_trained=local_trained, anchor_trained=anchor_trained)
    allowed_heads = active_head_prefixes(head_mode)
    active_params: list[Any] = []
    active_names: set[str] = set()
    for name, p in model.named_parameters():
        prefix = name.split(".", 1)[0]
        if prefix in ("local_direction_head", "anchor_direction_head", "hybrid_gate") and prefix not in allowed_heads:
            continue
        active_params.append(p)
        active_names.add(name)
    return [{"params": active_params, "lr": float(lr), "weight_decay": float(weight_decay)}], active_names


def apply_t032_arm_init(
    model: Any,
    *,
    arm_key: str,
    seed: int,
    head_mode: TrainingHeadMode = "local_only",
    small_init_std: float = SMALL_INIT_STD,
) -> dict[str, Any]:
    """Deterministically initialize active heads to N(0, std) and zero-freeze inactive heads."""
    import torch

    if arm_key not in ARM_SPECS and arm_key != "custom_test":
        raise ValueError(f"Unknown arm_key: {arm_key!r}")
    std_val = float(small_init_std)
    if not math.isfinite(std_val) or std_val < 0.0:
        raise ValueError(f"small_init_std must be >= 0, got {small_init_std}")

    active_heads = active_head_prefixes(head_mode)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 100003)
    with torch.no_grad():
        for head_attr in ("local_direction_head", "anchor_direction_head", "hybrid_gate"):
            head = getattr(model, head_attr)
            if head_attr in active_heads and head_attr != "hybrid_gate":
                if std_val == 0.0:
                    head.weight.zero_()
                else:
                    w_cpu = torch.empty(tuple(head.weight.shape), dtype=head.weight.dtype, device="cpu")
                    w_cpu.normal_(mean=0.0, std=std_val, generator=gen)
                    head.weight.copy_(w_cpu.to(device=head.weight.device, dtype=head.weight.dtype))
            else:
                head.weight.zero_()
            if head.bias is not None:
                head.bias.zero_()

    configure_active_heads(
        model,
        head_mode,
        local_trained=(head_mode == "hybrid"),
        anchor_trained=(head_mode == "hybrid"),
    )
    blocks = classify_ladder_param_blocks(model)
    return {
        "arm_key": arm_key,
        "arch_variant": getattr(model, "arch_variant", "unknown"),
        "head_mode": head_mode,
        "seed": int(seed),
        "init_std": std_val,
        "param_counts": count_ladder_parameters(model, head_mode=head_mode),
        "full_sha256": _params_digest_subset(blocks["all_params"], torch),
        "trunk_sha256": _params_digest_subset(blocks["trunk_all"], torch),
    }


V3_BLOCK_ORDER = (
    "input_projections",
    "transition_encoder",
    "trajectory_blocks",
    "semantic_branch",
    "fusion",
    "writer",
    "local_direction_head",
    "anchor_direction_head",
    "hybrid_gate",
)
V3_PREFIX_TO_BLOCK = {
    "state_proj": "input_projections",
    "delta_proj": "input_projections",
    "accel_proj": "input_projections",
    "anchor_proj": "input_projections",
    "progress_embed": "input_projections",
    "transition_encoder": "transition_encoder",
    "trajectory_blocks": "trajectory_blocks",
    "traj_film": "trajectory_blocks",
    "text_proj": "semantic_branch",
    "semantic_query_norm": "semantic_branch",
    "text_norm": "semantic_branch",
    "semantic_attn": "semantic_branch",
    "sem_film": "semantic_branch",
    "fusion": "fusion",
    "writer_norm": "writer",
    "writer": "writer",
    "local_direction_head": "local_direction_head",
    "anchor_direction_head": "anchor_direction_head",
    "hybrid_gate": "hybrid_gate",
}
V3_TRUNK_BLOCKS = frozenset({"input_projections", "transition_encoder", "trajectory_blocks", "semantic_branch", "fusion", "writer"})
V3_HEAD_BLOCKS = frozenset({"local_direction_head", "anchor_direction_head", "hybrid_gate"})


def classify_ladder_param_blocks(model: Any) -> dict[str, list[tuple[str, Any]]]:
    blocks: dict[str, list[tuple[str, Any]]] = {b: [] for b in V3_BLOCK_ORDER}
    for name, param in model.named_parameters():
        prefix = name.split(".", 1)[0]
        block = V3_PREFIX_TO_BLOCK.get(prefix)
        if block is None:
            raise ValueError(f"Unclassified parameter name: {name}")
        blocks[block].append((name, param))
    blocks["trunk_all"] = [item for b in V3_BLOCK_ORDER if b in V3_TRUNK_BLOCKS for item in blocks[b]]
    blocks["heads_all"] = [item for b in V3_BLOCK_ORDER if b in V3_HEAD_BLOCKS for item in blocks[b]]
    blocks["all_params"] = [item for b in V3_BLOCK_ORDER for item in blocks[b]]
    return blocks


def _params_digest_subset(named_pairs: list[tuple[str, Any]], torch_mod: Any) -> str:
    h = hashlib.sha256(b"STCA-T032-PARAMS-V1\x00")
    for name, p in named_pairs:
        h.update(name.encode("utf-8") + b"\x00")
        cpu_t = p.detach().to(device="cpu", dtype=torch_mod.float32).contiguous()
        h.update(bytes(memoryview(cpu_t.reshape(-1).numpy().view("uint8"))))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Sampler v3, Feasible Balanced Panel (B1..B8), Legacy P1..P6 & Controls
# ---------------------------------------------------------------------------


def horizon_from_ordinals(cur_ord: int, tgt_ord: int, n_frames: int) -> str:
    if n_frames < 2 or cur_ord < 0 or tgt_ord <= cur_ord or tgt_ord >= n_frames:
        raise ValueError(f"Invalid causal ordinals ({cur_ord}->{tgt_ord}) for n_frames={n_frames}")
    span = tgt_ord - cur_ord
    ratio = float(span) / float(n_frames - 1)
    if span == 1 or ratio <= 0.25:
        return "near"
    if ratio <= 0.60:
        return "mid"
    return "far"


def schedule_coords_5tuple(n_frames: int, cur_ord: int, tgt_ord: int) -> list[float]:
    denom = float(n_frames - 1)
    local_step = float(tgt_ord - cur_ord) / denom
    anchor_step = float(tgt_ord) / denom
    cur_prog = float(cur_ord) / denom
    tgt_prog = float(tgt_ord) / denom
    return [local_step, anchor_step, cur_prog, tgt_prog, abs(local_step)]


def _history_gap_stats(hist_ords: list[int]) -> tuple[bool, int]:
    if len(hist_ords) <= 1:
        return True, 0
    gaps = [b - a for a, b in zip(hist_ords[:-1], hist_ords[1:])]
    return all(g == 1 for g in gaps), max(gaps)


def _pair_spec_dict(
    *,
    id_movi: str,
    ids_frames: list[int],
    cur_ord: int,
    tgt_ord: int,
    hist_ords: list[int],
    region: str,
    spacing: str,
    pair_slot: str,
    history_mode: str,
    stage: int = 0,
) -> dict[str, Any]:
    n_frames = len(ids_frames)
    if n_frames < MIN_FRAMES_REQUIRED:
        raise ValueError(f"Video {id_movi} has n_frames={n_frames} < {MIN_FRAMES_REQUIRED}")
    if ids_frames != list(range(n_frames)):
        raise ValueError(f"Video {id_movi} has non-identity ids_frames")
    if cur_ord < 0 or tgt_ord <= cur_ord or tgt_ord >= n_frames:
        raise ValueError(f"Non-causal pair ordinals for {id_movi}: {cur_ord}->{tgt_ord}")
    if not hist_ords or hist_ords[0] != 0 or hist_ords[-1] != cur_ord or hist_ords != sorted(set(hist_ords)):
        raise ValueError(f"Invalid history_ordinals for {id_movi}: {hist_ords}")
    if tgt_ord in hist_ords or any(o > cur_ord for o in hist_ords):
        raise ValueError(f"Future ordinal leaked into history_ordinals for {id_movi}: cur={cur_ord}, hist={hist_ords}, tgt={tgt_ord}")
    if cur_ord == 0 and len(hist_ords) != 1:
        raise ValueError("cur_ord == 0 must have singleton history [0]")

    is_contig, max_gap = _history_gap_stats(hist_ords)
    coords = schedule_coords_5tuple(n_frames, cur_ord, tgt_ord)
    return {
        "id_movi": id_movi,
        "n_frames": n_frames,
        "stage": int(stage),
        "pair_slot": pair_slot,
        "region": region,
        "spacing": spacing,
        "stratum": f"{region}_{spacing}",
        "history_mode": history_mode,
        "current_ordinal": int(cur_ord),
        "target_ordinal": int(tgt_ord),
        "ord_gap": int(tgt_ord - cur_ord),
        "history_ordinals": list(hist_ords),
        "history_len": len(hist_ords),
        "is_strictly_contiguous": bool(is_contig),
        "max_history_gap": int(max_gap),
        "horizon": horizon_from_ordinals(cur_ord, tgt_ord, n_frames),
        "transition_coords": coords,
    }


def _dense_causal_prefix(cur_ord: int, max_len: int) -> list[int]:
    if cur_ord == 0:
        return [0]
    if cur_ord + 1 <= max_len:
        return list(range(0, cur_ord + 1))
    # Keep anchor 0 plus latest (max_len - 1) contiguous ending at cur_ord.
    tail = list(range(cur_ord - (max_len - 2), cur_ord + 1))
    return [0, *tail]


def build_balanced_eight_pairs(id_movi: str, ids_frames: list[int]) -> list[dict[str, Any]]:
    """Deterministic feasible `(horizon, history_mode, spacing)` suite B1..B8 (zero fake history)."""
    n_frames = len(ids_frames)
    if n_frames < MIN_FRAMES_REQUIRED:
        raise ValueError(f"Video {id_movi} has {n_frames} frames < required {MIN_FRAMES_REQUIRED}")
    last = n_frames - 1
    q1_cur = max(3, min(last // 3, round(0.25 * last)))
    mid_tgt = max(q1_cur + 2, min(last - 3, round(0.50 * last)))
    late_tgt = max(mid_tgt + 2, min(last - 1, round(0.75 * last)))
    far_cur = max(1, min(3, round(0.15 * last)))

    specs = [
        ("B1", "interior", "dense", "anchor_only", 0, 1, [0]),
        ("B2", "interior", "dense", "has_prev", mid_tgt - 1, mid_tgt, _dense_causal_prefix(mid_tgt - 1, 8)),
        ("B3", "endpoint", "sparse", "has_prev", last - 1, last, sorted({0, q1_cur, mid_tgt, last - 1})),
        ("B4", "interior", "skip", "anchor_only", 0, mid_tgt, [0]),
        ("B5", "interior", "dense", "has_prev", q1_cur, late_tgt, _dense_causal_prefix(q1_cur, 8)),
        ("B6", "endpoint", "sparse", "has_prev", mid_tgt, last, sorted({0, q1_cur, mid_tgt})),
        ("B7", "endpoint", "skip", "anchor_only", 0, last, [0]),
        ("B8", "endpoint", "dense", "has_prev", far_cur, last, list(range(0, far_cur + 1))),
    ]
    out = [
        _pair_spec_dict(
            id_movi=id_movi,
            ids_frames=ids_frames,
            pair_slot=slot,
            region=region,
            spacing=spacing,
            history_mode=hmode,
            cur_ord=cur,
            tgt_ord=tgt,
            hist_ords=hist,
        )
        for slot, region, spacing, hmode, cur, tgt, hist in specs
    ]
    # Verify near/mid/far and anchor_only/has_prev representation
    hz_set = {r["horizon"] for r in out}
    if hz_set != {"near", "mid", "far"}:
        raise ValueError(f"Balanced panel failed horizon coverage for n_frames={n_frames}: {[(r['pair_slot'], r['horizon'], r['ord_gap']) for r in out]}")
    return out


def build_legacy_six_pairs(id_movi: str, ids_frames: list[int]) -> list[dict[str, Any]]:
    """Exact T014-T030 P1..P6 panel preserved strictly for backward historical continuity."""
    n_frames = len(ids_frames)
    if n_frames < MIN_FRAMES_REQUIRED:
        raise ValueError(f"Video {id_movi} has {n_frames} frames < required {MIN_FRAMES_REQUIRED}")
    last = n_frames - 1
    mid_tgt = max(4, min(last - 3, round(0.50 * last)))
    late_tgt = max(mid_tgt + 2, min(last - 1, round(0.75 * last)))
    q1_cur = max(2, min(mid_tgt - 2, round(0.25 * last)))
    specs = [
        ("P1", "interior", "adjacent", "has_prev", mid_tgt - 1, mid_tgt, [0, (mid_tgt - 1) // 2, mid_tgt - 1]),
        ("P2", "interior", "skip", "anchor_only", 0, mid_tgt, [0]),
        ("P3", "interior", "skip", "has_prev", q1_cur, late_tgt, [0, q1_cur // 2, q1_cur]),
        ("P4", "endpoint", "adjacent", "has_prev", last - 1, last, [0, mid_tgt, last - 1]),
        ("P5", "endpoint", "skip", "anchor_only", 0, last, [0]),
        ("P6", "endpoint", "skip", "has_prev", mid_tgt, last, [0, q1_cur, mid_tgt]),
    ]
    return [
        _pair_spec_dict(
            id_movi=id_movi,
            ids_frames=ids_frames,
            pair_slot=slot,
            region=region,
            spacing=spacing,
            history_mode=hmode,
            cur_ord=cur,
            tgt_ord=tgt,
            hist_ords=hist,
        )
        for slot, region, spacing, hmode, cur, tgt, hist in specs
    ]


def _sample_sampler_v3_pair(
    id_movi: str,
    ids_frames: list[int],
    *,
    stage: int,
    step_idx: int,
    item_idx: int,
    seed: int,
) -> dict[str, Any]:
    n_frames = len(ids_frames)
    last = n_frames - 1
    tag = f"stca-t032-samplerv3:seed={seed}:stage={stage}:step={step_idx}:item={item_idx}:vid={id_movi}"
    h0 = _prng_int(f"{tag}:mode")
    h1 = _prng_int(f"{tag}:cur")
    h2 = _prng_int(f"{tag}:tgt")
    h3 = _prng_int(f"{tag}:hist")

    if stage == 1:
        # Stage 1: Short-horizon delta identifiability (ord_gap in {1, 2}, dense causal prefix L in [1..8]).
        gap = 1 + (h0 % 2)
        gap = min(gap, last)
        if h0 % 8 == 0:
            cur_ord = 0
            hmode = "anchor_only"
        else:
            max_cur = max(0, last - gap)
            cur_ord = h1 % (max_cur + 1)
            hmode = "anchor_only" if cur_ord == 0 else "has_prev"
        tgt_ord = cur_ord + gap
        hist_len = 1 if cur_ord == 0 else min(8, cur_ord + 1)
        hist_ords = _dense_causal_prefix(cur_ord, hist_len)
        region = "endpoint" if tgt_ord == last else "interior"
        spacing = "dense"
        slot = f"s1_short_g{gap}"
    elif stage == 2:
        # Stage 2: Multi-horizon & mixed dense/sparse history L in [1..16].
        hz_choice = ("near", "mid", "far")[h0 % 3]
        hist_policy = "anchor_only" if (h0 // 3) % 4 == 0 else ("dense" if (h0 // 3) % 2 == 1 else "sparse")
        if hist_policy == "anchor_only":
            cur_ord = 0
            hmode = "anchor_only"
        else:
            # Constrain cur_ord small enough for the chosen horizon to remain feasible
            if hz_choice == "far":
                max_cur = max(1, min(int(0.35 * last), last - 2))
                cur_ord = 1 + (h1 % max_cur)
            elif hz_choice == "mid":
                max_cur = max(1, last - max(3, int(0.30 * last)))
                cur_ord = 1 + (h1 % max_cur)
            else:
                cur_ord = 1 + (h1 % max(1, last - 1))
            hmode = "has_prev"

        min_mid = max(2, math.floor(0.25 * last) + 1)
        max_mid = min(last, math.floor(0.60 * last))
        min_far = max(2, math.floor(0.60 * last) + 1)

        if hz_choice == "near":
            max_span = max(1, math.floor(0.25 * last))
            lo_tgt = cur_ord + 1
            hi_tgt = min(last, cur_ord + max_span)
            tgt_ord = lo_tgt + (h2 % max(1, hi_tgt - lo_tgt + 1))
        elif hz_choice == "mid":
            lo_tgt = min(last, max(cur_ord + 1, cur_ord + min_mid))
            hi_tgt = min(last, cur_ord + max(min_mid, max_mid))
            if hi_tgt < lo_tgt:
                lo_tgt, hi_tgt = cur_ord + 1, last
            tgt_ord = lo_tgt + (h2 % max(1, hi_tgt - lo_tgt + 1))
        else:
            lo_tgt = cur_ord + min_far
            if lo_tgt > last:
                # Re-anchor cur_ord so far target stays feasible
                cur_ord = min(cur_ord, max(0, last - min_far))
                lo_tgt = cur_ord + min_far
                hmode = "anchor_only" if cur_ord == 0 else "has_prev"
            hi_tgt = last
            tgt_ord = lo_tgt + (h2 % max(1, hi_tgt - lo_tgt + 1))

        if cur_ord == 0:
            hist_ords = [0]
            spacing = "skip" if (tgt_ord - cur_ord) > 1 else "dense"
        elif hist_policy == "dense":
            target_len = min(16, max(2, 2 + (h3 % min(15, cur_ord))))
            hist_ords = _dense_causal_prefix(cur_ord, target_len)
            spacing = "dense"
        else:
            avail = list(range(1, cur_ord))
            if not avail:
                hist_ords = [0, cur_ord]
            else:
                n_mid = min(len(avail), 1 + (h3 % min(6, len(avail))))
                mids = sorted(sorted(avail, key=lambda idx: _prng_int(f"{tag}:smid:{idx}"))[:n_mid])
                hist_ords = [0, *mids, cur_ord]
            spacing = "sparse"
        region = "endpoint" if tgt_ord == last else "interior"
        slot = f"s2_{hz_choice}_{spacing}"
    else:
        raise ValueError(f"Sampler stage must be 1 or 2, got {stage}")

    return _pair_spec_dict(
        id_movi=id_movi,
        ids_frames=ids_frames,
        stage=stage,
        pair_slot=slot,
        region=region,
        spacing=spacing,
        history_mode=hmode,
        cur_ord=int(cur_ord),
        tgt_ord=int(tgt_ord),
        hist_ords=hist_ords,
    )


def build_t032_phase1a_seed_schedule(
    fit_ids: list[str],
    frames_by_id: dict[str, list[int]],
    *,
    seed: int,
    stage1_updates: int = 512,
    stage2_updates: int = 512,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Build deterministic Stage 1 + Stage 2 Sampler v3 schedule without misleading 'epoch' labels."""
    if len(set(fit_ids)) != len(fit_ids) or len(fit_ids) < batch_size:
        raise ValueError(f"Expected >= batch_size={batch_size} distinct fit_ids")
    sorted_ids = sorted(str(v) for v in fit_ids)
    total_updates = int(stage1_updates) + int(stage2_updates)
    batches: list[list[dict[str, Any]]] = []
    flat: list[dict[str, Any]] = []

    cursor = 0
    order_cycle = 0
    cur_pool: list[str] = []

    def _next_chunk() -> list[str]:
        nonlocal cursor, order_cycle, cur_pool
        chunk: list[str] = []
        while len(chunk) < batch_size:
            if cursor >= len(cur_pool):
                cur_pool = sorted(
                    sorted_ids,
                    key=lambda vid: (_prng_int(f"stca-t032-vorder:s={seed}:c={order_cycle}:vid={vid}"), int(vid) if vid.isdigit() else 0),
                )
                order_cycle += 1
                cursor = 0
            chunk.append(cur_pool[cursor])
            cursor += 1
        return chunk

    for step_idx in range(1, total_updates + 1):
        stage = 1 if step_idx <= int(stage1_updates) else 2
        chunk = _next_chunk()
        b_items: list[dict[str, Any]] = []
        for pos_in_batch, vid in enumerate(chunk):
            sp = _sample_sampler_v3_pair(
                vid,
                frames_by_id[vid],
                stage=stage,
                step_idx=step_idx,
                item_idx=pos_in_batch,
                seed=seed,
            )
            sp["step"] = int(step_idx)
            sp["batch_pos"] = int(pos_in_batch)
            b_items.append(sp)
            flat.append(sp)
        batches.append(b_items)

    return {
        "seed": int(seed),
        "stage1_updates": int(stage1_updates),
        "stage2_updates": int(stage2_updates),
        "total_updates": int(total_updates),
        "batch_size": int(batch_size),
        "batches": batches,
        "coverage": summarize_sampler_v3_coverage(flat, fit_ids=sorted_ids),
        "schedule_sha256": _sha256_json(flat),
    }


def summarize_sampler_v3_coverage(flat_specs: list[dict[str, Any]], *, fit_ids: list[str]) -> dict[str, Any]:
    """Report actual pairs, unique pairs, unique transitions, sequences, and per-video exposures."""
    def _slice_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        unique_pair_keys = {
            (r["id_movi"], int(r["current_ordinal"]), int(r["target_ordinal"]), tuple(int(x) for x in r["history_ordinals"]))
            for r in rows
        }
        unique_trans_keys = {(r["id_movi"], int(r["current_ordinal"]), int(r["target_ordinal"])) for r in rows}
        hz_counts = {h: 0 for h in HORIZON_ORDER}
        hm_counts: dict[str, int] = {}
        sp_counts: dict[str, int] = {}
        vid_counts: dict[str, int] = {vid: 0 for vid in fit_ids}
        hlens: list[int] = []
        gaps: list[int] = []
        contig_count = 0
        for r in rows:
            hz_counts[r["horizon"]] = hz_counts.get(r["horizon"], 0) + 1
            hm_counts[r["history_mode"]] = hm_counts.get(r["history_mode"], 0) + 1
            sp_counts[r["spacing"]] = sp_counts.get(r["spacing"], 0) + 1
            vid_counts[r["id_movi"]] = vid_counts.get(r["id_movi"], 0) + 1
            hlens.append(int(r["history_len"]))
            gaps.append(int(r["max_history_gap"]))
            if r.get("is_strictly_contiguous"):
                contig_count += 1
        vals = list(vid_counts.values())
        return {
            "actual_pairs_total": len(rows),
            "unique_pair_keys_count": len(unique_pair_keys),
            "unique_transition_keys_count": len(unique_trans_keys),
            "distinct_videos_touched": sum(1 for v in vals if v > 0),
            "per_video_exposures": {
                "min": min(vals) if vals else 0,
                "mean": (sum(vals) / float(len(vals))) if vals else 0.0,
                "max": max(vals) if vals else 0,
            },
            "horizon_counts": hz_counts,
            "history_mode_counts": hm_counts,
            "spacing_counts": sp_counts,
            "history_len_stats": {
                "min": min(hlens) if hlens else 0,
                "mean": (sum(hlens) / float(len(hlens))) if hlens else 0.0,
                "max": max(hlens) if hlens else 0,
            },
            "max_history_gap_max": max(gaps) if gaps else 0,
            "strictly_contiguous_frac": (contig_count / float(len(rows))) if rows else 0.0,
        }

    s1 = [r for r in flat_specs if int(r.get("stage", 0)) == 1]
    s2 = [r for r in flat_specs if int(r.get("stage", 0)) == 2]
    return {
        "temporal_semantics": CANONICAL_TEMPORAL_SEMANTICS,
        "note": "average pair exposures per video are explicit transition counts, not undefined sampler epochs",
        "stage1": _slice_stats(s1),
        "stage2": _slice_stats(s2),
        "total": _slice_stats(flat_specs),
    }


def collate_t032_batch(items: Sequence[dict[str, Any]], *, device: Any | None = None) -> dict[str, Any]:
    """Collate single-item causal dicts into padded batched model kwargs & supervision tensors."""
    import torch

    if not items:
        raise ValueError("Cannot collate empty item list")
    bsz = len(items)
    max_hist = max(int(it["frozen_cpu_kwargs"]["history_latents"].size(1)) for it in items)
    max_text = max(int(it["frozen_cpu_kwargs"]["text_hidden_states"].size(1)) for it in items)
    ld = int(items[0]["frozen_cpu_kwargs"]["anchor_latent"].size(-1))
    td = int(items[0]["frozen_cpu_kwargs"]["text_hidden_states"].size(-1))

    hist_lat = torch.zeros(bsz, max_hist, ld, dtype=torch.float32)
    hist_prog = torch.zeros(bsz, max_hist, dtype=torch.float32)
    hist_mask = torch.zeros(bsz, max_hist, dtype=torch.bool)
    text_hid = torch.zeros(bsz, max_text, td, dtype=torch.float32)
    text_mask = torch.zeros(bsz, max_text, dtype=torch.bool)

    anc_l: list[Any] = []
    cur_l: list[Any] = []
    trans_l: list[Any] = []
    tgt_dloc: list[Any] = []
    tgt_danc: list[Any] = []
    tgt_prox: list[Any] = []

    for i, it in enumerate(items):
        kw = it["frozen_cpu_kwargs"]
        sup = it["supervision"]
        lh = int(kw["history_latents"].size(1))
        lt = int(kw["text_hidden_states"].size(1))
        hist_lat[i, :lh] = kw["history_latents"][0]
        hist_prog[i, :lh] = kw["history_progress"][0]
        hist_mask[i, :lh] = kw["history_valid_mask"][0]
        text_hid[i, :lt] = kw["text_hidden_states"][0]
        text_mask[i, :lt] = kw["text_valid_mask"][0]
        anc_l.append(kw["anchor_latent"][0])
        cur_l.append(kw["current_latent"][0])
        trans_l.append(kw["transition"][0])
        tgt_dloc.append(sup["target_delta_local"][0])
        tgt_danc.append(sup["target_delta_anchor"][0])
        tgt_prox.append(sup["target_latent_proxy"][0])

    model_kwargs = {
        "anchor_latent": torch.stack(anc_l, dim=0),
        "current_latent": torch.stack(cur_l, dim=0),
        "history_latents": hist_lat,
        "history_progress": hist_prog,
        "history_valid_mask": hist_mask,
        "text_hidden_states": text_hid,
        "text_valid_mask": text_mask,
        "transition": torch.stack(trans_l, dim=0),
    }
    supervision = {
        "target_delta_local": torch.stack(tgt_dloc, dim=0),
        "target_delta_anchor": torch.stack(tgt_danc, dim=0),
        "target_latent_proxy": torch.stack(tgt_prox, dim=0),
    }
    if device is not None and getattr(device, "type", "cpu") != "cpu":
        model_kwargs = {k: v.to(device=device, non_blocking=False) for k, v in model_kwargs.items()}
        supervision = {k: v.to(device=device, non_blocking=False) for k, v in supervision.items()}
    return {"model_kwargs": model_kwargs, "supervision": supervision}


# ---------------------------------------------------------------------------
# Legal Inference-Only Controls (History Masking & Video Caption Derangement)
# ---------------------------------------------------------------------------


def apply_history_masking_control(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return cloned items collapsing causal history to `[current_latent]` only (no target access)."""
    out: list[dict[str, Any]] = []
    for it in items:
        kw = it["frozen_cpu_kwargs"]
        cur = kw["current_latent"].detach().clone()
        cur_prog = kw["transition"][:, 2:3].detach().clone()
        new_kw = {
            **kw,
            "history_latents": cur.unsqueeze(1),
            "history_progress": cur_prog,
            "history_valid_mask": kw["history_valid_mask"][:, :1].detach().clone().fill_(True),
        }
        out.append({**it, "frozen_cpu_kwargs": new_kw})
    return out


def apply_caption_shuffle_control(items: Sequence[dict[str, Any]], *, seed: int = BOOTSTRAP_SEED) -> list[dict[str, Any]]:
    """Deterministic video-level derangement of legal `text_hidden_states` & `text_valid_mask`."""
    unique_vids = sorted({str(it["pair_spec"]["id_movi"]) for it in items})
    if len(unique_vids) < 2:
        raise ValueError("Caption shuffle requires at least 2 distinct videos")
    ranked = list(sorted(unique_vids, key=lambda v: _prng_int(f"stca-t032-cap-shuf:s={seed}:vid={v}")))
    n_vids = len(unique_vids)
    for idx in range(n_vids):
        if ranked[idx] == unique_vids[idx]:
            swap_idx = (idx + 1) % n_vids
            ranked[idx], ranked[swap_idx] = ranked[swap_idx], ranked[idx]
    vid_map = {orig: ranked[idx] for idx, orig in enumerate(unique_vids)}
    for k, v in vid_map.items():
        if k == v:
            raise RuntimeError(f"Derangement check failed for {k}")

    text_by_vid: dict[str, tuple[Any, Any]] = {}
    for it in items:
        vid = str(it["pair_spec"]["id_movi"])
        if vid not in text_by_vid:
            kw = it["frozen_cpu_kwargs"]
            text_by_vid[vid] = (kw["text_hidden_states"].detach().clone(), kw["text_valid_mask"].detach().clone())

    out: list[dict[str, Any]] = []
    for it in items:
        vid = str(it["pair_spec"]["id_movi"])
        donor = vid_map[vid]
        d_txt, d_mask = text_by_vid[donor]
        new_kw = {
            **it["frozen_cpu_kwargs"],
            "text_hidden_states": d_txt.detach().clone(),
            "text_valid_mask": d_mask.detach().clone(),
        }
        out.append({**it, "frozen_cpu_kwargs": new_kw})
    return out


# ---------------------------------------------------------------------------
# Stage-Aware Curriculum Scheduler & Reusable Stage 3 Closed-Loop Interface
# ---------------------------------------------------------------------------


class CurriculumLRSchedule:
    """Deterministic stage-aware warmup + cosine schedule with exact checkpoint state_dict."""

    def __init__(
        self,
        *,
        stage1_updates: int = 512,
        stage2_updates: int = 512,
        stage1_lr: float = 1e-4,
        stage1_min_lr: float = 1e-5,
        stage1_warmup: int = 32,
        stage2_lr: float = 5e-5,
        stage2_min_lr: float = 5e-6,
        stage2_warmup: int = 64,
        stage3_updates: int = 0,
        stage3_lr: float = 3e-5,
        stage3_min_lr: float = 3e-6,
        stage3_warmup: int = 48,
    ) -> None:
        self.stage1_updates = int(stage1_updates)
        self.stage2_updates = int(stage2_updates)
        self.stage3_updates = int(stage3_updates)
        self.stage1_lr = float(stage1_lr)
        self.stage1_min_lr = float(stage1_min_lr)
        self.stage1_warmup = int(stage1_warmup)
        self.stage2_lr = float(stage2_lr)
        self.stage2_min_lr = float(stage2_min_lr)
        self.stage2_warmup = int(stage2_warmup)
        self.stage3_lr = float(stage3_lr)
        self.stage3_min_lr = float(stage3_min_lr)
        self.stage3_warmup = int(stage3_warmup)
        self.current_stage = 1
        self.last_step = 0
        self.stage_transitions_executed: list[dict[str, Any]] = []

    def stage_for_step(self, step_idx: int) -> int:
        if step_idx <= self.stage1_updates:
            return 1
        if step_idx <= self.stage1_updates + self.stage2_updates:
            return 2
        return 3

    def lr_for_step(self, step_idx: int) -> float:
        st = self.stage_for_step(int(step_idx))
        if st == 1:
            local_step = int(step_idx)
            total, hi, lo, wu = self.stage1_updates, self.stage1_lr, self.stage1_min_lr, self.stage1_warmup
        elif st == 2:
            local_step = int(step_idx) - self.stage1_updates
            total, hi, lo, wu = self.stage2_updates, self.stage2_lr, self.stage2_min_lr, self.stage2_warmup
        else:
            local_step = int(step_idx) - self.stage1_updates - self.stage2_updates
            total, hi, lo, wu = max(1, self.stage3_updates), self.stage3_lr, self.stage3_min_lr, self.stage3_warmup

        if wu > 0 and local_step <= wu:
            return hi * (float(local_step) / float(wu))
        decay_span = max(1, total - wu)
        progress = min(1.0, max(0.0, float(local_step - wu) / float(decay_span)))
        return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * progress))

    def apply_lr(self, opt: Any, step_idx: int) -> float:
        lr_val = self.lr_for_step(int(step_idx))
        for grp in opt.param_groups:
            grp["lr"] = float(lr_val)
        self.current_stage = self.stage_for_step(int(step_idx))
        self.last_step = int(step_idx)
        return lr_val

    def state_dict(self) -> dict[str, Any]:
        return {
            "stage1_updates": self.stage1_updates,
            "stage2_updates": self.stage2_updates,
            "stage3_updates": self.stage3_updates,
            "stage1_lr": self.stage1_lr,
            "stage1_min_lr": self.stage1_min_lr,
            "stage1_warmup": self.stage1_warmup,
            "stage2_lr": self.stage2_lr,
            "stage2_min_lr": self.stage2_min_lr,
            "stage2_warmup": self.stage2_warmup,
            "stage3_lr": self.stage3_lr,
            "stage3_min_lr": self.stage3_min_lr,
            "stage3_warmup": self.stage3_warmup,
            "current_stage": int(self.current_stage),
            "last_step": int(self.last_step),
            "stage_transitions_executed": list(self.stage_transitions_executed),
        }

    def load_state_dict(self, doc: dict[str, Any]) -> None:
        self.current_stage = int(doc["current_stage"])
        self.last_step = int(doc["last_step"])
        self.stage_transitions_executed = list(doc.get("stage_transitions_executed", []))


def execute_stage_transition(
    opt: Any,
    lr_schedule: CurriculumLRSchedule,
    *,
    from_stage: int,
    to_stage: int,
    step_at_boundary: int,
) -> dict[str, Any]:
    """Explicit stage transition clearing AdamW moments ONLY at declared stage boundaries."""
    if int(to_stage) != int(from_stage) + 1:
        raise ValueError(f"Invalid stage transition {from_stage} -> {to_stage}")
    cleared_states = len(opt.state)
    opt.state.clear()
    lr_schedule.current_stage = int(to_stage)
    next_lr = lr_schedule.lr_for_step(int(step_at_boundary) + 1)
    for grp in opt.param_groups:
        grp["lr"] = float(next_lr)
    rec = {
        "from_stage": int(from_stage),
        "to_stage": int(to_stage),
        "step_at_boundary": int(step_at_boundary),
        "optimizer_states_cleared": int(cleared_states),
        "next_step_lr": float(next_lr),
    }
    lr_schedule.stage_transitions_executed.append(rec)
    return rec


def smooth_l1_per_sample_beta(pred: Any, target: Any, beta: float = HUBER_BETA) -> Any:
    import torch.nn.functional as F

    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError("pred and target must be 2D tensors [B, D]")
    return F.smooth_l1_loss(pred, target, reduction="none", beta=float(beta)).mean(dim=-1)


def run_closed_loop_rollout_step(
    model: Any,
    *,
    anchor_latent: Any,
    text_hidden_states: Any,
    text_valid_mask: Any,
    target_proxies: Sequence[Any],
    transitions: Sequence[Any],
    progress_seq: Any,
    closed_loop_mode: Literal["detached", "bptt"] = "detached",
    head_mode: TrainingHeadMode = "local_only",
    replay_unit: Literal["update_level_50_50", "transition_level_50_50"] = "update_level_50_50",
    beta: float = HUBER_BETA,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Reusable Stage 3 closed-loop rollout engine with corrective targets and single integration.

    Supports both:
    - ``detached``: feeds ``z_hat_cur = prev.detach()``, supervises ``SmoothL1(delta_local, z_proxy_tgt - z_hat_cur)``
      in ``local_only`` mode (or ``pred_hybrid - z_hat_cur`` in ``hybrid`` mode)
      (value-equivalent on endpoint, zero gradient backprop through prior history steps).
    - ``bptt``: feeds differentiable ``z_hat_cur = prev``, supervises single-integrated endpoint
      ``SmoothL1(z_hat_cur + delta_local, z_proxy_tgt)`` (backpropagates through prior generated states).
    """
    import torch

    if closed_loop_mode not in ("detached", "bptt"):
        raise ValueError(f"Invalid closed_loop_mode: {closed_loop_mode!r}")
    if head_mode not in ("local_only", "hybrid"):
        raise ValueError(f"Closed-loop carrier requires local_only or trained hybrid, got {head_mode!r}")
    k_steps = len(target_proxies)
    if k_steps < 1 or len(transitions) != k_steps:
        raise ValueError("target_proxies and transitions lengths must match and be >= 1")

    model_mode: Literal["local", "hybrid"] = "local" if head_mode == "local_only" else "hybrid"
    current = anchor_latent
    history_list = [anchor_latent]
    step_losses: list[Any] = []
    states_trace: list[Any] = [anchor_latent.detach()]
    drift_ratios: list[float] = []
    nonzero_denom_count = 0

    for step_k in range(k_steps):
        hist_tensor = torch.stack(history_list, dim=1)
        hist_prog = progress_seq[:, : step_k + 1]
        hist_mask = torch.ones(hist_tensor.shape[:2], dtype=torch.bool, device=hist_tensor.device)
        out = model(
            anchor_latent=anchor_latent,
            current_latent=current,
            history_latents=hist_tensor,
            history_progress=hist_prog,
            history_valid_mask=hist_mask,
            text_hidden_states=text_hidden_states,
            text_valid_mask=text_valid_mask,
            transition=transitions[step_k],
            mode=model_mode,
        )
        tgt_proxy = target_proxies[step_k]
        if closed_loop_mode == "detached":
            corrective_tgt = tgt_proxy - current.detach()
            detached_pred_delta = out["delta_local"] if model_mode == "local" else (out["pred_hybrid"] - current.detach())
            loss_k = smooth_l1_per_sample_beta(detached_pred_delta, corrective_tgt, beta=beta).mean()
        else:
            # Differentiable single integration endpoint loss for truncated BPTT
            integrated_pred = current + out["delta_local"] if model_mode == "local" else out["pred_hybrid"]
            loss_k = smooth_l1_per_sample_beta(integrated_pred, tgt_proxy, beta=beta).mean()

        step_losses.append(loss_k)
        next_state = out["pred"]
        states_trace.append(next_state.detach())
        num = torch.linalg.vector_norm((next_state - anchor_latent).detach(), dim=-1)
        den = torch.linalg.vector_norm((tgt_proxy - anchor_latent).detach(), dim=-1)
        valid_den = den > float(eps)
        nonzero_denom_count += int(valid_den.sum().item())
        if bool(valid_den.any().item()):
            drift_ratios.append(float((num[valid_den] / den[valid_den]).mean().item()))
        current = next_state.detach() if closed_loop_mode == "detached" else next_state
        history_list.append(current)

    total_loss = torch.stack(step_losses).mean()
    return {
        "total_loss": total_loss,
        "step_losses": [float(x.detach().item()) for x in step_losses],
        "states_trace": states_trace,
        "closed_loop_mode": closed_loop_mode,
        "replay_unit": replay_unit,
        "rollout_steps": int(k_steps),
        "k_step_exposures": int(k_steps * anchor_latent.size(0)),
        "gradient_aggregation": "mean_over_K_rollout_steps_mean_over_batch",
        "drift_nonzero_denom_count": int(nonzero_denom_count),
        "drift_total_pairs": int(k_steps * anchor_latent.size(0)),
        "mean_drift_ratio_defined": (sum(drift_ratios) / float(len(drift_ratios))) if drift_ratios else None,
    }


def matched_stage2_continuation_schedule(
    lr_schedule: CurriculumLRSchedule,
    *,
    extra_updates: int,
    lr: float = 3e-5,
) -> CurriculumLRSchedule:
    """Create matched Stage 2 continuation comparator schedule with identical extra updates & LR."""
    return CurriculumLRSchedule(
        stage1_updates=lr_schedule.stage1_updates,
        stage2_updates=lr_schedule.stage2_updates,
        stage3_updates=int(extra_updates),
        stage1_lr=lr_schedule.stage1_lr,
        stage1_min_lr=lr_schedule.stage1_min_lr,
        stage1_warmup=lr_schedule.stage1_warmup,
        stage2_lr=lr_schedule.stage2_lr,
        stage2_min_lr=lr_schedule.stage2_min_lr,
        stage2_warmup=lr_schedule.stage2_warmup,
        stage3_lr=float(lr),
        stage3_min_lr=float(lr) * 0.1,
        stage3_warmup=min(48, max(1, int(extra_updates) // 4)),
    )


# ---------------------------------------------------------------------------
# Frozen C3 Baseline, Canonical Bootstrap, Metric Separation & VRAM Budget
# ---------------------------------------------------------------------------


def compute_frozen_c3_delta(
    current_latent: Any,
    prev_latent: Any | None,
    *,
    cur_ord: int,
    prev_ord: int | None,
    tgt_ord: int,
) -> Any:
    import torch

    if int(tgt_ord) <= int(cur_ord):
        raise ValueError(f"Non-causal C3 target tgt_ord={tgt_ord} <= cur_ord={cur_ord}")
    if int(cur_ord) == 0:
        return torch.zeros_like(current_latent)
    if prev_latent is None or prev_ord is None or int(prev_ord) >= int(cur_ord):
        raise ValueError("Missing/invalid prev_latent for C3 when cur_ord > 0")
    dt_fut = float(int(tgt_ord) - int(cur_ord))
    dt_hist = float(int(cur_ord) - int(prev_ord))
    base_step = current_latent - prev_latent
    return (FROZEN_C3_A + FROZEN_C3_B * (dt_fut / dt_hist)) * base_step


def canonical_paired_video_bootstrap(
    per_video_a: dict[str, float],
    per_video_b: dict[str, float],
    video_ids: Sequence[str],
    *,
    seed: int = BOOTSTRAP_SEED,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Canonical sorted-ID `numpy.random.default_rng(17)` paired bootstrap (Amendment 1 & T030 Errata)."""
    import numpy as np

    sorted_vids = sorted(str(v) for v in video_ids)
    n = len(sorted_vids)
    if n == 0:
        raise ValueError("Cannot bootstrap empty video list")
    diffs = np.asarray([float(per_video_a[v]) - float(per_video_b[v]) for v in sorted_vids], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    boot_idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diffs[boot_idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5], method="linear")
    return {
        "n_videos": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "rng_spec": "numpy.random.default_rng(17)_sorted_str_id_movi_linear_percentile",
        "point_estimate": float(diffs.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "frac_negative": float(np.mean(boot_means < 0.0)),
        "n_videos_a_better_than_b": int(np.sum(diffs < 0.0)),
    }


def compute_eval_baselines_local_only(
    items: Sequence[dict[str, Any]],
    *,
    torch_mod: Any,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute Hold (`delta=0`) and Frozen C3 (`local_only`) Smooth L1 macro directly on `items`."""
    import torch.nn.functional as F

    hold_by_v: dict[str, list[float]] = {}
    c3_by_v: dict[str, list[float]] = {}
    by_cell_hold: dict[str, list[float]] = {}
    by_cell_c3: dict[str, list[float]] = {}
    by_hz_hold: dict[str, list[float]] = {h: [] for h in HORIZON_ORDER}
    by_hz_c3: dict[str, list[float]] = {h: [] for h in HORIZON_ORDER}

    for it in items:
        sp = it["pair_spec"]
        vid = str(sp["id_movi"])
        hz = str(sp["horizon"])
        cell = f"{hz}:{sp['history_mode']}:{sp['spacing']}"
        kw = it["frozen_cpu_kwargs"]
        t_loc = it["supervision"]["target_delta_local"]
        zero_p = torch_mod.zeros_like(t_loc)
        prev = kw["history_latents"][:, -2, :] if int(sp["current_ordinal"]) > 0 else None
        prev_ord = int(sp["history_ordinals"][-2]) if int(sp["current_ordinal"]) > 0 else None
        c3_p = compute_frozen_c3_delta(
            kw["current_latent"],
            prev,
            cur_ord=int(sp["current_ordinal"]),
            prev_ord=prev_ord,
            tgt_ord=int(sp["target_ordinal"]),
        )
        h_loss = float(F.smooth_l1_loss(zero_p, t_loc, reduction="mean", beta=HUBER_BETA).item())
        c_loss = float(F.smooth_l1_loss(c3_p, t_loc, reduction="mean", beta=HUBER_BETA).item())
        hold_by_v.setdefault(vid, []).append(h_loss)
        c3_by_v.setdefault(vid, []).append(c_loss)
        by_cell_hold.setdefault(cell, []).append(h_loss)
        by_cell_c3.setdefault(cell, []).append(c_loss)
        by_hz_hold[hz].append(h_loss)
        by_hz_c3[hz].append(c_loss)

    hold_pv = {v: sum(xs) / float(len(xs)) for v, xs in sorted(hold_by_v.items())}
    c3_pv = {v: sum(xs) / float(len(xs)) for v, xs in sorted(c3_by_v.items())}
    hold_macro = sum(hold_pv.values()) / float(len(hold_pv))
    c3_macro = sum(c3_pv.values()) / float(len(c3_pv))
    return {
        "static_hold_local_macro": hold_macro,
        "frozen_c3_local_macro": c3_macro,
        "practical_gate_095_hold_local": (1.0 - PRACTICAL_REL_REDUCTION_THRESHOLD) * hold_macro,
        "hold_per_video": hold_pv,
        "c3_per_video": c3_pv,
        "hold_by_horizon": {h: (sum(v) / float(len(v)) if v else None) for h, v in by_hz_hold.items()},
        "c3_by_horizon": {h: (sum(v) / float(len(v)) if v else None) for h, v in by_hz_c3.items()},
        "cell_support": {k: len(v) for k, v in sorted(by_cell_hold.items())},
        "hold_by_cell": {k: sum(v) / float(len(v)) for k, v in sorted(by_cell_hold.items())},
        "c3_by_cell": {k: sum(v) / float(len(v)) for k, v in sorted(by_cell_c3.items())},
    }


def score_t032_eval_suite(
    model: Any,
    balanced_items: Sequence[dict[str, Any]],
    legacy_items: Sequence[dict[str, Any]],
    *,
    head_mode: TrainingHeadMode = "local_only",
    anchor_param: AnchorParamMode = "hold_relative",
    local_trained: bool = True,
    anchor_trained: bool = False,
    device: Any | None = None,
    torch_mod: Any,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Score both `balanced_eval_v1` and `legacy_p1_p6` with strict metric separation."""
    import torch.nn.functional as F

    def _eval_set(items_seq: Sequence[dict[str, Any]]) -> dict[str, Any]:
        loc_pv: dict[str, list[float]] = {}
        anc_pv: dict[str, list[float]] = {}
        cos_pv: dict[str, list[float]] = {}
        r_pv: dict[str, list[float]] = {}
        by_hz_loc: dict[str, list[float]] = {h: [] for h in HORIZON_ORDER}
        by_cell_loc: dict[str, list[float]] = {}
        by_slot_loc: dict[str, list[float]] = {}
        zero_tgt_cnt = 0
        zero_pred_cnt = 0

        was_training = bool(model.training)
        model.eval()
        try:
            with torch_mod.no_grad():
                for it in items_seq:
                    sp = it["pair_spec"]
                    vid = str(sp["id_movi"])
                    hz = str(sp["horizon"])
                    slot = str(sp["pair_slot"])
                    cell = f"{hz}:{sp['history_mode']}:{sp['spacing']}"
                    col = collate_t032_batch([it], device=device)
                    kw = col["model_kwargs"]
                    sup = col["supervision"]
                    out = model(**kw, mode="local", anchor_param=anchor_param)
                    sl1_loc = float(
                        F.smooth_l1_loss(out["delta_local"], sup["target_delta_local"], reduction="mean", beta=HUBER_BETA).item()
                    )
                    sl1_anc = float(
                        F.smooth_l1_loss(out["delta_anchor"], sup["target_delta_anchor"], reduction="mean", beta=HUBER_BETA).item()
                    )
                    tnorm = float(torch_mod.linalg.vector_norm(sup["target_delta_local"], dim=-1).item())
                    pnorm = float(torch_mod.linalg.vector_norm(out["delta_local"], dim=-1).item())
                    if tnorm <= eps:
                        zero_tgt_cnt += 1
                    if pnorm <= eps:
                        zero_pred_cnt += 1
                    if tnorm > eps and pnorm > eps:
                        c_val = float(F.cosine_similarity(out["delta_local"], sup["target_delta_local"], dim=-1, eps=eps).item())
                        cos_pv.setdefault(vid, []).append(c_val)
                    if tnorm > eps:
                        r_pv.setdefault(vid, []).append(pnorm / tnorm)

                    loc_pv.setdefault(vid, []).append(sl1_loc)
                    anc_pv.setdefault(vid, []).append(sl1_anc)
                    by_hz_loc[hz].append(sl1_loc)
                    by_cell_loc.setdefault(cell, []).append(sl1_loc)
                    by_slot_loc.setdefault(slot, []).append(sl1_loc)
        finally:
            model.train(was_training)

        base = compute_eval_baselines_local_only(items_seq, torch_mod=torch_mod, eps=eps)
        loc_map = {v: sum(xs) / float(len(xs)) for v, xs in sorted(loc_pv.items())}
        anc_map = {v: sum(xs) / float(len(xs)) for v, xs in sorted(anc_pv.items())}
        loc_macro = sum(loc_map.values()) / float(len(loc_map))
        anc_macro = sum(anc_map.values()) / float(len(anc_map))
        vids_sorted = sorted(loc_map.keys())
        vs_hold = canonical_paired_video_bootstrap(loc_map, base["hold_per_video"], vids_sorted)
        vs_c3 = canonical_paired_video_bootstrap(loc_map, base["c3_per_video"], vids_sorted)
        all_cos = [x for xs in cos_pv.values() for x in xs]
        all_r = [x for xs in r_pv.values() for x in xs]
        return {
            "local_sl1_macro": loc_macro,
            "local_sl1_per_video": loc_map,
            "local_by_horizon": {h: (sum(v) / float(len(v)) if v else None) for h, v in by_hz_loc.items()},
            "local_by_cell": {k: sum(v) / float(len(v)) for k, v in sorted(by_cell_loc.items())},
            "local_by_slot": {k: sum(v) / float(len(v)) for k, v in sorted(by_slot_loc.items())},
            "valid_local_cosine_mean": (sum(all_cos) / float(len(all_cos))) if all_cos else None,
            "valid_local_norm_ratio_mean": (sum(all_r) / float(len(all_r))) if all_r else None,
            "zero_target_count": zero_tgt_cnt,
            "zero_pred_count": zero_pred_cnt,
            "baselines": {
                "static_hold_local_macro": base["static_hold_local_macro"],
                "frozen_c3_local_macro": base["frozen_c3_local_macro"],
                "practical_gate_095_hold_local": base["practical_gate_095_hold_local"],
                "hold_by_horizon": base["hold_by_horizon"],
                "c3_by_horizon": base["c3_by_horizon"],
                "cell_support": base["cell_support"],
            },
            "vs_hold_local_ci95": vs_hold,
            "vs_c3_local_ci95": vs_c3,
            "untrained_anchor_sl1_diag": anc_macro if not anchor_trained else None,
            "anchor_sl1_macro": anc_macro if anchor_trained else None,
            "anchor_status": "TRAINED" if anchor_trained else "UNTRAINED_DIAGNOSTIC_ONLY",
            "legacy_macro_05_local_anchor": (0.5 * (loc_macro + anc_macro)) if (local_trained and anchor_trained) else None,
            "legacy_macro_05_status": (
                "COMPUTED_BOTH_HEADS_TRAINED" if (local_trained and anchor_trained) else "not_applicable_anchor_untrained"
            ),
        }

    return {
        "head_mode": head_mode,
        "local_trained": bool(local_trained),
        "anchor_trained": bool(anchor_trained),
        "primary_balanced_eval_v1": _eval_set(balanced_items),
        "legacy_p1_p6_panel": _eval_set(legacy_items),
    }


def compute_analytical_t032_vram_budget_mib(
    *,
    d_model: int = 256,
    batch_size: int = 16,
    max_hist_len: int = 16,
    max_text_len: int = 77,
) -> dict[str, Any]:
    # Worst-case V3c d=256 FP32 weights + AdamW states + gradients (~16 bytes/param) + batched activations
    params_v3c = 6_288_129
    state_mib = (params_v3c * 16.0) / (1024.0 * 1024.0)
    # Activations: [B, L, d] + [B, 8, L, L] + FFN [B, L, 4*d] + text [B, T, d]
    act_elems = (
        batch_size * max_hist_len * d_model * 16
        + batch_size * 8 * max_hist_len * max_hist_len * 4
        + batch_size * max_text_len * d_model * 4
        + batch_size * 1280 * 8
    )
    act_mib = (act_elems * 4.0) / (1024.0 * 1024.0)
    cuda_context_mib = 180.0
    total_mib = state_mib + act_mib + cuda_context_mib
    return {
        "d_model": int(d_model),
        "batch_size": int(batch_size),
        "max_hist_len": int(max_hist_len),
        "params_and_adamw_mib": round(state_mib, 2),
        "activations_est_mib": round(act_mib, 2),
        "cuda_context_est_mib": round(cuda_context_mib, 2),
        "analytical_peak_vram_est_mib": round(total_mib, 2),
        "task_peak_vram_budget_mib": 1536,
        "within_budget": bool(total_mib < 1536.0),
    }


# ---------------------------------------------------------------------------
# Minimal Block Gradient / Update Telemetry
# ---------------------------------------------------------------------------


class V3T032Telemetry:
    @staticmethod
    def snapshot_params_pre_step(model: Any) -> dict[str, Any]:
        return {name: p.detach().cpu().clone() for name, p in model.named_parameters()}

    @staticmethod
    def capture_param_grad_presence(model: Any) -> dict[str, bool]:
        return {name: (p.grad is not None) for name, p in model.named_parameters()}

    @staticmethod
    def capture_grad_stats_by_block(model: Any) -> dict[str, dict[str, Any]]:
        import torch

        blocks = classify_ladder_param_blocks(model)
        stats: dict[str, dict[str, Any]] = {}
        for bname, pairs in blocks.items():
            sq = 0.0
            numel = 0
            none_numel = 0
            for _, p in pairs:
                numel += int(p.numel())
                if p.grad is None:
                    none_numel += int(p.numel())
                else:
                    g64 = p.grad.detach().to(device="cpu", dtype=torch.float64)
                    sq += float(torch.sum(g64 * g64).item())
            stats[bname] = {
                "numel": numel,
                "grad_none_numel": none_numel,
                "grad_l2": math.sqrt(sq),
                "grad_rms": math.sqrt(sq / float(max(1, numel))) if numel > 0 else 0.0,
            }
        return stats

    @classmethod
    def record_step_telemetry(
        cls,
        model: Any,
        opt: Any,
        *,
        pre_params: dict[str, Any],
        pre_step_grad_present: dict[str, bool],
        pre_clip_blocks: dict[str, Any],
        post_clip_blocks: dict[str, Any],
        pre_clip_norm: float,
        post_clip_norm: float,
        max_clip: float,
        step_idx: int,
        stage: int,
        lr: float,
        loss_huber: float,
    ) -> dict[str, Any]:
        import torch

        blocks = classify_ladder_param_blocks(model)
        param_to_grp: dict[int, dict[str, Any]] = {}
        for grp in opt.param_groups:
            for p in grp["params"]:
                param_to_grp[id(p)] = grp

        block_records: dict[str, Any] = {}
        for bname, pairs in blocks.items():
            dp_tot_sq = 0.0
            dp_wd_sq = 0.0
            numel = 0
            wd_applied_numel = 0
            for name, p in pairs:
                pb = pre_params[name].to(device="cpu", dtype=torch.float64)
                pa = p.detach().to(device="cpu", dtype=torch.float64)
                dp_tot = pa - pb
                grp = param_to_grp.get(id(p))
                if grp is not None and pre_step_grad_present.get(name, False):
                    dp_wd = -float(grp["lr"]) * float(grp["weight_decay"]) * pb
                    wd_applied_numel += int(pb.numel())
                else:
                    dp_wd = torch.zeros_like(pb)
                numel += int(pb.numel())
                dp_tot_sq += float(torch.sum(dp_tot * dp_tot).item())
                dp_wd_sq += float(torch.sum(dp_wd * dp_wd).item())
            block_records[bname] = {
                "numel": numel,
                "wd_applied_numel": wd_applied_numel,
                "pre_clip": pre_clip_blocks[bname],
                "post_clip": post_clip_blocks[bname],
                "actual_update_rms": math.sqrt(dp_tot_sq / float(max(1, numel))) if numel > 0 else 0.0,
                "wd_update_rms": math.sqrt(dp_wd_sq / float(max(1, numel))) if numel > 0 else 0.0,
                "in_optimizer": all(id(p) in param_to_grp for _, p in pairs) if pairs else False,
            }
        return {
            "step": int(step_idx),
            "stage": int(stage),
            "lr": float(lr),
            "loss_delta_huber": float(loss_huber),
            "pre_clip_grad_norm": float(pre_clip_norm),
            "post_clip_grad_norm": float(post_clip_norm),
            "clip_triggered": bool(pre_clip_norm > float(max_clip)),
            "blocks": block_records,
        }
