# `Splitter V3c` Architecture and Tensor Dimensions

![D02 Splitter V3c Architecture](diagrams/D02_splitter_v3c_architecture.svg)

## 1. Exact Model Specification (`d_model=256`, `6,288,129` Parameters, 80-Key State Dict)

The installable module `src/splitter_tc/model.py` (`SplitterV3cModel`) implements the `Splitter V3c` architecture used in `T053`, `T056`, `T058`, `T059`, `T060`, `T061`, and `T061-B`.

### Verified Parameter Counts (Directly Measured from `SplitterV3cModel`)
- **Total parameters:** **`6,288,129`**
- **Active parameters in canonical `mode="local"`:** **`5,958,912`**
- **Inactive untrained parameters:** **`329,217`** (`anchor_direction_head.weight` `[1280, 256]` + `anchor_direction_head.bias` `[1280]` + `hybrid_gate.weight` `[1, 256]` + `hybrid_gate.bias` `[1]`)
- **Positional encoding:** Dyadic Fourier progress embedding (`16` bands) — **no RoPE** is used in `Splitter V3c`.
- **Parity scope:** Checked tensor and state-dictionary parity against `frozen_sources/stc_stage_a_t032_v3_ladder_core_v1.py` is **`0.0` `max_abs_diff`** across all **80 state-dict keys** on tested synthetic forward inputs. Checked tensor parity on tested inputs is distinct from claiming full behavioral equivalence across arbitrary environments, dtypes, or hardware stacks.

### Default Hyperparameters (`SplitterV3cConfig`)
| Parameter | Default | Description |
| --- | --- | --- |
| `latent_dim` | `1280` | Kandinsky 2.2 Prior / CLIP ViT-bigG-14 embedding dimension |
| `text_dim` | `1280` | CLIP text encoder hidden state dimension (`[B, 77, 1280]`) |
| `d_model` | `256` | Internal transformer and fusion width |
| `num_heads` | `8` | Multi-head attention heads (32 dims/head) |
| `num_trajectory_layers` | `2` | Number of `ConditionalCausalBlock` layers over capped history |
| `history_cap` | `16` | Maximum retained states in anchor-preserving history buffer |
| `dropout` | `0.0` | Default dropout rate in `SplitterV3cConfig` (disabled in `eval()` mode) |
| `fourier_features` | `16` | Dyadic Fourier bands ($2^k \cdot 2\pi$, $k=0\dots 15$) for progress encoding |
| `active_head` | `"local_direction_head"` | Canonical active mode (`mode="local"`) |

## 2. Five Input Streams and Fusion Pipeline

1. **Current State Projection (`state_proj`):** `z_cur [B, 1280]` $\to$ `Linear(1280, 256)` $\to$ `[B, 256]`.
2. **Anchor State Projection (`anchor_proj`):** `z_anchor [B, 1280]` $\to$ `Linear(1280, 256)` $\to$ `[B, 256]`.
3. **Transition Conditioning (`transition_encoder`):** 5-tuple `c5 = (h, p_dst, p_src, p_dst, |h|)` augmented with `|h|` and `sign(h)` $\to$ `[B, 7]` $\to$ `Linear(7, 128) -> GELU -> Linear(128, 256) -> LayerNorm` $\to$ `step_ctx [B, 256]`.
4. **Capped Causal History Encoder (`state_proj`, `delta_proj`, `accel_proj`, `progress_embed`, `trajectory_blocks`):**
   - Takes `H_t [B, L, 1280]` ($L \le 16$) and progress coordinates `p_H [B, L]`.
   - Computes **raw first differences** ($\Delta H_i = H_i - H_{i-1}$) and **raw second differences** ($\Delta^2 H_i = \Delta H_i - \Delta H_{i-1}$) along the discrete history axis — these are **unnormalized finite differences, NOT divided by step size $\Delta p$ or physical time** (do not interpret them as physical velocity or acceleration; the internal parameter name `accel_proj` is preserved strictly for 80-key checkpoint ABI compatibility).
   - Adds dyadic `ScalarFourierEmbedding(p_H)` and passes `[B, L, 256]` through 2 `ConditionalCausalBlock` layers (causal self-attention + FiLM modulation from `step_ctx` + residual MLP) to extract `hist_ctx [B, 256]`.
5. **Text Cross-Attention (`text_proj`, `text_cross_attn`, `text_film`):**
   - Projects `text_h [B, 77, 1280]` $\to$ `[B, 77, 256]` (masked by `text_mask [B, 77]`).
   - Queries with `cur_emb + step_ctx` via 8-head cross-attention, followed by `step_ctx`-conditioned FiLM and LayerNorm $\to$ `text_ctx [B, 256]`.

### Fusion and Output Heads
- The five 256-dim streams are concatenated to `[B, 1280]` and passed through `fusion` + residual `writer_mlp` $\to$ `writer_state [B, 256]`.
- **Active Head (`local_direction_head`):** `Linear(256, 1280)` produces rate `v_t [B, 1280]`, scaled explicitly by `h = c5[:, 0:1]` to yield `delta_local = h * v_t`.
- **Inactive Heads (dashed in `D02`):** `anchor_direction_head` (`Linear(256, 1280)`) and `hybrid_gate` (`Linear(256, 1)`) total `329,217` parameters, exist solely for `T032` state-dict compatibility, and are **unused and untrained** in all canonical `mode="local"` runs.

## 3. Weight Serialization (`safetensors`)

`SplitterV3cModel` supports standalone Hugging Face–style directory serialization without requiring `transformers` auto-class registration:

```python
from splitter_tc import SplitterV3cModel

model = SplitterV3cModel.from_pretrained("path/to/checkpoint_dir")
```

Each saved directory contains `config.json` and `model.safetensors`, verified for `0.0` FP32 state-dict roundtrip difference against the canonical `.pt` checkpoints.
