# `Splitter V3c` Architecture and Tensor Dimensions

![D02 Splitter V3c Architecture](diagrams/D02_splitter_v3c_architecture.png)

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
   - Adds dyadic `ScalarFourierEmbedding(p_H)` and passes `[B, L, 256]` through 2 stacked `ConditionalCausalBlock` layers (`norm1 -> film_attn(step) -> 8-head causal MHA` with triangular causal mask and `key_padding_mask` `-> residual -> norm2 -> film_ffn(step) -> FFN -> residual`), extracts the last valid token (`_last_valid_token`), and applies `traj_film(step)` $\to$ `traj_ctx [B, 256]`.
5. **Text Cross-Attention (`text_proj`, `text_norm`, `semantic_query_norm`, `semantic_attn`, `sem_film`):**
   - Projects `text_h [B, 77, 1280]` $\to$ `text_proj` $\to$ `text_norm` (`[B, 77, 256]`, applied **before** attention as `K, V`; masked by `text_valid_mask [B, 77]`).
   - Queries with `Q = semantic_query_norm(current_h + step)` (`[B, 1, 256]`) via 8-head `semantic_attn`, followed by `sem_film(step)` $\to$ `sem_ctx [B, 256]` (**no** separate post-cross-attention LayerNorm exists in source; an all-invalid `text_valid_mask` zeroes `sem_ctx` via `torch.where`).

### Fusion and Output Heads
- The five 256-dim streams (`current_h`, `anchor_h`, `traj_ctx`, `sem_ctx`, `step`) are concatenated to `[B, 1280]` and passed through `fusion` (`1280 -> 512 -> GELU -> Dropout -> 256 -> LayerNorm`) + Pre-LN residual `writer` (`fused + writer(writer_norm(fused))`) $\to$ `writer_state [B, 256]`.
- **Active Head (`local_direction_head`):** `Linear(256, 1280)` produces an **unconstrained linear local rate** `r_t [B, 1280]` (with respect to normalized progress $p \in [0, 1]$, **not** unit-normalized), scaled explicitly by `h = c5[:, 0:1]` to yield `delta_local = h * r_t`, followed by a separate state update `pred_local = current + delta_local`.
- **Inactive Heads (dashed in `D02`):** `anchor_direction_head` (`Linear(256, 1280)`) and `hybrid_gate` (`Linear(256, 1)`) total `329,217` parameters, exist solely for `T032` 80-key state-dict compatibility, may be evaluated inside `forward()`, and are **unused and untrained** for loss and prediction in all canonical `mode="local"` runs.

## 3. Weight Serialization (`safetensors`)

`SplitterV3cModel` supports standalone Hugging Face–style directory serialization without requiring `transformers` auto-class registration:

```python
from splitter_tc import SplitterV3cModel

model = SplitterV3cModel.from_pretrained("path/to/checkpoint_dir")
```

Each saved directory contains `config.json` and `model.safetensors`, verified for `0.0` FP32 state-dict roundtrip difference against the canonical `.pt` checkpoints.
