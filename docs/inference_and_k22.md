# Inference Pipeline, Closed-Loop Rollout, and Kandinsky 2.2 Integration

![D04 Standard vs Modified K22 Pipeline](diagrams/D04_standard_vs_modified_k22_pipeline.svg)

## 1. Four-Stage Operator Field Learning (OFL) Inference Pipeline

Unlike standard Kandinsky 2.2 text-to-image generation (which maps a prompt to a single Prior embedding $z_0$ and decodes one image), the **Operator Field Learning (OFL)** pipeline uses a temporal latent operator operating in frozen latent space to separate latent evolution from image decoding:

1. **One-Time K22 Prior Anchor:** Run the frozen Kandinsky 2.2 Prior (`kandinsky-community/kandinsky-2-2-prior` @ pinned revision **`9fc51ad5732afc5d031724219d22e6c42179c5a8`**) **once** per prompt (`25` steps, `seed=8599`, `guidance_scale=4.0`) to produce $z_0 \in \mathbb{R}^{1280}$ and extract CLIP text hidden states $T \in \mathbb{R}^{77 \times 1280}$.
2. **Closed-Loop Recurrent `Splitter V3c` Rollout (CPU or GPU, 0 K22 Calls):** Integrate $N=30$ steps over $p_k = k/30$:
   $$z_{k+1} = z_k + \alpha \cdot \Delta_k, \quad k = 0, \dots, 29$$
   producing 31 latent states $z_0, \dots, z_{30} \in \mathbb{R}^{31 \times 1280}$.
3. **Frozen Per-Frame K22 Decoder:** Decode each latent $z_k$ independently through the frozen Kandinsky 2.2 Decoder (`kandinsky-community/kandinsky-2-2-decoder` @ pinned revision **`9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`**, `768x768`, `FP16`, `50` steps, `guidance_scale=4.0`) using **identical** `seed=8599`, identical `init_latents`, and identical `negative_image_embeds` across all frames of a rollout, with **zero latent clipping or normalization**.
4. **Native Media Export:** Save 31 individual `768x768` PNGs and assemble a native `3100 ms` GIF (`10 fps`, `100 ms/frame`, zero temporal interpolation, zero optical-flow warping, zero post-hoc smoothing).

## 2. Anchor-Preserving History Cap (`history_cap = 16`)

![D05 Closed-Loop Rollout and History Cap](diagrams/D05_recursive_rollout_and_history_cap.svg)

During closed-loop rollout, `src/splitter_tc/rollout.py` (`rollout_v3c_n_steps`, `schedule_coords_5tuple`, and internal helper `_append_capped_history`) maintains a causal history buffer $H_k$ with maximum length `16`:
- For steps $k = 0 \dots 14$ ($L \le 16$): all states $[z_0, z_1, \dots, z_k]$ are retained.
- For steps $k \ge 15$ ($L = 16$): **index `0` always retains the original anchor $z_0$**, while the oldest intermediate state is evicted:
  $$H_k = [z_0, z_{k-14}, z_{k-13}, \dots, z_k]$$

In `T056-D1` eviction sensitivity controls, the step-17 eviction boundary altered $\Delta_{\mathrm{local}}$ by $\le 1.50\%$ (Arm A) and $\le 0.55\%$ (Arm B).

## 3. Pinned Kandinsky 2.2 Contract (`configs/k22_decode_pinned.json`)

The optional `src/splitter_tc/k22_adapter.py` module (`Kandinsky22PinnedAdapter.decode_trajectory_to_pngs`) is a **decode-only wrapper** around the pinned decoding ABI (one-time Prior execution and frozen experimental fixed `init_latents` noise parity live in the frozen experimental runners under `frozen_sources/`):
- `prior_repo`: `kandinsky-community/kandinsky-2-2-prior` @ **`9fc51ad5732afc5d031724219d22e6c42179c5a8`**
- `decoder_repo`: `kandinsky-community/kandinsky-2-2-decoder` @ **`9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`**
- `height=768`, `width=768`, `num_inference_steps=50`, `prior_num_inference_steps=25`, `guidance_scale=4.0`, `seed=8599`, `dtype=float16`, fixed `init_latents`, fixed `negative_image_embeds`, `ZERO_NORMALIZATION_ZERO_CLIPPING_ZERO_MODIFICATION`.
- **Pre-decode CPU numerical screen:** every rollout checks FP32/FP16 finiteness and strict $\|z_k\|_2 < 120.0$ before any GPU decoding call.

> **Upstream Weights Notice:** Kandinsky 2.2 Prior and Decoder weights are third-party Apache-2.0 assets hosted on Hugging Face and are **never bundled** in this repository.
