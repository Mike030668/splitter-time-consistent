# Decoder-Free Training, Exact Objectives, and Controlled-Motion Adaptation

![D03 Teacher-Forced Training and Gradients](diagrams/D03_teacher_forced_training_and_gradients.png)

## 1. Core Training Paradigm (Zero Decoder Calls)

All Article 3 `Splitter V3c` models are trained **strictly without running the Kandinsky 2.2 image decoder** during optimization:
- Gradients propagate **only** through `Splitter V3c` parameters (`5,958,912` active local-only parameters; `329,217` inactive parameters in `anchor_direction_head` and `hybrid_gate` receive zero gradient in `mode="local"`).
- CLIP Vision (`ViT-bigG-14`), CLIP Text, K22 Prior, and K22 Decoder remain completely frozen.
- Training is teacher-forced on precomputed embedding trajectories `(z_0, E_0..E_T, text_h)` using the hybrid shifted proxy $\tilde{z}_t = z_0 + (E_t - E_0)$ and target increment $d_t^* = E_{t+1} - E_t$.

---

## 2. Exact Executable `T053` Objectives and Schedule

Verified directly against frozen executable code in `frozen_sources/stc_stage_a_t053_full_trainer_core_v2.py` (lines `9–12`, `85–86`, `473–480`, `697–701`, `777–840`):

- **Stabilization & target-only nonzero mask (lines `85–86`, `803–815`):**
  - $\epsilon = \texttt{DEFAULT\_EPS} = 10^{-6}$, $\tau_{\mathrm{zero}} = \texttt{DEFAULT\_TARGET\_ZERO\_THRESHOLD} = 10^{-6}$.
  - Active target-only mask: $m_t^{\mathrm{tgt}} = \mathbf{1}[\texttt{step\_mask}_t \land (\|d_t^*\|_2 > 10^{-6})]$. Predictions are **never** thresholded.
  - Stabilized norms: $\|\hat{\Delta}_t\|_{\epsilon} = \sqrt{\|\hat{\Delta}_t\|_2^2 + \epsilon^2}$, $\|d_t^*\|_{\epsilon} = \sqrt{\|d_t^*\|_2^2 + \epsilon^2}$.
- **Term 1 — Elementwise SmoothL1 (`beta = 0.05`, lines `799–801`):**
  $$\mathcal{L}_{\mathrm{SL1}} = \frac{1}{D \sum_t \texttt{step\_mask}_t} \sum_t \texttt{step\_mask}_t \sum_{c=1}^{D} \mathrm{SmoothL1}_{\beta=0.05}(\hat{\Delta}_{t,c}, d_{t,c}^*)$$
- **Term 2 — Cosine Direction Loss (`dir_weight = 0.25`, lines `818–824`):**
  $$\mathcal{L}_{\mathrm{dir}} = \frac{1}{\sum_t m_t^{\mathrm{tgt}}} \sum_t m_t^{\mathrm{tgt}} \left(1 - \mathrm{clamp}\!\left(\frac{\langle \hat{\Delta}_t, d_t^* \rangle}{\|\hat{\Delta}_t\|_{\epsilon}\,\|d_t^*\|_{\epsilon}}, -1, 1\right)\right)$$
- **Term 3 — Squared Stabilized Log-Norm Ratio Loss (`mag_weight = 0.10`, `mag_loss_mode = "log_ratio"`, lines `829–836`):**
  $$\mathcal{L}_{\mathrm{mag}} = \frac{1}{\sum_t m_t^{\mathrm{tgt}}} \sum_t m_t^{\mathrm{tgt}} \left(\log \|\hat{\Delta}_t\|_{\epsilon} - \log \|d_t^*\|_{\epsilon}\right)^2$$
- **Total Objective (`line 840`):**
  - **Arm A (`arm_a_sl1_local`):** $\mathcal{L}_A = \mathcal{L}_{\mathrm{SL1}}(\beta=0.05)$ (`dir_weight = 0.0`, `mag_weight = 0.0`).
  - **Arm B (`arm_b_sl1_dir_mag`):** $\mathcal{L}_B = \mathcal{L}_{\mathrm{SL1}}(\beta=0.05) + 0.25\,\mathcal{L}_{\mathrm{dir}} + 0.10\,\mathcal{L}_{\mathrm{mag}}$.

### `T053` Phase Schedule (`TRAIN364`, 3 Seeds `17, 42, 101`, lines `9`, `493–501`)
1. **Shared Stage 1 (`512` updates, `stage1_tf`):** Pure `SmoothL1` ($\beta=0.05$) shared warmup.
2. **AdamW Optimizer Reset** at update `512 -> 513`.
3. **Branched Stage 2 (`3584` updates, `stage2_tf`):** Teacher-forced `K=1/2/4` transitions to total `u=4096` updates (`Arm A` vs `Arm B`).

| Arm | Exact Executable Formula | Training Corpus | Empirical Outcome |
| --- | --- | --- | --- |
| **Arm A (`SL1`)** | $\mathcal{L}_{\mathrm{SL1}}(\beta=0.05)$ | `TRAIN364` (364 clips) | **Canonical baseline (`u4096`, `seed=42`).** Independent `DEV50` endpoint: `SL1 = 0.334728`, `cos = 0.002188`, `log_norm_err = 1.097041` (`Hold SL1 = 0.318043`). |
| **Arm B (`+dir/mag`)** | $\mathcal{L}_{\mathrm{SL1}}(\beta=0.05) + 0.25\,\mathcal{L}_{\mathrm{dir}} + 0.10\,\mathcal{L}_{\mathrm{mag}}$ | `TRAIN364` | Reduced `log_norm_err` (`1.097041 -> 0.508321`), but `SL1` worsened (`0.334728 -> 0.355304`), `cos` CI included `0`, and was associated in `T053` comparison with recursive angular homogenization (`T059-DIAG`; no causal isolation of individual loss terms); **0 promotion** over Arm A. |
| **Arm C (`T057-SAD`)** | Auxiliary step-aligned directional variant | `TRAIN364` | **Rejected** (`rank_G = 1.041–1.055`, single-axis collapse); did not advance to `T058-VIS`. |

---

## 3. Controlled-Motion Adaptation on `Splitter3D-Physics` (`T060-B1`)

Verified against `frozen_sources/stc_t060_b1_core_v1.py` (lines `50–55`, `175–179`):
- Uses **`SL1_BETA = 1.0`** (`LR 3e-5 -> 3e-6`, `48` warmup updates, `weight_decay = 1e-2`, `grad_clip = 1.0`, `1024` updates) across 3 seeds (`42, 43, 44`) on `S3P TRAIN` (`Fit80`, 80 clips / 16 groups) evaluated on `Probe40` (40 clips / 8 groups).
- **No Cross-Experiment SmoothL1 Comparison:** Because `T053` uses `beta = 0.05` on independent `DEV50` transitions whereas `T060-B1` uses `beta = 1.0` on recursive `prefix_warm_k30` (`Probe40`), SmoothL1 magnitudes across `T053` and `T060-B1` are **not directly comparable**.

**Primary Recursive Endpoint (`prefix_warm_k30`, `ord 1 -> 31`, `Probe40` group-macro `SmoothL1` with `beta = 1.0`):**
- `Hold` (zero-motion baseline): **`0.035077`**
- `Frozen A42`: `0.126308`
- `Fine-tune` (3 seeds): `0.049039` – `0.050069`
- `Scratch` (3 seeds): `0.045964` – `0.051998`

**Bounded Negative Scientific Finding:** Training on `S3P` reduced recursive error relative to `Frozen A42` by ~2.5x, **but `0/6` trained checkpoints beat `Hold`**, and no consistent advantage of `Fine-tune` over `Scratch` was established.

---

## 4. Protected Splits and Hardware Execution Policy

- **Protected Splits Strictly Excluded:** `RESERVE23`, `HELDOUT50`, `EXCLUDED13`, and `S3P` `DEV8`/`TEST8` are sealed and excluded from all training runs, configs, and public releases.
- **Fail-Closed Device Policy:** `src/splitter_tc/train.py` enforces `resolve_device(..., allow_cpu_fallback_for_training=False)` so production training never silently falls back to CPU when CUDA is unavailable. Synthetic unit tests explicitly pass `allow_cpu_fallback_for_training=True` on tiny synthetic batches.
