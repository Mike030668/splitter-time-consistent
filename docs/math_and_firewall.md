# Mathematical Formulation and Representation Firewall

![D01 Historical vs V3 Output](diagrams/D01_historical_vs_v3_output.svg)

## 1. Explicit Step-Scaled Local Increment Formulation

Let $z_0 \in \mathbb{R}^{1280}$ be the initial image-prior anchor embedding produced once by a frozen text-to-image Prior (Kandinsky 2.2 Prior) for a text prompt with CLIP text hidden states $T \in \mathbb{R}^{77 \times 1280}$. Let $p \in [0, 1]$ denote **normalized sequence progress** — explicitly a dimensionless progress coordinate, **not** physical clock time or calibrated frames-per-second.

For any transition from source progress $p_{\mathrm{src}} \in [0, 1]$ to destination progress $p_{\mathrm{dst}} \in [0, 1]$ with step size $h = p_{\mathrm{dst}} - p_{\mathrm{src}}$, `Splitter V3c` receives:
- the anchor state $z_0 \in \mathbb{R}^{1280}$,
- the current state $z_t \in \mathbb{R}^{1280}$,
- a causal, anchor-preserving capped history buffer $H_t \in \mathbb{R}^{L \times 1280}$ ($1 \le L \le 16$) with associated progress coordinates $p_{H_t} \in [0, 1]^L$,
- the CLIP text hidden states $T \in \mathbb{R}^{77 \times 1280}$, and
- the 5-tuple transition descriptor $c_5 = (h, p_{\mathrm{dst}}, p_{\mathrm{src}}, p_{\mathrm{dst}}, |h|)$.

In canonical local-only mode (`mode="local"`), the active `local_direction_head` predicts a continuous latent rate vector $v_t \in \mathbb{R}^{1280}$, and the state increment is explicitly scaled by the step size $h$:

$$\Delta_t = h \cdot v_t = h \cdot f_\theta(z_0, z_t, H_t, T, c_5)$$

$$z_{t+1} = z_t + \alpha \cdot \Delta_t$$

where $\alpha = 1.0$ is the canonical step gain (`T053`, `T058`, `T060`, `T061`, `T061-B`) and $\alpha = 2.0$ is the inference-time gain probe evaluated in `T059-GAIN`.

### Built-In Structural Properties (and Stability Boundary)
1. **Exact Structural Zero-Step Identity:** When $p_{\mathrm{dst}} = p_{\mathrm{src}}$ ($h = 0$), $\Delta_t = 0 \cdot v_t \equiv \mathbf{0} \in \mathbb{R}^{1280}$ identically by construction for any finite rate output $v_t$. **Important boundary:** structural zero-step identity does **not** guarantee closed-loop recursive stability over multi-step rollouts (as demonstrated by `Arm B` norm runaway in `T056`).
2. **Continuous Progress Parameterization:** Any horizon $N$ (e.g., $N=30$ for 31 frames $k=0,\dots,30$) uses $p_k = k/N$ and $h = 1/N$ without retraining for a fixed frame count.
3. **No Latent Clipping or Post-Hoc Projection:** Closed-loop rollout integrates $z_{k+1} = z_k + \alpha \Delta_k$ directly in FP32 without norm clamping, re-normalization, or interpolation.

## 2. Hybrid Shifted Proxy and the Representation Firewall

During decoder-free training, video frames $I_0, \dots, I_T$ are encoded by a frozen CLIP Vision encoder (`ViT-bigG-14`, 1280-dim) into visual embeddings $E_0, \dots, E_T \in \mathbb{R}^{1280}$, while the K22 Prior produces a single anchor $z_0 \in \mathbb{R}^{1280}$ at $t=0$.

Because running the K22 Prior or K22 Decoder on every training frame is intentionally avoided (0 decoder calls during training), teacher-forced training constructs a **hybrid shifted proxy state**:

$$\tilde{z}_t = z_0 + (E_t - E_0)$$

and supervises the predicted increment against the CLIP Vision frame-to-frame difference:

$$\Delta_t^* = E_{t+1} - E_t$$

### Critical Representation Firewall Warning
- **$\tilde{z}_t$ is NOT a ground-truth per-frame unCLIP Prior trajectory.** CLIP Vision embeddings $E_t$ and K22 Prior unCLIP embeddings $z_0$ occupy distinct empirical manifolds despite sharing dimensionality $1280$.
- On the `Splitter3D-Physics` (`S3P`) training cohort (`T060-B1`), the empirical L2 offset between K22 Prior $z_0$ and CLIP Vision $E_0$ is large ($\|z_0 - E_0\|_2 \approx 38.46$).
- Consequently, the **target** $\Delta_t^* = E_{t+1} - E_t$ is invariant to adding $z_0 - E_0$, whereas the **model inputs** ($z_0, \tilde{z}_t, H_t$) are directly shifted into the K22 Prior neighborhood — a distinction verified explicitly in `T060` documentary closure.
- Bridging pure-CLIP teacher-forced training to closed-loop K22 unCLIP decoding without per-frame unCLIP supervision remains an open scientific limitation documented throughout `T053`–`T061-B`.

## 3. Inactive Architecture Paths

`Splitter V3c` retains two legacy structural heads in its 80-key state dictionary (`anchor_direction_head` and `hybrid_gate`) for exact architectural compatibility with the `T032` ladder specification. In all canonical Article 3 local-only runs (`mode="local"`), these heads are **inactive and untrained** (`anchor_direction_head` and `hybrid_gate` do not contribute to $\Delta_t$ or gradients).
