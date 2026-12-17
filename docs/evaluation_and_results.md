# Experimental Evaluation, Results (`T053`–`T061-B`), and Scientific Limitations

This page summarizes all accepted experimental evidence from `T053` through `T061-B`, preserving positive, mixed, ambiguous, and negative outcomes without selective curation. Machine-readable summaries are stored under `evidence_summaries/` and rendered diagnostic plots under `figures_rendered/`.

---

## 1. Master Evidence Ledger (`T053` – `T061-B`)

| Stage | Scientific Question | Primary Quantitative / Visual Findings | Accepted Outcome & Scope Boundary |
| --- | --- | --- | --- |
| **`T053`** | Does adding directional + magnitude loss (Arm B) outperform pure `SmoothL1` (Arm A) on `TRAIN364`? | Arm A (`u4096`, `seed=42`) stable baseline. Arm B improved step-magnitude calibration but increased recursive angular homogenization. | **Arm A canonical; 0 promotion for Arm B.** |
| **`T056-D1`** | How sensitive is `Splitter V3c` to step descriptor and step-17 history eviction? | Fixed-state descriptor sensitivity verified; step-17 eviction changes $\Delta_{\mathrm{local}}$ by $\le 1.50\%$ (Arm A) and $\le 0.55\%$ (Arm B). `R1` erratum preserved in `evidence_summaries/T056_D1_ERRATUM_20261214_R1_CORRECTION_AND_DEVIATIONS.md`. | **Bounded diagnostic accepted with `R1` erratum.** |
| **`T057-SAD`** | Does auxiliary step-aligned directional Arm C improve rollout? | Underperformed Arm A on bounded verification. | **Arm C rejected.** |
| **`T058-VIS`** | Do `Splitter V3c` rollouts decode into visually coherent motion under frozen K22? | `148` logical frame slots = `142` unique states (`121` new PNGs + `2` repeat calls, `21` reused unique PNGs). Verified 7-axis `0–4` arm-blind visual rubric. | **Bounded visual feasibility established (`arm_a_s42` reference).** |
| **`T059-DIAG`** | Why do long rollouts lose directional diversity? | Angular common-mode dominance identified across prompts and seeds (`figures_rendered/T059-DIAG-F01B.png`, `F02`, `F03`). Corrected `F01B` supersedes earlier `F01` labeling. | **Common-mode directional collapse diagnosed.** |
| **`T059-GAIN`** | Does inference-time step scaling (`alpha=2.0`) increase motion without destroying coherence? | Passed all `6/6` exact original DS gates (`cross_cos = 0.515644 < 0.70`, `max_amp = 1.6443x >= 1.35x`, `max_norm = 46.83 < 120.0`; matched $M=2$ `E_common`: `0.484331 -> 0.539151`). Prompt-specific tradeoff shown via matched same-prompt pairs: `phoenix_monet` (`media/sheets/t059_phoenix_monet_alpha1_vs_alpha2_sheet.png`) gained motion activity at `alpha=2.0` (`#1`), while `dog_grass` (`media/sheets/t059_dog_grass_alpha1_vs_alpha2_sheet.png`) favored `alpha=1.0` (`#1`) due to earlier late-horizon drift at `alpha=2.0`. Executed a 7-axis `1–5` rubric (NOT comparable to `T058` `0–4`). | **Prompt-specific tradeoff (`GAIN_BOUNDED_ACCEPTED / CLOSURE_VERIFIED`); NO universal superiority of `alpha=2.0`.** |
| **`T060-B1`** | Does decoder-free training on synthetic physics (`S3P TRAIN`) beat `Hold` on controlled motion? | Primary recursive endpoint `prefix_warm_k30` (`ord 1->31`, `Probe40` group-macro `SmoothL1`): **`Hold = 0.035077`** vs `Frozen A42 = 0.126308`, `FT (3 seeds) = 0.049039–0.050069`, `Scratch (3 seeds) = 0.045964–0.051998`. | **Bounded negative (`0/6` beat `Hold`; `FT` advantage over `Scratch` not established).** |
| **`T060-BF-F`** | Does `Frozen A42` execute an articulated human action (*battement frappé*)? | Passed `5/5` applicable CPU screens (`1.6099x` displacement ratio). Binding revised visual interpretation: *"increased motion activity, lower single-rater coherence/continuity, exact target action not established, morphology disputed"* (`media/demos/t060_battement_frappe_arm_a_alpha1_n30.gif`). | **Bounded negative / disputed morphology (no categorical anatomical-failure label).** |
| **`T061`** | Do `S3P`-adapted checkpoints transfer visible motion to newly generated K22 primitive scenes? | `sphere_translate`: **`0/3` neural** achieved target translation (bounded negative; `media/sheets/t061_sphere_translate_comparison_sheet.png`). `sphere_interact`: **`0/3` neural** (layout-limited sparse evaluation due to inverted/already-adjacent initial anchor; `media/sheets/t061_sphere_interact_comparison_sheet.png`). `Static/Hold` is a zero-motion control (excluded from neural denominators). Actual 6-axis `1–5` rubric is **not** numerically comparable to `T058` 7-axis `0–4` rubric. | **Bounded negative (`sphere_translate`) & layout-limited (`sphere_interact`).** Owner nonblind playback observations preserved separately (apparent in-place rotation for `FT42`, apparent depth motion for `Frozen`/`Scratch`; optical ambiguity unresolved). |
| **`T061-B`** | Do visually identifiable landmarks (patterned sphere, colored-face cube) resolve the `T061` optical ambiguity? | Budget: `2` Prior / `192` CPU / `184` physical K22 calls. Verbatim `T058` 7-axis `0–4` rubric + 5-part distinction: **`3/3` visible image change** in both scenarios; `patterned_sphere` (`2/3` ambiguous apparent motion, `1/3` no apparent rigid motion; stripe fading/degradation); `colored_cube` (`3/3` no apparent rigid motion per single rater; approximate silhouette/edge preservation with non-rigid face-color transitions such as yellow-to-red re-painting; omitted red top face in Prior anchor disclosed). | **Bounded negative for rigid motion transfer; visible change != rigid 3D motion.** Factor entanglement is a future hypothesis only, not a proven mechanism. |

---

## 2. Diagnostic Figures Included in This Repository

- `figures_rendered/T059-DIAG-F01B.png` (+ `.svg`, caption, source CSV): Corrected angular common-mode dominance diagnostic.
- `figures_rendered/T059-DIAG-F02.png`, `T059-DIAG-F03.png`: Cross-prompt convergence and cross-seed alignment.
- `figures_rendered/T059-GAIN-F01B.png` (+ `.svg`): **Canonical closure-corrected** step-gain `alpha=1.0` vs `alpha=2.0` figure (`< 0.70` ceiling, matched $M=2$ `E_common`). Original `T059-GAIN-F01.{png,svg}` is preserved untouched and marked superseded.
- `figures_rendered/t060_b1_f01_horizon_and_baselines.png`, `t060_b1_f02_geometry_and_static_control.png`, `t060_bf_f_f01_cpu_dynamics_and_alpha_comparison.png`: `T060-B1` and `T060-BF-F` diagnostic plots.
- `figures_rendered/t061_f01_cpu_latent_dynamics.png`, `t061_f02_pixel_and_centroid_drift.png`: `T061` CPU latent trajectories and pixel/centroid drift.
- `figures_rendered/t061_b_f01_cpu_latent_dynamics.png`, `t061_b_f02_pixel_and_landmark_diagnostics.png`: `T061-B` CPU latent trajectories and landmark color/edge diagnostics.

---

## 3. Explicit Scientific Limitations and Open Hypotheses

1. **Representation Firewall (`CLIP Vision` vs `K22 Prior`):** Decoder-free training supervises CLIP Vision increments $\Delta_t^* = E_{t+1} - E_t$ on hybrid shifted states $\tilde{z}_t = z_0 + (E_t - E_0)$, which does not guarantee that latent displacements map cleanly to rigid 3D spatial trajectories inside the frozen K22 unCLIP decoder manifold.
2. **Visible Change vs Rigid Motion:** As demonstrated in `T061-B`, nonzero latent drift reliably produces visible pixel evolution under the frozen K22 decoder (`3/3` neural arms in both scenarios), but manifests primarily as texture fading or face-color re-painting rather than verified rigid translation or rotation.
3. **Single-Rater Visual Scope:** Visual evaluations in `T058`–`T061-B` rely on arm-blinded single-rater protocols (plus clearly separated Owner nonblind playback notes for `T061`); repeatability conclusions are restricted strictly to tested invariants and probes.
4. **Sealed Splits:** `RESERVE23`, `HELDOUT50`, `EXCLUDED13`, and `S3P DEV8/TEST8` remain sealed and untested in public releases.
5. **Untested Future Hypotheses:** Whether latent factor entanglement between geometry, lighting, and surface color in K22 Prior space explains the `T061-B` color-morphing behavior is an open hypothesis for future work — **not** an empirically proven mechanism.
