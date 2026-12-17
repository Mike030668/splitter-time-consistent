# T059-GAIN V2 Empirical Results Summary & Additive Documentary Closure (Option 1)

- **Original Execution Date:** 2026-12-15 | **Additive Documentary Closure Date:** 2026-12-15
- **Accepted DS Status:** **`GAIN_BOUNDED_ACCEPTED / T059_DOCUMENTARY_CLOSURE_ACCEPTED`** (bounded single-seed `seed=42`, `2` historical prompts, `Arm A` `u4096` frozen checkpoint)
- **Closure & Provenance Separation:**
  - *Original V1 Execution Artifacts (preserved untouched):* `evidence_summaries/t059_gain_cpu_metrics_summary.csv`, `evidence_summaries/t059_gain_per_step_trajectory_metrics.csv`, `evidence_summaries/t059_gain_visual_blind_ratings_unblinded.csv`, `figures_rendered/T059-GAIN-F01.{svg,png}` (**superseded** by `T059-GAIN-F01B`).
  - *Additive Documentary Closure Artifacts (canonical):* `evidence_summaries/STC_T059_GAIN_ADDITIVE_CLOSURE_RECEIPT_20261215.md`, `evidence_summaries/t059_gain_matched_2prompt_e_common_v1.{csv,json}`, `figures_rendered/T059-GAIN-F01B.{svg,png}` (**canonical corrected figure**).

## 1. Phase 1 CPU Diagnostics (`64/64` Forwards, All `6/6` Exact Original DS Gates PASS)

| Prompt (`N30`) | `net_l2` (`alpha=1.0`) | `net_l2` (`alpha=2.0`) | Amplification | Final State Norm (`alpha=2.0`) | Step Eff. Rank | Resultant `R` |
|---|---:|---:|---:|---:|---:|---:|
| `dog_grass` | `12.7631` | `20.8178` | `1.6311x` | `46.8294` | `4.984821` | `0.507079` |
| `phoenix_monet` | `8.9038` | `14.6407` | `1.6443x` | `45.3428` | `3.891061` | `0.668045` |

- **Exact Original DS & Executed Code Thresholds (Verified in Closure `STC_T059_GAIN_ADDITIVE_CLOSURE_RECEIPT_20261215.md`, `0` implementation deviations):**
  - `G_FINITE`: FP32 & FP16 all finite (`PASS`)
  - `G_ZERO_REPEAT`: `zero == 0.0` & `repeat == 0.0` (`PASS`)
  - `G_CROSS_PROMPT_SEPARATION`: **`final state cross_cos < 0.70`** (observed **`0.515644`** on final states — plotted in Panel B of canonical **`T059-GAIN-F01B`**, distinct from matched net-displacement cosine `+0.083203` in the inset; earlier V1 prose/figure `T059-GAIN-F01` misreported `<= 0.85`) (`PASS`)
  - `G_DIRECTIONAL_DIVERSITY`: `rank >= 2.0` (`min 3.891061`) & `R <= 0.90` (`max 0.668045`) (`PASS`)
  - `G_NORM_BOUNDED`: **`max_state_norm < 120.0`** strict inequality (observed `46.829372`, margin `-73.170628`) (`PASS`)
  - `G_NONTRIVIAL_AMPLIFICATION`: **`>= 1.35x` on `>= 1` prompt** (observed `1.644325x` max; `2/2` prompts pass `>= 1.35x`) (`PASS`)
- **Matched Two-Prompt Common Displacement Energy (`M = 2`, geometric orthogonal baseline `1/2 = 0.50` — NOT comparable to `M = 5` in `T059-DIAG`):**
  - `Arm A (alpha=1.0)`: `E_common = 0.484331`, `E_resid = 0.515669`, `cos = -0.033391`
  - `Arm A (alpha=2.0)`: `E_common = 0.539151`, `E_resid = 0.460849`, `cos = +0.083203` (matched delta **`+0.054820`**)
  - `Arm B` reference (`M = 2`): `E_common = 0.990512`, `cos = +0.998587`.

## 2. Phase 2 Conditional Visual Evaluation (`62/62` Physical K22 Calls, `2` Supervised Launches)

- Executed on local CUDA (`60` new unique `768x768` FP16 frames + `2/2` bit-exact repeat probes `max_pixel_abs_diff = 0`, `62/62` reused PNGs, `6` native `3100 ms` GIFs, matched comparison sheets in `media/sheets/t059_{dog_grass,phoenix_monet}_alpha1_vs_alpha2_sheet.png`).
- **Rubric Separation Disclosure:** `T059-GAIN V2` executed a **7-axis `1–5` rubric** (plus within-prompt ranking `1..3`), which is **NOT numerically comparable** to the `T058-VIS` `0–4` rubric and must never be pooled across experiments.
- Independent arm-blinded visual evaluation (single rater, `no_aggregate_score = true`, `0/6` regime collapses; both static anchor controls ranked `3/3` with `motion = 1`):
  - `phoenix_monet`: `alpha=2.0` ranked `#1` (`motion 5 vs 3`, `0` collapse; late-horizon scale/tail drift lowered `subject`/`bg` `4 -> 3`).
  - `dog_grass`: `alpha=1.0` ranked `#1`, `alpha=2.0` ranked `#2` (`motion 4 vs 4`, `0` collapse; earlier late-horizon scale/grass drift lowered `subject`/`bg` `4 -> 3`).
- **Bounded Scientific Conclusion:** Scaling frozen `Arm A` local causal deltas by `alpha=2.0` increases motion amplitude (`~1.63x–1.64x`) without inducing `Arm B`-style angular homogenization, norm runaway, or visual regime collapse, revealing a **prompt-dependent tradeoff** (no universal `alpha=2.0` superiority).
