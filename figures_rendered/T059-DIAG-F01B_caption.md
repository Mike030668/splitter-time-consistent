# Companion Figure Caption — `T059-DIAG-F01B`

- **Figure ID:** `T059-DIAG-F01B` (additive companion to `T059-DIAG-F01`; zero ID collision with `T059-DIAG-F01..F03`).
- **Source Data:** `T059-DIAG-F01B_source.csv` (subset of `t059_diag_cross_prompt_convergence.csv`, `N30`, `5` historical prompts x `3` seeds `17, 42, 101`, `10` pairwise prompt pairs per seed).
- **Generator:** `generate_stc_t059_diag_companion_f01b_v1.py` (`0` model calls).
- **Panels & Units:**
  - Left: Mean pairwise Euclidean L2 distance between prompt states (`||z_i(p) - z_j(p)||_2`, native 1280-D proxy latent units). Initial `p = 0.0` mean distance is `47.269365` for all arms. At `p = 1.0`, `Arm A` remains near `46.55..47.32`, whereas `Arm B` **increases** to `53.12..63.21` and `Arm C` **increases** to `48.68..51.35`.
  - Right: Mean state L2 norm (`||z(p)||_2`, native units). Initial `p = 0.0` norm is `42.75`. At `p = 1.0`, `Arm A` stays bounded (`42.41..43.11`), while `Arm B` grows to `192.27..225.23` and `Arm C` to `116.44..133.02`.
- **Binding Interpretation:** High cross-prompt state cosine in `Arm B` (`0.967..0.976`) and `Arm C` (`0.911..0.933`) reflects **angular homogenization driven by norm growth plus common-mode displacement**, NOT Euclidean state contraction or a fixed-point attractor. Bounded to observed conditions (`3` seeds, `5` prompts, proxy CLIP/unCLIP space).
