# T057-SAD — Additive Documentary Corrections & Prospective Registry Receipt

- **Date:** 2026-12-14
- **From:** Architect
- **To:** DS Colleague / Owner
- **Upstream DS Acceptance:** `03_coordination/ds_reviews/STC_T057_DS_ACCEPTANCE_AND_NATIVE_VISUAL_TASK_20261214.md`
- **Immutable T057 Package:** `03_coordination/architect_reports/STC_T057_SAD_EMPIRICAL_RESULTS_V1_20261214/` (preserved **100% untouched**; zero T057 reruns; zero edits to pinned V2 evaluator or scripts)

---

## 1. Architect-Side 33-File Hash Verification (`receipts/t057_package_33_hash_verification.txt`)
All **`33 / 33`** entries in `STC_T057_SAD_EMPIRICAL_RESULTS_V1_20261214/SHA256SUMS.txt` (`sha256: eb218dbb91bb3670aa905260abc5e1fefd4f8f8bf9dfcaaf9f2c7184bc48bda7`) were independently re-verified with `sha256sum -c` -> **`33/33 OK`**. All A/B/C endpoints and evidence artifacts remain preserved untouched.

## 2. Separate Physical Forward & Device Disclosure (Additional Evaluation vs Training)
- **Stage-2 Arm C Training (`RTX 5080 CUDA`):** `10,752 / 10,752` optimizer updates (`0` nonfinite, `1` attempt, `peak core 79.1 C`, `6` cooldowns).
- **In-Training Periodic DEV50 Evaluations (`RTX 5080 CUDA`):** `67,200` forwards.
- **Post-Eval Frozen A/B DEV50 Baseline Recompute (`CPU`, `CUDA_VISIBLE_DEVICES=""`):** `16,800` forwards — **explicitly registered as additional evaluation (not training replay)**, comparing the exact same DEV50 metric definitions (`independent_rise_corrected` and `causal_corrected`), with the **device difference explicitly disclosed** (Arm C endpoint DEV50 evaluated on CUDA during training; frozen T053 A/B endpoints recomputed on CPU because `t053_v2_dev50_paired_bootstrap_repro.json` differed from `t053_v2_frozen_dev50_diagnostics.json` by `max_abs_diff = 5.905e-08 > 1e-10`).
- **Post-Eval Native Closed-Loop (`CPU`):** `750 / 750` forwards.
- **Post-Eval D1 Operator Discrimination (`CPU`):** `264 / 264` forwards (`all_zero_step_exact = True`, `all_repeats_exact = True`).
- **Prior / Decoder / Protected Splits:** `0` calls / `0` reads.

## 3. Offline Evaluator Schema Mismatch & Gate Clarifications Registered
- **Unpatched `eval_v1` Filter Mismatch:** Pinned `stc_stage_a_t057_sad_eval_v1.py` filtered frozen T056-D1 CSV rows using `arm_short in ('A', 'B')`, whereas `t056_d1_rate_pairs.csv` (`sha256: 0dbdd77359e84fda3d02ec4f002ebd8233f2df68b8f5d2af6c1d60a8c78b302d`) and `t056_d1_gram_spectral_cohorts.csv` (`sha256: 87f29811f644fc2ee1fa20fdd0d8997560e4c2557ae1557867f4230d3878abc7`) encode `'arm_a'` and `'arm_b'`.
- **Corrected Offline Tables & Exact Metrics Registered (Zero Extra Forwards, Zero Threshold Changes):**
  - `30/30` valid native `C0/C1` pairs (`15/15` `C0`, `15/15` `C1`; `5/5` per seed/context); `20/30` pairs `< 2.0x` (`T2` FAIL).
  - Exact separate excess reduction: **`ER_C0 = 0.438834`** (`mean B/A = 13.4137`, `mean C/A = 7.9661`), **`ER_C1 = 0.470533`** (`mean B/A = 14.2034`, `mean C/A = 7.9908`).
  - Large-step non-collapse floor (`>= 0.70`): `c0_qL_over_arm_a = 3.7627` (s17), `4.2861` (s42), `5.0615` (s101).
  - Fixed-B comparisons: `fixed_b_angle_change_mean_deg = -28.3614 deg`; `C_fixedB C1 h_S` `eff_rank = 1.0613 / 1.0322 / 1.0659`, `R = 0.9954 / 0.9979 / 0.9953`.
  - `G1` cohorts (`3/3` complete, Gram parity `max_abs_diff = 0.0`, `min_eig = 0.00088618`): `eff_rank = 1.0408 / 1.0413 / 1.0551`, `R = 0.9972 / 0.9973 / 0.9961` -> **`G1` FAIL on `3/3` seeds**.
- **Clarification on `g1_veto_triggered`:** In pinned `eval_v1.py`, top-level boolean `"g1_veto_triggered": false` was conditional on `T2` passing in code, **not** absence of `G1` failure (`"G1_directional_diversity_veto": {"pass": false}` on `3/3` seeds).

## 4. Prospective Code Corrections Verified (Synthetic Only, Zero T057 Rerun)
1. **Evaluator Schema, Completeness & Independent G1 Veto (`scripts/stc_stage_a_t057_sad_eval_prospective_fixes_v1.py`, `sha256: d85e59339f97e297cb99e6c9b4687d6757e039a8646333149f6e47136169a500`):** Implements `normalize_arm_short()`, fail-closed `check_d1_completeness()`, and unconditional `g1_veto_triggered = not bool(g1_pass)` decoupled from `t2_pass`. Verified in `test_stc_t058_vis_suite_v1.py::test_06_t057_prospective_evaluator_fixes`.
2. **Supervisor Task VRAM & Unavailable Sensor Disclosure (`scripts/stc_stage_a_t058_vis_external_supervisor_v1.py`, `sha256: 2acdb8e27638b465c83eda38bac43b208e8f42691f834a817ef73dd876e7ad1d`):** Records `baseline_memory_used_mib` pre-launch, falls back from `pid_task_vram_mib == 0.0` to `conservative_total_device_vram_delta_mib = max(0, used - baseline)` against strict ceilings, and explicitly flags `temperature_memory_sensor_available = false` when `null`. Verified in `test_04` and live read-only hardware check (`baseline_memory_used_mib = 3230.0`, `temperature_memory_sensor_available = false`).
