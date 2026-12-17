# Claim-to-Artifact Traceability Map (`T032` – `T061-B`)

Machine-readable source: `CLAIM_TO_ARTIFACT_MAP.csv`. Original execution artifacts, additive documentary closures, and accepted DS verdicts are explicitly distinguished.

| Local ID | Experiment | Accepted Status | Primary Code, Closure, Evidence & Media Pointers |
| --- | --- | --- | --- |
| `CLM-01` | `HIST-DUAL` | `PROVENANCE_ONLY` | `legacy_provenance/dual_spliters.py`, `docs/diagrams/D01_historical_vs_v3_output.svg` |
| `CLM-02` | `T032 / T033` | `CORE_ACCEPTED` | `src/splitter_tc/model.py` (`6,288,129` params; `0.0` 80-key parity), `frozen_sources/stc_stage_a_t032_v3_ladder_core_v1.py`, `docs/diagrams/D02_splitter_v3c_architecture.svg` |
| `CLM-03` | `T053 V2` | `BOUNDED_NEGATIVE_PRESERVED` | `frozen_sources/stc_stage_a_t053_full_trainer_core_v2.py` (`SmoothL1 beta=0.05`; Arm B `+0.25 dir + 0.10 sq-log-norm`; 0 promotion) |
| `CLM-04` | `T056 P1 / P2` | `CORE_ACCEPTED` | `frozen_sources/stc_stage_a_t056_cpu_operator_dynamics_v1.py`, `frozen_sources/stc_stage_a_t056_cross_seed_cpu_v1.py` |
| `CLM-05` | `T056-D1 + Erratum` | `CORE_ACCEPTED_WITH_ERRATUM` | `frozen_sources/stc_stage_a_t056_d1_operator_discrimination_v1.py`, `evidence_summaries/T056_D1_ERRATUM_20261214_R1_CORRECTION_AND_DEVIATIONS.md` |
| `CLM-06` | `T057-SAD` | `BOUNDED_NEGATIVE_PRESERVED` | `frozen_sources/stc_stage_a_t057_sad_core_v1.py`, `evidence_summaries/T057_ADDITIVE_CORRECTIONS_AND_REGISTRY_RECEIPT_20261214.md` (Arm C rejected) |
| `CLM-07` | `T058-VIS` | `T058_BOUNDED_ACCEPTED` | `frozen_sources/stc_stage_a_t058_vis_runner_v2.py`, `evidence_summaries/t058_t058_vis_unblinded_analysis_v2.json`, `evidence_summaries/t058_raw_frames_manifest_148_logical.csv` |
| `CLM-08` | `T059-DIAG + F01B` | `DIAG_BOUNDED_ACCEPTED` | `frozen_sources/analyze_stc_t059_diag_v1.py`, `figures_rendered/T059-DIAG-F01B.svg` |
| `CLM-09` | `T059-GAIN V2 + Closure` | `GAIN_BOUNDED_ACCEPTED_CLOSURE_VERIFIED` | **Closure/Accepted:** `T059_GAIN_RESULTS_SUMMARY.md`, `evidence_summaries/STC_T059_GAIN_ADDITIVE_CLOSURE_RECEIPT_20261215.md`, `figures_rendered/T059-GAIN-F01B.svg` (supersedes `T059-GAIN-F01`), `media/sheets/t059_{phoenix_monet,dog_grass}_alpha1_vs_alpha2_sheet.png` |
| `CLM-10` | `T060-B1` | `T060_CLOSED_BOUNDED_NEGATIVE` | `frozen_sources/stc_t060_b1_runner_v1.py`, `frozen_sources/stc_t060_b1_core_v1.py` (`SL1_BETA=1.0`), `evidence_summaries/t060_b1_offline_analysis_v1.json`, `figures_rendered/t060_b1_f01_horizon_and_baselines.png`, `figures_rendered/t060_b1_f02_geometry_and_static_control.png` |
| `CLM-11` | `T060-BF-F` | `T060_CLOSED_BOUNDED_REVISED_VISUAL` | `frozen_sources/stc_t060_bf_f_runner_v1.py`, `evidence_summaries/t060_bf_f_unblinded_visual_eval_v1.json`, `figures_rendered/t060_bf_f_f01_cpu_dynamics_and_alpha_comparison.png`, `media/sheets/t060_battement_frappe_alpha1_vs_alpha2_sheet.png` |
| `CLM-12` | `T061` | `T061_CLOSED_BOUNDED_NEGATIVE` | `frozen_sources/stc_t061_runner_v1.py`, `frozen_sources/analyze_stc_t061_results_v1.py`, `evidence_summaries/t061_unblinded_visual_eval_v1.json`, `figures_rendered/t061_f01_cpu_latent_dynamics.png`, `media/sheets/t061_sphere_translate_comparison_sheet.png` |
| `CLM-13` | `T061-B` | `T061_B_BOUNDED_NEGATIVE_RIGID_MOTION` | `frozen_sources/stc_t061_b_runner_v1.py`, `frozen_sources/analyze_stc_t061_b_results_v1.py`, `evidence_summaries/t061_b_unblinded_visual_eval_v1.json`, `figures_rendered/t061_b_f02_pixel_and_landmark_diagnostics.png`, `media/demos/t061_b_patterned_sphere_ft_42_n30.gif`, `media/demos/t061_b_colored_cube_scratch_42_n30.gif` |
