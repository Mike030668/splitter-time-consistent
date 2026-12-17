# STC-T056-D1 Additive Erratum — Corrected Binding R1 Evaluation and Accepted Protocol Deviations

**Erratum Date:** 2026-12-14  
**Applies To Package:** `STC_T056_D1_FROZEN_OPERATOR_RATE_HISTORY_20261214` (all 25 original artifacts and `SHA256SUMS.txt` preserved byte-for-byte unmodified)  
**Canonical Authority:** `03_coordination/ds_reviews/STC_T056_D1_DS_ACCEPTANCE_AND_STEP_AWARE_TASK_20261214.md` (`sha256: 81721de666838bcd9c9bbf143465c0ca145a0d7c781545a126392eedfb3551df`)  
**Decision Status:** `D1_BOUNDED_ACCEPTED_WITH_DEVIATIONS` — **No D1 rerun authorized or required.**

---

## 1. Correction of Binding `R1` Evaluation (`R1 = TRUE`)

In `STC_T056_D1_FROZEN_OPERATOR_RATE_HISTORY_REPORT_20261214.md` (Section 1 item 2) and `receipts/t056_d1_summary.json` (`routing_heuristics.R1_arm_b_rate_excess_ge_2x_C0_and_C1_both_h`), the Architect evaluated `R1` using the **cross-arm ratio** `q(arm_b) / q(arm_a) >= 2.0`, which returned `False` because in `C1_hL` (`q_L`) `seed=17` scored `2/5` (`dog_grass = 1.527282x`, `green_suit = 1.894947x`, `phoenix_monet = 1.749094x`) and `seed=101` scored `4/5` (`green_suit = 1.444655x`, mean `3.455573x`).

Per canonical DS review, the binding specification of heuristic `R1` is the **within-`arm_b` step-rate inflation ratio** `q_S / q_L >= 2.0` (`h_S = 1/30` vs. `h_L = 1/5`, across native contexts `C0, C1` and overall `C0..C3`). Independent CSV verification of untouched `arrays/t056_d1_rate_pairs.csv` (`sha256: 0dbdd77359e84fda3d02ec4f002ebd8233f2df68b8f5d2af6c1d60a8c78b302d`, `120` rows total) confirms **`R1 = TRUE`** across every seed and context:

| Seed | Arm | Context | Criterion `q_S / q_L >= 2.0` | Pass Count | Min `q_S / q_L` | Max `q_S / q_L` | Status |
|---:|---|---|---|---:|---:|---:|---|
| 17 | `arm_b` | `C0` (native) | `q_S / q_L >= 2.0` | `5/5` | `2.289998` | `3.505807` | PASS |
| 17 | `arm_b` | `C1` (native) | `q_S / q_L >= 2.0` | `5/5` | `4.390567` | `5.480523` | PASS |
| 42 | `arm_b` | `C0` (native) | `q_S / q_L >= 2.0` | `5/5` | `2.678325` | `2.951712` | PASS |
| 42 | `arm_b` | `C1` (native) | `q_S / q_L >= 2.0` | `5/5` | `3.778635` | `6.318948` | PASS |
| 101 | `arm_b` | `C0` (native) | `q_S / q_L >= 2.0` | `5/5` | `3.143896` | `4.717479` | PASS |
| 101 | `arm_b` | `C1` (native) | `q_S / q_L >= 2.0` | `5/5` | `5.437531` | `6.108064` | PASS |
| **Native subtotal (`C0, C1`)** | `arm_b` | `C0, C1` | `q_S / q_L >= 2.0` | **`30/30`** | `2.289998` | `6.318948` | **`R1 = TRUE`** |
| 17, 42, 101 | `arm_b` | `C2, C3` (counterfactual) | `q_S / q_L >= 2.0` | `30/30` | `3.175845` | `7.805405` | PASS |
| **All contexts (`C0..C3`)** | `arm_b` | `C0..C3` | `q_S / q_L >= 2.0` | **`60/60`** | `2.289998` | `7.805405` | **`R1 = TRUE`** |
| **All contexts (`C0..C3`)** | `arm_a` | `C0..C3` | `q_S / q_L >= 2.0` | `0/60` (`0/30` native) | `0.922062` | `1.431566` | Contrast preserved |

### Retention of Separate Cross-Arm `B/A` Diagnostic Observation

The original cross-arm contrast `q(arm_b) / q(arm_a)` reported by the Architect is **preserved intact** and reclassified as an auxiliary cross-arm metric separate from binding `R1`:
- At `h_S = 1/30`: `B/A >= 2.0` holds in `15/15` (`C0`, `mean = 9.70x–18.16x`) and `15/15` (`C1`, `mean = 9.59x–17.51x`).
- At `h_L = 1/5`: `B/A >= 2.0` holds in `15/15` (`C0`, `mean = 3.43x–5.76x`) and `11/15` (`C1`: `seed=17` `2/5` mean `2.19x`, `seed=42` `5/5` mean `3.63x`, `seed=101` `4/5` mean `3.46x`).

---

## 2. Actual Fixtures, Serialized vs. Runtime Checks, and Existing Receipts

Per canonical DS guidance, the following implementation deviations are documented explicitly without retrospective claims or new forward calls:

1. **Actual Fixtures Executed (Zero Overclaim of Prescribed Variants):**
   - **Zero-step checks (`12` forwards):** Tested at anchor context (`p = 0.0`, prompts `battement_frappe`, `colossal_dragon` × `3` seeds × `2` arms -> `max_abs_delta_local = 0.0`, `12/12 PASS`), **not** at intermediate contexts (`p = 0.4`). Zero-step behavior at intermediate contexts is not claimed from these fixtures.
   - **Determinism repeat checks (`12` forwards):** Tested on `C1 / h_S` (`battement_frappe`, `colossal_dragon` × `3` seeds × `2` arms -> `delta_max_abs_diff = 0.0`, `pred_max_abs_diff = 0.0`, `12/12 PASS`), **not** on paired `C0/C1` repeat sets. `C0` repeat checks are not claimed as executed.
   - **Native parity checks (`60/60 PASS`):** Reused frozen `T056` `N5` trajectories verified against D1 native `C0, C1` `h_L = 1/5` (`max_abs_diff = 0.0`), mitigating narrow-fixture coverage for the core cells without constituting full procedural parity across all protocol variants.
2. **Serialized Outputs vs. Runtime Head/Rate Accounting:**
   - `arrays/t056_d1_raw_vectors_compact.npz` (`sha256: 37a744f13c4ceff6cef93ed413b924682fbe0d6253ad974c3d86270ed8c209b9`) serialized output `delta` vectors and reconstructed rate `r = delta / h`, rather than serializing separate raw regression head outputs and `pred_local` tensors.
   - Accordingly, exact `delta = h * rate` equality on loaded NPZ outputs is tautological whenever `rate` is reconstructed as `delta / h`, and does not substitute for unserialized raw-head inspection.
   - Raw NPZ vectors remain unverified independently by DS (Drive metadata SHA-256 matches receipt; PA may audit offline).
3. **Physical Call Accounting, Authorization Receipts, and Existing Figures:**
   - Physical forward ledger (`240` core + `12` zero-step + `12` repeats = `264 / 264` CPU forwards; `0` GPU, Prior, decoder, or protected-split calls) is recorded as aggregated counts and per-fixture test arrays in the already-existing receipts (rather than per-call execution logs):
     - `receipts/t056_d1_frozen_plan.json` (Owner CPU activation & zone authorization record, frozen step/prompt/context grid)
     - `receipts/t056_d1_budget_and_environment.json` (`264/264` forward ledger, CPU environment state)
     - `receipts/t056_d1_summary.json` (`routing_heuristics`, `parity_checks`, `zero_step_checks`, `repeat_checks`, `gram_cohorts`)
     - `receipts/t056_d1_contrasts.json` (`C0..C3` paired contrast distributions)
     - `receipts/t056_d1_figure_registry_entries.json` (canonical registry bindings)
   - Existing `F01–F04` SVG/PNG figures and figure registry entries are reused unchanged; no new figures are added for `R1 = TRUE` beyond the verification table in Section 1.
4. **Immutability Guarantee:** All `25` original package files listed in `SHA256SUMS.txt` (`sha256: b678f7d877899503141ef27b7cbc9827b5374ab78f2c5469a5068668cc5f37ca`), `STC_T056_D1_FROZEN_OPERATOR_RATE_HISTORY_REPORT_20261214.md` (`sha256: 58d8d4a2649d5dbcca88a2891eacc69357af19f0dd7ca520ff9ce8ce40949288`), and `BLIND_AUDIT.md` (`sha256: 0065fab8634b63e9beb5574f414dbd6b13523b62780ddad15b332064db2a4a9e`) remain completely untouched.
