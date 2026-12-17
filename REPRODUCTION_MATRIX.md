# Reproduction Matrix (`v3.0.0`)

Machine-readable source: `REPRODUCTION_MATRIX.csv`.

1. **Tier 1 (Offline Synthetic & MLOps Package — Zero GPU, Zero Network):**
   - `python -m compileall -q src tests frozen_sources`
   - `python -m unittest discover -s tests -v` (verifies exact `0.0` 80-key parity, zero-step identity, `safetensors` roundtrip, anchor-preserving history cap, fail-closed training/S3P guards, and 52-script AST closure).
   - `splitter-tc check-env`, `splitter-tc validate-config`, `splitter-tc rollout --config configs/v3c_rollout_smoke.json`, and `examples/quickstart_synthetic_cpu.ipynb`.
2. **Tier 2 (Offline Recorded Figure & Diagram Regeneration — Zero GPU):**
   - `python docs/diagrams/generate_diagrams.py` regenerates `D01`–`D05` SVG/PNG diagrams deterministically.
   - `python frozen_sources/generate_stc_t059_diag_companion_f01b_v1.py --convergence-csv evidence_summaries/t059_diag_cross_prompt_convergence.csv --out-dir /tmp/regen_f01b` reproduces `T059-DIAG-F01B` from the included CSV.
3. **Tier 3 (Conditional Full GPU Training & K22 Decoding):**
   - Requires CUDA GPU, upstream Kandinsky 2.2 Prior (`9fc51ad5732afc5d031724219d22e6c42179c5a8`) and Decoder (`9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`) weights, and authorized training/checkpoint artifacts (`configs/*.template.json`). Protected splits (`RESERVE23`, `HELDOUT50`, `EXCLUDED13`, `S3P DEV8/TEST8`) remain strictly sealed.
