# Reproducibility, MLOps Packaging, CLI, and CI Verification

## 1. Installation Profiles

`pyproject.toml` defines a clean CPU-first Python package (`splitter-time-consistent == 3.0.0`) with optional extras:

```bash
# Base CPU package (architecture, rollout, config validation, safetensors, CLI)
pip install -e .

# Optional extras
pip install -e ".[dev]"   # pytest / developer tools
pip install -e ".[gpu]"   # diffusers / transformers / accelerate for K22 decoding
pip install -e ".[hf]"    # huggingface_hub upload/download utilities
```

## 2. CLI Commands (`splitter-tc`)

| Command | Mode | Description |
| --- | --- | --- |
| `splitter-tc check-env` | CPU | Prints Python/PyTorch/CUDA/safetensors/diffusers availability and version metadata. |
| `splitter-tc validate-config --config <path>` | CPU | Validates JSON experiment configs (`v3c_rollout_smoke.json`, `v3c_train_template.json`, `k22_decode_pinned.json`). |
| `splitter-tc rollout --config configs/v3c_rollout_smoke.json` | CPU / GPU | Runs closed-loop `Splitter V3c` rollout with zero-step identity and numerical bounds check (`||z||_2 < 120.0`). |
| `splitter-tc train --config configs/v3c_train_template.json` | GPU (fail-closed) | Runs decoder-free `SmoothL1` training; refuses silent CPU fallback unless `--allow-cpu-fallback` is explicitly set for synthetic smoke tests. |

## 3. Automated Verification Matrix

### Executed Locally & in GitHub Actions CI (`.github/workflows/ci.yml`)
1. **Bytecode compilation:** `python -m compileall -q src tests frozen_sources` (all `52` frozen scripts + package + tests).
2. **Unit & parity test suite (`tests/test_splitter_tc_mlops.py`):**
   - Exact **80-key `0.0` `max_abs_diff` parity** between `src/splitter_tc/model.py` (`SplitterV3cModel`) and `frozen_sources/stc_stage_a_t032_v3_ladder_core_v1.py`.
   - Exact zero-step identity (`h = 0 => delta == 0.0`).
   - Exact `safetensors` + `config.json` `save_pretrained` / `from_pretrained` roundtrip (`max_abs_diff == 0.0`).
   - Anchor-preserving history cap (`L <= 16`, index `0` always retains `z_0`).
   - Fail-closed training device policy (`resolve_device(..., allow_cpu_fallback_for_training=False)`).
   - Fail-closed `S3PTrainPublicLoader` rejection of sealed splits (`DEV`, `DEV8`, `TEST`, `TEST8`, `RESERVE23`, `HELDOUT50`, `EXCLUDED13`).
   - End-to-end synthetic CPU rollout and training smoke tests + CLI execution.
3. **Quickstart Notebook:** `examples/quickstart_synthetic_cpu.ipynb` executes end-to-end on CPU with zero GPU or network dependency.

### Conditional GPU / External-Weights Commands (Not Run in CPU CI)
- **Wrapper vs Frozen Experiment Scripts (`PA-V3-08`):** `src/splitter_tc/train.py` (`run_synthetic_training_smoke`) is a synthetic smoke-testing wrapper (not the full `T053` or `T060-B1` dataset trainer), and `src/splitter_tc/k22_adapter.py` (`Kandinsky22PinnedAdapter.decode_trajectory_to_pngs`) is a decode-only wrapper. Cite and use `frozen_sources/stc_stage_a_t053_full_trainer_core_v2.py` and the frozen runners in `frozen_sources/` for exact Article 3 experimental training and inference protocols.
- **Kandinsky 2.2 Decoding (`T058`/`T059-GAIN`/`T060-BF-F`/`T061`/`T061-B`):** Requires CUDA GPU (`>=16 GB` VRAM recommended for FP16 768x768), Hugging Face access to `kandinsky-community/kandinsky-2-2-prior` (`9fc51ad5732afc5d031724219d22e6c42179c5a8`) and `kandinsky-community/kandinsky-2-2-decoder` (`9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`), and pinned configs in `configs/`.
- **Post-Push Verification:** Fresh network `pip install`, live GitHub Actions CI, and anonymous public `git clone` are pending verification after separately approved public push.
- **Full `TRAIN364` / `S3P TRAIN` Training (`T053`/`T060-B1`):** Requires CUDA GPU and precomputed CLIP Vision + K22 Prior trajectory shards (see `DATA_AND_WEIGHTS_RIGHTS.md`).

## 4. Frozen Research Provenance (`frozen_sources/`)

All `52` frozen experiment and analysis scripts from `T032` through `T061-B` are preserved under `frozen_sources/` with SHA-256 provenance recorded in `frozen_sources/SOURCE_PROVENANCE_SHA256.json`. Any path sanitization applied for public release (such as replacing private default directory paths with the `STC_TASKS_ROOT` environment variable in `analyze_stc_t060_b1_results_v1.py`) is explicitly logged in `SOURCE_PROVENANCE_SHA256.json`.
