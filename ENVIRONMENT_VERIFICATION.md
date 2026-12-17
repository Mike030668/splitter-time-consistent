# Environment & Clean-Install Verification Status (`v3.0.0-rc2`)

- **Observed Runtime Snapshot:** Python `3.12.3`, Linux x86_64, `torch==2.11.0+cu128`, `numpy==2.5.4`, `Pillow==13.0.0`, `safetensors==0.8.0`.
- **Verified Offline CPU Checks (Executed Locally in Existing Environment):**
  - Editable package installation: `uv pip install --no-deps --no-build-isolation -e .`
  - Bytecode compilation: `python -m compileall -q src tests frozen_sources` (all `52` frozen scripts + package + tests).
  - Unit & parity tests: `python -m unittest discover -s tests -v` (`11/11` OK: checked `0.0` 80-key tensor parity on tested inputs, structural zero-step identity, `safetensors` roundtrip, anchor-preserving history cap, fail-closed training/S3P guards, CLI smoke).
  - Quickstart notebook: `examples/quickstart_synthetic_cpu.ipynb` executed end-to-end on CPU.
  - Clean `git bundle` clone readback verification in `/tmp` confirming fast-forward ancestry from remote `master` (`eb43b8c0909787b572b4f3d5d8faccfe0fc940df`) and full Git object/history zero-leak scan.
- **Honest Clean-Install & Post-Push Disclosure:** `requirements.lock` is a verified snapshot of the active isolated environment (zero local file URLs). Fresh network `pip install` from PyPI, live GitHub Actions CI (`.github/workflows/ci.yml`), and anonymous public `git clone` have **not** yet been executed and must be verified after separately approved public push. GPU training and K22 visual decoding paths are conditional on CUDA hardware and upstream Hugging Face weights.
