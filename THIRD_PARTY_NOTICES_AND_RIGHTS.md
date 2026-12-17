# Third-Party Licenses, Notices & Asset Rights Audit (`v3.0.0-rc2`)

- **Project Code (`LICENSE`):** MIT License (Copyright (c) 2024-2026 Mikhail Puzitskiy). Applies ONLY to original project code, documentation, and diagrams; NOT an automatic license grant for third-party libraries, datasets, model weights, or generated media.
- **Third-Party Runtime Dependencies (Installed Separately via Package Index):**
  - `PyTorch` (`torch>=2.1`): BSD-3-Clause
  - `NumPy` (`numpy>=1.26`): BSD-3-Clause
  - `Pillow` (`Pillow>=10.0`): MIT-CMU
  - `safetensors` (`safetensors>=0.4`): Apache-2.0
  - Optional GPU/HF extras: `diffusers`, `transformers`, `accelerate`, `huggingface_hub`: Apache-2.0
- **Upstream Pretrained Models (Never Bundled):**
  - `kandinsky-community/kandinsky-2-2-prior` (pinned revision `9fc51ad5732afc5d031724219d22e6c42179c5a8`) & `kandinsky-community/kandinsky-2-2-decoder` (pinned revision `9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`): Apache-2.0 (fetched directly from Hugging Face by user when running optional K22 decoding).
  - `laion/CLIP-ViT-bigG-14-laion2B-39B-b160k` (CLIP Vision/Text encoder used during offline feature extraction): MIT.
- **External Assets Excluded From Git Repo:**
  - `500_1` / WebVid-derived `TRAIN364` / `DEV50` embeddings and sealed `RESERVE23` / `HELDOUT50` / `EXCLUDED13` splits.
  - Binary model checkpoints (`frozen_a42`, `ft_42`, `scratch_42` — staged separately for Hugging Face `Mike030668/splitter-time-consistent` with per-weight rights separation) and raw synthetic `S3P TRAIN320` video dataset (staged separately for `Mike030668/splitter3d-physics`).
