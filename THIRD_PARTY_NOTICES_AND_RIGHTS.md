# Third-Party Licenses, Notices & Asset Rights Audit (`v3.0.0`)

- **Project Code (`LICENSE`):** **MIT License** (Copyright (c) 2024-2026 Mikhail Puzitskiy). Applies ONLY to original project code, configurations, documentation, and diagrams.
- **Curated Demonstration Media (`media/LICENSE_CC_BY_4_0.md`):** **CC BY 4.0** (attribution to author and upstream Apache-2.0 Kandinsky 2.2 decoder).
- **Third-Party Runtime Dependencies (Installed Separately via Package Index):**
  - `PyTorch` (`torch>=2.4.0`): BSD-3-Clause
  - `NumPy` (`numpy>=1.26.0`): BSD-3-Clause
  - `Pillow` (`pillow>=10.0.0`): MIT-CMU
  - `safetensors` (`safetensors>=0.4.0`): Apache-2.0
  - Optional GPU/HF extras: `diffusers`, `transformers`, `accelerate`, `huggingface-hub`: Apache-2.0
- **Upstream Pretrained Models (Never Bundled):**
  - `kandinsky-community/kandinsky-2-2-prior` (`9fc51ad5732afc5d031724219d22e6c42179c5a8`) & `kandinsky-community/kandinsky-2-2-decoder` (`9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`): Apache-2.0.
  - `laion/CLIP-ViT-bigG-14-laion2B-39B-b160k`: MIT.
- **External / Held Assets Excluded From Public GitHub & Hub:**
  - `500_1` / TGIF-derived `TRAIN364` / `DEV50` embeddings and sealed splits (`RESERVE23`, `HELDOUT50`, `EXCLUDED13`, `S3P DEV8/TEST8`).
  - Held checkpoints `frozen_a42` and `ft_42` (internal candidates only pending TGIF clearance; only synthetic-only `scratch_42` is published under Apache-2.0 at `https://huggingface.co/Mike030668/splitter-time-consistent`).
