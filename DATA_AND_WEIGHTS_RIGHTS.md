# Data, Weights & Media Redistribution Rights Status (`v3.0.0`)

- **Original Code, Configs, Docs & Diagrams (`src/`, `frozen_sources/`, `legacy_provenance/`, `tests/`, `docs/`, `examples/`):** **MIT License** (`LICENSE`, Copyright (c) 2024-2026 Mikhail Puzitskiy).
- **Curated Demonstration Media (`media/demos/*.gif`, `media/sheets/*.png`, `20` files = `13` GIFs + `7` matched sheets):** **CC BY 4.0** (`media/LICENSE_CC_BY_4_0.md`). Author research outputs generated locally with Apache-2.0 Kandinsky 2.2 weights (`9fc51ad5732afc5d031724219d22e6c42179c5a8` / `9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`) from author-written prompts; full SHA-256 provenance in `media/MEDIA_PROVENANCE.csv`.
- **Published Model Checkpoint (`https://huggingface.co/Mike030668/splitter-time-consistent`, `v3.0.0`):**
  - **`scratch_42` (`Apache-2.0`):** Trained from random initialization on author-generated synthetic `Splitter3D-Physics` (`S3P TRAIN`) only; publicly released on Hugging Face Hub.
  - **`frozen_a42` & `ft_42` (HELD — NOT PUBLICLY UPLOADED):** `frozen_a42` (`T053` Arm A, `TRAIN364` natural-video TGIF lineage) and `ft_42` (`T060-B1` fine-tune inheriting `frozen_a42` initialization) remain internal non-public candidates held pending documented upstream TGIF redistribution clearance.
- **Published Synthetic 3D Dataset (`https://huggingface.co/datasets/Mike030668/splitter3d-physics`, `v0.9.2-train-public`):**
  - Dataset videos, manifests, and metadata (`320` original `TRAIN` MP4 clips, `64` contrast groups, prospective text & typed scene/action conditions; zero model-specific embeddings): **CC BY 4.0**.
  - Sanitized `TRAIN`-only PyBullet reference generator (`generator_reference/`, `8` eligible `TRAIN` templates; not a certified exact reproduction pipeline for all 320 historical videos): **MIT License**.
- **Excluded / Never-Published Assets:** Upstream Kandinsky 2.2 weights (Apache-2.0, fetched separately by user), `500_1` / `TRAIN364` / `DEV50` natural-video embeddings, sealed evaluation splits (`DEV8`, `TEST8`, `RESERVE23`, `HELDOUT50`, `EXCLUDED13`), privileged simulator states (`state.jsonl`, `events.jsonl`), and retrospective `L1_BASIC_V1` text.
