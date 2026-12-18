# Splitter Time-Consistent (`splitter-time-consistent`)

**[Русская версия / Russian README](README_RU.md)** · **[Full Visual Gallery](docs/visual_gallery.md)** · **[Architecture (`D02`)](docs/architecture.md)** · **[Training (`D03`)](docs/training_and_objectives.md)** · **[Inference & Rollout (`D04`/`D05`)](docs/inference_and_k22.md)** · **[Results (`T053`–`T061-B`)](docs/evaluation_and_results.md)** · **[Historical Lineage](docs/historical_lineage.md)** · **[Reproducibility](docs/reproducibility_and_mlops.md)**

> **Research Question & Constrained Contribution:** Can a decoder-free temporal latent operator (`Splitter V3c`, `6.29M` params) operating inside a frozen **Kandinsky 2.2** unCLIP image-prior latent space ($\mathbb{R}^{1280}$) generate coherent multi-step trajectories via explicit step-scaled local increments ($\Delta_t = h \cdot r_t$)? Rather than claiming novelty of autoregressive rollout or change-based training (both existed in Article 2), **Article 3 changes the scientific object** to an explicit rate-parameterized local increment operator with anchor-preserving causal history and multi-scale rollout diagnostics — reporting full **positive, mixed, ambiguous, and bounded-negative** empirical evidence across `T053`–`T061-B`.

---

## 1. System Overview & Method Evolution (`D04` & `D01`)

![D04 Standard vs Modified K22 Pipeline](docs/diagrams/D04_standard_vs_modified_k22_pipeline.png)

![D01 Method Evolution and Geometry](docs/diagrams/D01_historical_vs_v3_output.png)

- **Key Architectural Distinction:** `Splitter V3c` (`d_model=256`, **`6,288,129` total params**: `5,958,912` active in `mode="local"`, `329,217` inactive untrained in `anchor_direction_head` and `hybrid_gate`; **no RoPE**) predicts an unconstrained linear local rate $r_t$, explicitly scales it by normalized progress step $h = p_{\mathrm{dst}} - p_{\mathrm{src}}$ ($\Delta_t = h \cdot r_t$, **not** physical clock time), and applies a separate state update $z_{t+1} = z_t + \alpha \cdot \Delta_t$.
- **Structural Zero-Step Identity vs Stability:** $h = 0 \implies \Delta_t \equiv \mathbf{0}$ holds mathematically for any finite rate $r_t$; it is **not** a proof of long-horizon recursive stability or physical consistency.
- **Full Technical Diagrams (`300 DPI PNG`, editable SVG sources archived):** [`D01` Evolution](docs/diagrams/D01_historical_vs_v3_output.png) · [`D02` Exact V3c Architecture](docs/diagrams/D02_splitter_v3c_architecture.png) · [`D03` Decoder-Free Training](docs/diagrams/D03_teacher_forced_training_and_gradients.png) · [`D04` K22 System Integration](docs/diagrams/D04_standard_vs_modified_k22_pipeline.png) · [`D05` Recursive Rollout & History Cap](docs/diagrams/D05_recursive_rollout_and_history_cap.png) · [`D06` Empirical Interpretation](docs/diagrams/D06_empirical_interpretation_overview.png) · [`D07` S3P Dataset Construction](docs/diagrams/D07_s3p_dataset_construction.png) — indexed in [`docs/diagrams/DIAGRAM_REGISTRY.md`](docs/diagrams/DIAGRAM_REGISTRY.md).

---

## 2. Representative Visual Outcomes (Live Motion Preview + Compact Sheets — [Full 20-File Gallery](docs/visual_gallery.md))

To provide immediate motion visibility without loading all 13 heavy GIFs on the landing page, below is **one selected native `3100 ms` rollout from the publicly downloadable `scratch_42` checkpoint** (bounded-negative rigid-motion example) followed by **4 lightweight matched comparison sheets** across positive/tradeoff, disputed articulated motion, ambiguous rolling, and non-rigid re-painting outcomes. All **13 native GIFs + 7 sheets** (including public `scratch_42` vs `Static/Hold` sphere controls; pinned `kandinsky-community/kandinsky-2-2-prior` @ `9fc51ad5732afc5d031724219d22e6c42179c5a8`, `kandinsky-community/kandinsky-2-2-decoder` @ `9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`) are in [`docs/visual_gallery.md`](docs/visual_gallery.md).

| Live Native Motion Preview (`scratch_42` PUBLIC, `N30 = 31f`, `10 fps`) | Scientific Reading & Direct Links |
| :---: | --- |
| ![T061-B colored_cube scratch_42 native GIF](media/demos/t061_b_colored_cube_scratch_42_n30.gif) | **`T061-B` `colored_cube` (`scratch_42` Apache-2.0, `alpha=1.0`, `seed=8599`):** Visible pixel change (`3/3` arms) with **`0/3` rigid 3D motion** — outer cube silhouette/edges stay fixed while the yellow face re-paints red (omitted red top face in Prior anchor disclosed).<br>- [Open Full 20-File Native GIF Gallery](docs/visual_gallery.md)<br>- [Download `scratch_42` on Hugging Face](https://huggingface.co/Mike030668/splitter-time-consistent)<br>- [Browse `Splitter3D-Physics` (`TRAIN320`) Raw MP4s on Hugging Face](https://huggingface.co/datasets/Mike030668/splitter3d-physics) |

| Regime & Matched Preview (`PNG`) | Outcome Summary (Never Pooled Across Rubrics) |
| :---: | --- |
| ![T059-GAIN phoenix_monet sheet](media/sheets/t059_phoenix_monet_alpha1_vs_alpha2_sheet.png) | **1. Natural Scene Gain Tradeoff (`T059-GAIN` `phoenix_monet`, `Arm A`):** `alpha=2.0` ranked `#1` (stronger wing-spread motion; late-horizon drift), whereas `dog_grass` ranked `#1` at `alpha=1.0` — prompt-specific tradeoff (`6/6` DS CPU gates PASS). |
| ![T060-BF-F battement_frappe sheet](media/sheets/t060_battement_frappe_alpha1_vs_alpha2_sheet.png) | **2. Articulated Human Motion (`T060-BF-F` `battement_frappe`, `Arm A`):** Increased motion activity at `alpha=2.0`, lower single-rater coherence/continuity, exact target action not established, morphology disputed. |
| ![T061-B patterned_sphere sheet](media/sheets/t061_b_patterned_sphere_comparison_sheet.png) | **3. Landmark Rolling Sphere (`T061-B` `patterned_sphere`, 4-arm incl. `Static/Hold` & public `scratch_42`):** `3/3` neural visible change; **`2/3` ambiguous apparent motion** (`ft_42`, `scratch_42`), **`1/3` no rigid motion** (`frozen_a42`). |
| ![T061-B colored_cube sheet](media/sheets/t061_b_colored_cube_comparison_sheet.png) | **4. Landmark Rigid Cube (`T061-B` `colored_cube`, 4-arm incl. `Static/Hold` & public `scratch_42`):** **`3/3` visible change, `0/3` rigid 3D motion** — silhouette/edges stay fixed while the yellow face non-rigidly re-paints red (omitted red top face in Prior anchor disclosed). |

---

## 3. Quickstart & Public Hugging Face Releases (`scratch_42` & `Splitter3D-Physics`)

- **Public Model Checkpoint (`Apache-2.0`, `scratch_42` ONLY):** [`https://huggingface.co/Mike030668/splitter-time-consistent`](https://huggingface.co/Mike030668/splitter-time-consistent) (`S3P TRAIN`-only synthetic checkpoint; `frozen_a42` and `ft_42` are **held internally** pending TGIF redistribution clearance).
- **Public Raw 3D Synthetic Dataset (`CC BY 4.0` data / `MIT` 8-template reference generator):** [`https://huggingface.co/datasets/Mike030668/splitter3d-physics`](https://huggingface.co/datasets/Mike030668/splitter3d-physics) (`320` original `TRAIN` MP4s, `64` whole contrast groups, `0` embeddings, `0` sealed `dev`/`test` splits — see [`D07`](docs/diagrams/D07_s3p_dataset_construction.png)).

```bash
pip install -e .          # CPU base package (PyTorch, NumPy, Pillow, safetensors)
pip install -e ".[hf]"    # + huggingface_hub to fetch public scratch_42
splitter-tc check-env && splitter-tc rollout --config configs/v3c_rollout_smoke.json
```

```python
import torch
from huggingface_hub import snapshot_download
from splitter_tc import SplitterV3cModel, rollout_v3c_n_steps

local_dir = snapshot_download("Mike030668/splitter-time-consistent")
model = SplitterV3cModel.from_pretrained(f"{local_dir}/scratch_42")  # custom API, not AutoModel

z0 = torch.randn(1, 1280)
text_h = torch.randn(1, 77, 1280)
out = rollout_v3c_n_steps(model=model, anchor_latent=z0, text_hidden_states=text_h, n_steps=30, alpha=1.0)
print(out["trajectory"].shape, out["metrics"]["max_state_norm"])  # (31, 1280)
```

> **Wrapper Scope Note:** `src/splitter_tc/train.py` (`run_synthetic_training_smoke`) is a CPU/CI smoke wrapper and `src/splitter_tc/k22_adapter.py` (`Kandinsky22PinnedAdapter.decode_trajectory_to_pngs`) is a decode-only wrapper; exact frozen Article 3 trainers and experimental runners reside in `frozen_sources/`.

---

## 4. Empirical Interpretation (`D06`) & Key Limitations

![D06 Empirical Interpretation Overview](docs/diagrams/D06_empirical_interpretation_overview.png)

1. **Representation Firewall:** CLIP Vision differences $E_{t+1} - E_t$ shifted onto a K22 Prior anchor $z_0$ ($\|z_0 - E_0\|_2 \approx 38.46$ on `S3P`) are a proxy, not unCLIP ground truth; zero decoder calls occur during training (`D03`).
2. **Bounded Decoupling (`T060-B1` & `T061-B`):** On `S3P Probe40` (`prefix_warm_k30`, `SL1 beta=1.0`), `0/6` trained runs beat the static `Hold` baseline (`0.035077` vs `Scratch 0.045964–0.051998`, `FT 0.049039–0.050069`, `Frozen 0.126308`). In `T061-B`, visible pixel change (`3/3`) does **not** prove rigid 3D motion (`0/3` on `colored_cube`, `2/3` ambiguous on `patterned_sphere`).
3. **Sealed Protected Splits:** `DEV8`, `TEST8`, `RESERVE23`, `HELDOUT50`, and `EXCLUDED13` are strictly excluded from training, evaluation scripts, and public releases.

---

## 5. Verification, Licensing & Citation

```bash
python -m compileall -q src tests frozen_sources
python -m unittest discover -s tests -v
```

- **Code, Configs, Docs & Diagrams:** [`LICENSE`](LICENSE) (**MIT**) | **Curated Demonstration Media (`media/`):** [`media/LICENSE_CC_BY_4_0.md`](media/LICENSE_CC_BY_4_0.md) (**CC BY 4.0**)
- See [`CLAIM_TO_ARTIFACT_MAP.md`](CLAIM_TO_ARTIFACT_MAP.md), [`REPRODUCTION_MATRIX.md`](REPRODUCTION_MATRIX.md), [`DATA_AND_WEIGHTS_RIGHTS.md`](DATA_AND_WEIGHTS_RIGHTS.md), [`THIRD_PARTY_NOTICES_AND_RIGHTS.md`](THIRD_PARTY_NOTICES_AND_RIGHTS.md), [`CITATION.cff`](CITATION.cff), and [`SECURITY.md`](SECURITY.md).
