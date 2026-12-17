# Splitter Time-Consistent (`splitter-time-consistent` v3.0.0)

**[Русская версия / Russian README](README_RU.md)** · **[Architecture](docs/architecture.md)** · **[Math & Firewall](docs/math_and_firewall.md)** · **[Training](docs/training_and_objectives.md)** · **[Inference & K22](docs/inference_and_k22.md)** · **[Results (`T053`–`T061-B`)](docs/evaluation_and_results.md)** · **[Reproducibility & MLOps](docs/reproducibility_and_mlops.md)** · **[Historical Lineage](docs/historical_lineage.md)**

> **Operator Field Learning (OFL)** — A modular, reproducible PyTorch research package and MLOps repository studying **decoder-free temporal latent operators (`Splitter V3c`)** operating in the frozen **Kandinsky 2.2** image-prior latent space ($\mathbb{R}^{1280}$) with explicit step-scaled local increments ($\Delta_t = h \cdot v_t$), structural zero-step identity, and full positive, mixed, ambiguous, and negative empirical evidence from `T053` through `T061-B`.

---

## 1. Selected Visual Demonstrations (Matched Same-Prompt Pairs & Native K22 Outputs, `N=30`, `3100 ms`)

The demonstrations below are **selected representative native `768x768` Kandinsky 2.2 Decoder rollouts** (`kandinsky-community/kandinsky-2-2-prior` @ `9fc51ad5732afc5d031724219d22e6c42179c5a8`, `kandinsky-community/kandinsky-2-2-decoder` @ `9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`, `FP16`, `50` decoder steps, `25` prior steps, `guidance_scale=4.0`, `seed=8599`, fixed `init_latents` and `negative_image_embeds`, `10 fps`, **zero interpolation, zero optical-flow smoothing, zero latent clipping**). Full per-file SHA-256 provenance for all **16** media files (`9` GIFs + `7` matched sheets) is recorded in [`media/MEDIA_PROVENANCE.csv`](media/MEDIA_PROVENANCE.csv).

### 1.1 Matched Gain Comparisons (`alpha=1.0` vs `alpha=2.0` on the Same Prompt)

To avoid invalid cross-scene comparisons, every gain illustration below pairs `alpha=1.0` and `alpha=2.0` on the **exact same prompt, anchor, and decoder seed**:

| Prompt & Outcome | `alpha = 1.0` Native GIF | `alpha = 2.0` Native GIF | Matched Equal-Progress Sheet |
| --- | :---: | :---: | :---: |
| **`T059-GAIN` `phoenix_monet`**<br>(`alpha=2.0` ranked `#1`: stronger wing-spread motion; late-horizon scale/tail drift) | ![phoenix_monet alpha=1](media/demos/t059_phoenix_monet_arm_a_alpha1_n30.gif) | ![phoenix_monet alpha=2](media/demos/t059_phoenix_monet_arm_a_alpha2_n30.gif) | [Matched Sheet](media/sheets/t059_phoenix_monet_alpha1_vs_alpha2_sheet.png) |
| **`T059-GAIN` `dog_grass`**<br>(`alpha=1.0` ranked `#1`: `alpha=2.0` showed earlier late-horizon scale/grass drift — prompt-specific tradeoff) | ![dog_grass alpha=1](media/demos/t059_dog_grass_arm_a_alpha1_n30.gif) | ![dog_grass alpha=2](media/demos/t059_dog_grass_arm_a_alpha2_n30.gif) | [Matched Sheet](media/sheets/t059_dog_grass_alpha1_vs_alpha2_sheet.png) |
| **`T060-BF-F` `battement_frappe`**<br>(Increased activity at `alpha=2.0`, lower coherence/continuity, exact target action not established, morphology disputed) | ![battement_frappe alpha=1](media/demos/t060_battement_frappe_arm_a_alpha1_n30.gif) | ![battement_frappe alpha=2](media/demos/t060_battement_frappe_arm_a_alpha2_n30.gif) | [Matched Sheet](media/sheets/t060_battement_frappe_alpha1_vs_alpha2_sheet.png) |

### 1.2 Selected Synthetic Primitive Transfer Diagnostics (`T061` & `T061-B`, `alpha=1.0`)

| Synthetic Primitive Translation (`T061`, `sphere_translate`, `FT42`) | Landmark Patterned Sphere (`T061-B`, `patterned_sphere`, `FT42`) | Landmark Colored Cube (`T061-B`, `colored_cube`, `Scratch42`) |
| :---: | :---: | :---: |
| ![T061 sphere_translate FT42](media/demos/t061_sphere_translate_ft_42_n30.gif) | ![T061-B patterned_sphere FT42](media/demos/t061_b_patterned_sphere_ft_42_n30.gif) | ![T061-B colored_cube Scratch42](media/demos/t061_b_colored_cube_scratch_42_n30.gif) |
| **Bounded negative translation** (`0/3` neural; optical rotation/specular ambiguity) | **Visible change (`3/3`), ambiguous apparent motion (`2/3` ambiguous, `1/3` no rigid motion)** | **Visible change (`3/3`), `0/3` rigid motion** (approximate silhouette/edges preserved; face-color re-painting) |

Matched 4-arm control comparison sheets (`Static/Hold`, `Frozen A42`, `FT42`, `Scratch42`):
- [`media/sheets/t061_sphere_translate_comparison_sheet.png`](media/sheets/t061_sphere_translate_comparison_sheet.png) · [`media/sheets/t061_sphere_interact_comparison_sheet.png`](media/sheets/t061_sphere_interact_comparison_sheet.png) (layout-limited sparse) · [`media/sheets/t061_b_patterned_sphere_comparison_sheet.png`](media/sheets/t061_b_patterned_sphere_comparison_sheet.png) · [`media/sheets/t061_b_colored_cube_comparison_sheet.png`](media/sheets/t061_b_colored_cube_comparison_sheet.png)

---

## 2. Core Idea & `Splitter V3c` Architecture

![Splitter V3c Architecture](docs/diagrams/D02_splitter_v3c_architecture.svg)

Given a one-time frozen K22 Prior anchor $z_0 \in \mathbb{R}^{1280}$, current latent state $z_t \in \mathbb{R}^{1280}$, anchor-preserving capped causal history $H_t \in \mathbb{R}^{L \times 1280}$ ($L \le 16$, using raw 1st and 2nd finite differences — not divided by $\Delta p$ or time), CLIP text hidden states $T \in \mathbb{R}^{77 \times 1280}$, and 5-tuple transition descriptor $c_5 = (h, p_{\mathrm{dst}}, p_{\mathrm{src}}, p_{\mathrm{dst}}, |h|)$ over normalized progress $p \in [0, 1]$ ($h = p_{\mathrm{dst}} - p_{\mathrm{src}}$, **not** physical clock time):

$$\Delta_t = h \cdot f_\theta(z_0, z_t, H_t, T, c_5), \qquad z_{t+1} = z_t + \alpha \cdot \Delta_t$$

- **Exact Parameter Counts:** **`6,288,129` total** (`5,958,912` active in canonical `mode="local"`; `329,217` inactive and untrained in `anchor_direction_head` and `hybrid_gate`). No RoPE is used in `V3c`.
- **Structural Zero-Step Identity vs Stability:** $h = 0 \implies \Delta_t \equiv \mathbf{0}$ structurally for any finite rate output $v_t$; this is distinct from multi-step closed-loop recursive stability.
- **Checked Tensor Parity vs Behavioral Equivalence:** `src/splitter_tc/model.py` (`SplitterV3cModel`) matches `frozen_sources/stc_stage_a_t032_v3_ladder_core_v1.py` with **`0.0` `max_abs_diff`** across all 80 state-dict keys on tested synthetic forward inputs (distinct from full cross-environment behavioral equivalence).
- **Zero Decoder Calls During Training:** `T053` trains with `SmoothL1` ($\beta=0.05$; Arm B adds $0.25\,\mathcal{L}_{\mathrm{dir}} + 0.10\,\mathcal{L}_{\mathrm{mag}}$ using squared stabilized log-norm differences with $\epsilon=10^{-6}$ and target-only nonzero mask; `512` shared + AdamW reset + `3584` branched updates); `T060-B1` uses `SL1_BETA = 1.0`. See [`docs/training_and_objectives.md`](docs/training_and_objectives.md) and [`docs/math_and_firewall.md`](docs/math_and_firewall.md).

All 5 editable `SVG + PNG` technical diagrams (`D01`–`D05`) are indexed in [`docs/diagrams/DIAGRAM_REGISTRY.md`](docs/diagrams/DIAGRAM_REGISTRY.md).

---

## 3. Quickstart (CPU Install, CLI & Python API)

### Install
```bash
pip install -e .          # CPU base package (PyTorch, NumPy, Pillow, safetensors)
pip install -e ".[dev]"   # + pytest / dev tooling
pip install -e ".[gpu]"   # + diffusers / transformers / accelerate for K22 decoding
pip install -e ".[hf]"    # + huggingface_hub
```

### CLI (`splitter-tc`)
```bash
splitter-tc check-env
splitter-tc validate-config --config configs/v3c_rollout_smoke.json
splitter-tc rollout --config configs/v3c_rollout_smoke.json
```

### Python API (Standalone `safetensors` Checkpoint Loading)
```python
import torch
from splitter_tc import SplitterV3cConfig, SplitterV3cModel, rollout_v3c_n_steps

model = SplitterV3cModel(SplitterV3cConfig()).eval()
# Or load exported safetensors directory (custom splitter_tc API, not transformers.AutoModel):
# model = SplitterV3cModel.from_pretrained("path/to/scratch_42")

z0 = torch.randn(1, 1280)
text_h = torch.randn(1, 77, 1280)
text_mask = torch.ones(1, 77, dtype=torch.bool)

out = rollout_v3c_n_steps(
    model=model,
    anchor_latent=z0,
    text_hidden_states=text_h,
    text_valid_mask=text_mask,
    n_steps=30,
    alpha=1.0,
)
print(out["trajectory"].shape, out["metrics"]["max_state_norm"])  # (31, 1280)
```

> **Wrapper Scope Note:** `src/splitter_tc/train.py` (`run_synthetic_training_smoke`) is a synthetic smoke wrapper and `src/splitter_tc/k22_adapter.py` (`Kandinsky22PinnedAdapter.decode_trajectory_to_pngs`) is a decode-only wrapper; exact frozen Article 3 training and K22 experimental runners reside in `frozen_sources/`.

Interactive CPU-only walkthrough: [`examples/quickstart_synthetic_cpu.ipynb`](examples/quickstart_synthetic_cpu.ipynb).

---

## 4. Summary of Accepted Results (`T053` – `T061-B`)

Full metrics, errata, and scope boundaries are documented in [`docs/evaluation_and_results.md`](docs/evaluation_and_results.md) and [`CLAIM_TO_ARTIFACT_MAP.md`](CLAIM_TO_ARTIFACT_MAP.md). Visual rubrics across `T058` (`0–4`), `T059-GAIN` (`1–5`), `T061` (`1–5` 6-axis), and `T061-B` (`0–4` verbatim `T058`) are **kept strictly separate and never pooled**.

| Experiment | Core Finding | Accepted Status |
| --- | --- | --- |
| **`T053`** | `TRAIN364` (`512 + 3584` updates, `SmoothL1 beta=0.05`): Arm B (`+0.25 dir + 0.10 sq-log-norm`) reduced `log_norm_err` (`1.097 -> 0.508`) but worsened `SL1` (`0.335 -> 0.355`), `cos` CI included `0`, and induced recursive angular homogenization. | **Arm A canonical; 0 promotion** |
| **`T056-D1`** | Fixed-state descriptor sensitivity and step-17 eviction control ($\le 1.50\%$ Arm A, $\le 0.55\%$ Arm B); `R1` erratum preserved. | **Accepted with `R1` erratum** |
| **`T057-SAD`** | Auxiliary directional Arm C variant collapsed (`rank_G = 1.041–1.055`). | **Rejected** |
| **`T058-VIS`** | `148` logical frame slots (`142` unique states: `121` new PNGs + `2` repeat calls, `21` reused); 7-axis `0–4` arm-blind visual rubric established. | **Bounded visual feasibility** |
| **`T059-DIAG`** | Diagnosed angular common-mode dominance across prompts/seeds (`T059-DIAG-F01`, `F02`, `F03`); companion figure `T059-DIAG-F01B` plots **mean L2 distance and mean state norm ONLY** (2 panels). | **Accepted diagnostic** |
| **`T059-GAIN`** | Passed all `6/6` exact DS gates (`cross_cos = 0.5156 < 0.70`, `max_amp = 1.644x >= 1.35x`, `max_norm = 46.83 < 120.0`; `T059-GAIN-F01B` canonical, superseding `F01`). Prompt-specific tradeoff (`phoenix_monet` `#1` at `alpha=2.0`; `dog_grass` `#1` at `alpha=1.0`; `1–5` rubric not comparable to `T058`). | **Prompt-specific tradeoff (`GAIN_BOUNDED_ACCEPTED`)** |
| **`T060-B1`** | `S3P TRAIN` adaptation (`SL1_BETA=1.0`, not comparable to `T053` `beta=0.05`) on primary recursive endpoint `prefix_warm_k30` (`Probe40` group-macro `SmoothL1`): **`Hold = 0.035077`** vs `Frozen = 0.126308`, `FT = 0.049039–0.050069`, `Scratch = 0.045964–0.051998`. | **Bounded negative (`0/6` beat `Hold`; `FT` vs `Scratch` not established)** |
| **`T060-BF-F`** | Articulated ballet *battement frappé*: `5/5` applicable CPU screens (`1.6099x`); binding visual reading: increased activity at `alpha=2.0`, lower single-rater coherence/continuity, exact target action not established, morphology disputed. | **Bounded negative / disputed morphology** |
| **`T061`** | Generative transfer to K22 primitive scenes: `sphere_translate` **`0/3` neural** (bounded negative); `sphere_interact` **`0/3` neural** (layout-limited sparse); `Static/Hold` control excluded from neural denominators. Owner nonblind playback notes separated. | **Bounded negative / layout-limited** |
| **`T061-B`** | Landmark disambiguation (`2` Prior / `192` CPU / `184` K22 calls; verbatim `T058` 7-axis rubric): **`3/3` visible image change** in both scenarios; `patterned_sphere` (`2/3` ambiguous, `1/3` no rigid motion); `colored_cube` (`3/3` no rigid motion, approximate silhouette/edge preservation with non-rigid face-color re-painting; omitted red top face disclosed). | **Bounded negative for rigid motion (visible change != rigid 3D motion)** |

---

## 5. Key Scientific Limitations

1. **Representation Firewall:** CLIP Vision differences $E_{t+1} - E_t$ shifted onto a K22 Prior anchor $z_0$ ($\|z_0 - E_0\|_2 \approx 38.46$ on `S3P`) do not guarantee rigid 3D spatial motion inside the frozen K22 unCLIP decoder manifold.
2. **Visible Change vs Rigid Motion:** `T061-B` demonstrates that latent drift reliably triggers visible pixel changes, yet frequently manifests as texture fade or surface re-painting rather than rigid 3D translation/rotation. Factor entanglement remains a future hypothesis only, not a proven mechanism.
3. **Sealed Protected Splits:** `RESERVE23`, `HELDOUT50`, `EXCLUDED13`, and `S3P DEV8/TEST8` are strictly excluded from training, evaluation scripts, and public release packages.
4. **Upstream Weights Not Bundled:** Kandinsky 2.2 Prior (`9fc51ad5732afc5d031724219d22e6c42179c5a8`) and Decoder (`9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`) weights are upstream Apache-2.0 assets fetched separately from Hugging Face.

---

## 6. Hugging Face Releases & Historical Lineage

- **Public Hugging Face Releases (`Mike030668`):**
  - **Model Checkpoint (`Apache-2.0`):** `https://huggingface.co/Mike030668/splitter-time-consistent` (`v3.0.0`) — publishes the synthetic-only **`scratch_42`** checkpoint (`safetensors` + `config.json`, custom `splitter_tc` loader). Note: `frozen_a42` (`TRAIN364` natural-video lineage) and `ft_42` (initialized from `frozen_a42`) are **not** publicly uploaded pending upstream TGIF redistribution clearance.
  - **Raw 3D Synthetic Dataset (`CC BY 4.0` data / `MIT` reference generator):** `https://huggingface.co/datasets/Mike030668/splitter3d-physics` (`v0.9.2-train-public`) — publishes **`320` original `TRAIN` MP4 clips** (`64` contrast groups), prospective text/typed scene conditions, and a sanitized `TRAIN`-only PyBullet reference generator (`generator_reference/`, `0` model-specific embeddings, `0` sealed `dev`/`test` splits). *Disclosure:* the included eight-template reference generator is not a certified exact reproduction pipeline for all 320 historical videos.
- **Historical Lineage:** Continues Article 1–2 (`Rotation_T2I_to_T2V` / `DualBranchSpliter`, DataStart talk `https://youtu.be/K_zmw-swod8`) as documented architectural provenance only (not a matched comparative superiority claim) — see [`docs/historical_lineage.md`](docs/historical_lineage.md).

---

## 7. Verification, Licensing & Citation

```bash
python -m compileall -q src tests frozen_sources
python -m unittest discover -s tests -v
```

- **Code, Configs, Docs & Diagrams:** [`LICENSE`](LICENSE) (**MIT**)
- **Curated Demonstration Media (`media/`):** [`media/LICENSE_CC_BY_4_0.md`](media/LICENSE_CC_BY_4_0.md) (**CC BY 4.0**)
- See also [`CITATION.cff`](CITATION.cff), [`DATA_AND_WEIGHTS_RIGHTS.md`](DATA_AND_WEIGHTS_RIGHTS.md), [`THIRD_PARTY_NOTICES_AND_RIGHTS.md`](THIRD_PARTY_NOTICES_AND_RIGHTS.md), and [`SECURITY.md`](SECURITY.md).
