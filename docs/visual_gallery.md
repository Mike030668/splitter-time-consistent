# Full Visual Gallery (20 Cleared Native K22 Demonstrations & Matched Comparison Sheets)

All **20** media files below (`13` native `3100 ms` GIFs + `7` matched equal-progress comparison sheets) are licensed under **CC BY 4.0** ([`media/LICENSE_CC_BY_4_0.md`](../media/LICENSE_CC_BY_4_0.md)) with full per-file SHA-256 provenance recorded in [`media/MEDIA_PROVENANCE.csv`](../media/MEDIA_PROVENANCE.csv). Every rollout uses pinned Kandinsky 2.2 (`kandinsky-community/kandinsky-2-2-prior` @ `9fc51ad5732afc5d031724219d22e6c42179c5a8`, `kandinsky-community/kandinsky-2-2-decoder` @ `9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`, `FP16`, `50` decoder steps, `cfg=4.0`, `seed=8599`, fixed `init_latents` & `negative_image_embeds`, `10 fps`, **zero interpolation, zero optical-flow smoothing, zero latent clipping**).

> **Rights Note:** Public Hugging Face weights include **`scratch_42` ONLY** (`Apache-2.0`). `Arm A` (`frozen_a42`) and `FT42` outputs shown below are read-only research evidence from `T059-GAIN`, `T060-BF-F`, `T061`, and `T061-B`; their weights remain held internally pending TGIF redistribution clearance.

## 1. Matched Step-Gain Pairs (`alpha=1.0` vs `alpha=2.0`, Same Prompt & Anchor)

| Prompt & Empirical Reading | `alpha = 1.0` Native GIF (`31f`) | `alpha = 2.0` Native GIF (`31f`) | Matched Sheet |
| --- | :---: | :---: | :---: |
| **`T059-GAIN` `phoenix_monet`**<br>`alpha=2.0` ranked `#1` (stronger wing-spread motion; late-horizon scale/tail drift) | ![phoenix_monet alpha=1](../media/demos/t059_phoenix_monet_arm_a_alpha1_n30.gif) | ![phoenix_monet alpha=2](../media/demos/t059_phoenix_monet_arm_a_alpha2_n30.gif) | [Matched Sheet](../media/sheets/t059_phoenix_monet_alpha1_vs_alpha2_sheet.png) |
| **`T059-GAIN` `dog_grass`**<br>`alpha=1.0` ranked `#1` (`alpha=2.0` showed earlier scale/grass drift — prompt-specific tradeoff) | ![dog_grass alpha=1](../media/demos/t059_dog_grass_arm_a_alpha1_n30.gif) | ![dog_grass alpha=2](../media/demos/t059_dog_grass_arm_a_alpha2_n30.gif) | [Matched Sheet](../media/sheets/t059_dog_grass_alpha1_vs_alpha2_sheet.png) |
| **`T060-BF-F` `battement_frappe`**<br>Increased activity at `alpha=2.0`, lower single-rater coherence/continuity, exact target action not established, morphology disputed | ![battement_frappe alpha=1](../media/demos/t060_battement_frappe_arm_a_alpha1_n30.gif) | ![battement_frappe alpha=2](../media/demos/t060_battement_frappe_arm_a_alpha2_n30.gif) | [Matched Sheet](../media/sheets/t060_battement_frappe_alpha1_vs_alpha2_sheet.png) |

## 2. Synthetic Primitive Transfer Diagnostics (`T061` & `T061-B`, `alpha=1.0`)

| `T061` `sphere_translate` (`FT42`, native `31f`) | `T061-B` `patterned_sphere` (`FT42`, native `31f`) | `T061-B` `colored_cube` (`Scratch42` PUBLIC, native `31f`) |
| :---: | :---: | :---: |
| ![T061 sphere_translate FT42](../media/demos/t061_sphere_translate_ft_42_n30.gif) | ![T061-B patterned_sphere FT42](../media/demos/t061_b_patterned_sphere_ft_42_n30.gif) | ![T061-B colored_cube Scratch42](../media/demos/t061_b_colored_cube_scratch_42_n30.gif) |
| Bounded negative translation (`0/3` neural; optical rotation/specular ambiguity) | `3/3` visible change; `2/3` ambiguous apparent motion, `1/3` no rigid motion | `3/3` visible change, `0/3` rigid motion (silhouette fixed; yellow-to-red face re-painting) |

### 2b. Public `scratch_42` vs `Static/Hold` Sphere Controls (`T061` & `T061-B`, `CC BY 4.0`)

| Prompt & Empirical Reading | Public `scratch_42` Native GIF (`31f`) | Matched `Static/Hold` Control (`ord00`) |
| --- | :---: | :---: |
| **`T061` `sphere_translate`**<br>`0/3` neural requested translation (bounded negative; shrinkage/depth/specular drift; `Static/Hold` excluded from neural denominators) | ![T061 sphere_translate scratch_42](../media/demos/t061_sphere_translate_scratch_42_n30.gif) | ![T061 sphere_translate Static/Hold](../media/demos/t061_sphere_translate_static_hold_n30.gif) |
| **`T061-B` `patterned_sphere`**<br>Visible change; rated **`AMBIGUOUS`** apparent motion under verbatim `T058` rubric (`Static/Hold` verified static) | ![T061-B patterned_sphere scratch_42](../media/demos/t061_b_patterned_sphere_scratch_42_n30.gif) | ![T061-B patterned_sphere Static/Hold](../media/demos/t061_b_patterned_sphere_static_hold_n30.gif) |

### Matched 4-Arm Control Comparison Sheets (`Static/Hold`, `Frozen A42`, `FT42`, `Scratch42`)
- [`t061_sphere_translate_comparison_sheet.png`](../media/sheets/t061_sphere_translate_comparison_sheet.png) (native N30 milestones)
- [`t061_sphere_interact_comparison_sheet.png`](../media/sheets/t061_sphere_interact_comparison_sheet.png) (layout-limited **sparse 6-frame** evaluation; `0` native GIFs)
- [`t061_b_patterned_sphere_comparison_sheet.png`](../media/sheets/t061_b_patterned_sphere_comparison_sheet.png) (native N30 milestones)
- [`t061_b_colored_cube_comparison_sheet.png`](../media/sheets/t061_b_colored_cube_comparison_sheet.png) (native N30 milestones)
