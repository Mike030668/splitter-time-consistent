# Historical Research Lineage (Articles 1–3)

This repository continues a three-stage independent research program investigating whether a frozen text-to-image (T2I) diffusion model can be extended toward temporal / video generation by learning a lightweight neural transition operator inside its frozen prior latent space, without fine-tuning the image decoder.

---

## 1. Stage-by-Stage Progression

| Stage | Public Reference / Codebase | Core Formulation | Key Contribution & Limitation |
| --- | --- | --- | --- |
| **Article 1** | Early latent-trajectory feasibility exploration | Frozen T2I image-prior traversal | Demonstrated that smooth trajectories in frozen image-prior latent space decode into visually related frames under a fixed decoder seed, motivating learned latent operators. |
| **Article 2** | `Rotation_T2I_to_T2V` / `Rotation_train_Text2Image_2_task_Tex2Video` (`DualBranchSpliter`, DataStart talk: `https://youtu.be/K_zmw-swod8`) | **Change-supervised absolute next-state output** $\hat{z}_{t+1}$ (`[B, 1280]`) trained with change supervision on $(\hat{z}_{t+1} - z_t)$ | Showed that a lightweight operator can be trained decoder-free in frozen Kandinsky 2.2 latent space. **Architectural limitation:** output was an absolute state without an explicit step-size factor $h$, so zero-step identity ($\Delta = 0$ when $h=0$) was not guaranteed by construction. |
| **Article 3 (This Repository — `Splitter V3c`, OFL)** | `splitter-time-consistent` (`v3.0.0`, `T032`–`T061-B`) | **Explicit step-scaled local increment** $\Delta_t = h \cdot v_t$, $z_{t+1} = z_t + \alpha \Delta_t$, continuous normalized progress $p \in [0, 1]$, anchor-preserving history cap ($L \le 16$) | Enforces exact zero-step identity by construction, establishes reproducible CPU/GPU MLOps tooling, and conducts rigorous positive + negative empirical stress tests (`T053`–`T061-B`) exposing the CLIP-vs-unCLIP representation firewall and the distinction between visible pixel evolution and rigid 3D motion. |

---

## 2. Provenance Discipline

- **No Matched Comparative Superiority Claim:** Because Article 2 (`Rotation_T2I_to_T2V`) and Article 3 (`Splitter V3c`) were evaluated under different training corpora, splits, and experimental protocols, this repository documents the architectural evolution as **provenance lineage only** (`D01_historical_vs_v3_output.png`) — **not** as a matched head-to-head quantitative superiority claim over the historical codebase.
- **Legacy Provenance Records:** Sanitized historical provenance notes from Publication Candidate V1/V2 are preserved in `legacy_provenance/`.
