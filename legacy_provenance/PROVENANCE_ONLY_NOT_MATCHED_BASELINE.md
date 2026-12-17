# Legacy Provenance Notice (`DualBranchSpliter`)

- **Pinned Public Commit:** `a0eccc9cb15242ec5444f10acb0e8dba7a1c94f6` (`Rotation_T2I_to_T2V`, `build_models/dual_spliters.py`).
- **Status:** Structural provenance ONLY. Historical `Dual` / `CSA` / `W-train` mechanisms are **NOT** matched Stage-A baselines (different training data, direct absolute target prediction, trailing `LayerNorm(1)`, intra-sample `79`-token CSA without cross-frame mixing, and external `cosin_rotate` burn-in).
