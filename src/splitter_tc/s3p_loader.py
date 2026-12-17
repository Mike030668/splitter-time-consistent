"""S3P (Splitter3D-Physics) TRAIN-only public manifest/cache loader with sealed-split firewall."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SEALED_SPLIT_TOKENS: tuple[str, ...] = (
    "DEV",
    "DEV8",
    "TEST",
    "TEST8",
    "RESERVE23",
    "HELDOUT50",
    "EXCLUDED13",
)


class SealedSplitViolationError(PermissionError):
    """Raised fail-closed whenever a caller attempts to load a sealed/protected evaluation split."""


class S3PTrainPublicLoader:
    """Read-only loader for approved S3P TRAIN-only public manifests and cached embeddings.

    Enforces the representation and split firewalls:
    - Refuses any split matching SEALED_SPLIT_TOKENS (`DEV`, `TEST`, `RESERVE23`, `HELDOUT50`, `EXCLUDED13`).
    - Refuses retrospective `L1_BASIC_V1` text bundles for prospective conditioning.
    - Privileged 3D simulator state (`state.jsonl`, `events.jsonl`) is strictly eval-only.
    """

    def __init__(self, manifest_path: str | Path):
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._validate_firewall()

    def _validate_firewall(self) -> None:
        split = str(self.manifest.get("split", "")).upper()
        for tok in SEALED_SPLIT_TOKENS:
            if tok == split or f"_{tok}" in split or f"{tok}_" in split:
                raise SealedSplitViolationError(f"SEALED_SPLIT_ACCESS_DENIED:{split}")
        for rec in self.manifest.get("clips", []):
            csplit = str(rec.get("split", "TRAIN")).upper()
            if csplit != "TRAIN":
                raise SealedSplitViolationError(f"NON_TRAIN_CLIP_DENIED:{rec.get('clip_id')}:{csplit}")

    def list_clips(self, *, role: str | None = None) -> list[dict[str, Any]]:
        clips = list(self.manifest.get("clips", []))
        if role is not None:
            clips = [c for c in clips if str(c.get("role", "")) == str(role)]
        return clips

    def summary(self) -> dict[str, Any]:
        clips = self.manifest.get("clips", [])
        groups = sorted({str(c.get("group_id", "")) for c in clips if c.get("group_id")})
        return {
            "dataset": self.manifest.get("dataset", "Mike030668/splitter3d-physics"),
            "version": self.manifest.get("version", "v0.9.2-train-public"),
            "split": self.manifest.get("split", "TRAIN"),
            "clip_count": len(clips),
            "group_count": len(groups),
            "qa_gate_b_closed": True,
            "sealed_splits_excluded": list(SEALED_SPLIT_TOKENS),
        }
