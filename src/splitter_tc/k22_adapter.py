"""Pinned upstream Kandinsky 2.2 Prior/Decoder adapter (zero bundled third-party weights)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from splitter_tc.config import DecodeConfig, resolve_device


class Kandinsky22PinnedAdapter:
    """Adapter for frozen Kandinsky 2.2 Prior & Decoder using pinned upstream Hugging Face revisions.

    Third-party Kandinsky 2.2 weights are NEVER bundled in this repository; users download them
    directly from `kandinsky-community/*` under the upstream Apache-2.0 license.
    Hardware prerequisite: CUDA GPU with >= 8 GiB free VRAM (FP16, 768x768).
    """

    def __init__(self, config: DecodeConfig = DecodeConfig(), *, local_files_only: bool = False):
        self.config = config
        self.local_files_only = bool(local_files_only)

    def decode_trajectory_to_pngs(
        self,
        *,
        trajectory: np.ndarray,
        negative_image_embeds: np.ndarray,
        out_dir: Path,
        device: str = "cuda",
    ) -> list[Path]:
        dev = resolve_device(device, is_training=False)
        from diffusers import KandinskyV22Pipeline

        pipe = KandinskyV22Pipeline.from_pretrained(
            self.config.decoder_repo_id,
            revision=self.config.decoder_revision,
            torch_dtype=torch.float16 if self.config.dtype == "float16" else torch.float32,
            local_files_only=self.local_files_only,
        ).to(dev)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        neg_t = torch.from_numpy(np.asarray(negative_image_embeds, dtype=np.float16)).to(dev)

        written: list[Path] = []
        for idx in range(int(trajectory.shape[0])):
            emb_t = torch.from_numpy(np.asarray(trajectory[idx], dtype=np.float16).reshape(1, 1280)).to(dev)
            gen = torch.Generator(device=dev).manual_seed(int(self.config.seed))
            with torch.no_grad():
                img = pipe(
                    image_embeds=emb_t,
                    negative_image_embeds=neg_t,
                    height=int(self.config.height),
                    width=int(self.config.width),
                    num_inference_steps=int(self.config.num_inference_steps),
                    guidance_scale=float(self.config.guidance_scale),
                    generator=gen,
                ).images[0].convert("RGB")
            p = out_dir / f"frame_{idx:02d}.png"
            img.save(p, format="PNG")
            written.append(p)
        return written
