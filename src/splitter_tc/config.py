"""Typed configuration schemas, deterministic seeding, fail-closed device policy, and run manifests."""
from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


@dataclass(frozen=True)
class SplitterV3cConfig:
    """Configuration for the 80-key Splitter V3c latent operator."""

    arch_variant: str = "v3c"
    latent_dim: int = 1280
    text_dim: int = 1280
    d_model: int = 256
    num_heads: int = 8
    num_trajectory_layers: int = 2
    ff_mult: int = 4
    dropout: float = 0.0
    fourier_features: int = 16
    transition_hidden_dim: int = 128
    history_cap: int = 16
    active_head: str = "local_direction_head"
    inactive_heads: tuple[str, ...] = ("anchor_direction_head", "hybrid_gate")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["inactive_heads"] = list(self.inactive_heads)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SplitterV3cConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "inactive_heads" in valid and isinstance(valid["inactive_heads"], list):
            valid["inactive_heads"] = tuple(valid["inactive_heads"])
        return cls(**valid)


@dataclass(frozen=True)
class RolloutConfig:
    n_steps: int = 30
    alpha: float = 1.0
    history_cap: int = 16
    seed: int = 42
    device: str = "cpu"
    synthetic_smoke: bool = False


@dataclass(frozen=True)
class TrainConfig:
    updates: int = 1024
    batch_size: int = 16
    lr: float = 3e-5
    loss: str = "smooth_l1"
    huber_beta: float = 0.05
    dir_weight: float = 0.0
    mag_weight: float = 0.0
    mag_loss_mode: str = "none"
    eps: float = 1e-6
    target_zero_threshold: float = 1e-6
    seed: int = 42
    device: str = "cuda"
    allow_cpu_fallback_for_training: bool = False


@dataclass(frozen=True)
class DecodeConfig:
    prior_repo_id: str = "kandinsky-community/kandinsky-2-2-prior"
    prior_revision: str = "9fc51ad5732afc5d031724219d22e6c42179c5a8"
    decoder_repo_id: str = "kandinsky-community/kandinsky-2-2-decoder"
    decoder_revision: str = "9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3"
    seed: int = 8599
    height: int = 768
    width: int = 768
    num_inference_steps: int = 50
    guidance_scale: float = 4.0
    dtype: str = "float16"
    latent_modification_policy: str = "ZERO_NORMALIZATION_ZERO_CLIPPING_ZERO_MODIFICATION"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_json_config(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def set_deterministic_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(
    requested: str,
    *,
    is_training: bool = False,
    allow_cpu_fallback_for_training: bool = False,
) -> torch.device:
    """Explicit device policy: NEVER silently fall back from CUDA to CPU for training."""
    req = str(requested).strip().lower()
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(req)
        if is_training and not allow_cpu_fallback_for_training:
            raise RuntimeError(
                f"CUDA device {requested!r} requested for training, but CUDA is unavailable. "
                "Silent GPU-to-CPU fallback is disabled by policy."
            )
        if not is_training:
            raise RuntimeError(
                f"CUDA device {requested!r} requested, but CUDA is unavailable. "
                "Pass --device cpu explicitly for CPU execution."
            )
        return torch.device("cpu")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device specification: {requested!r}")


def _detect_git_sha(repo_root: Path | None = None) -> str:
    try:
        cp = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            capture_output=True,
            text=True,
            check=False,
        )
        if cp.returncode == 0 and cp.stdout.strip():
            return cp.stdout.strip()
    except Exception:
        pass
    return "UNKNOWN_NON_GIT_INSTALL"


def build_run_manifest(
    *,
    command: str,
    config: Mapping[str, Any],
    seed: int,
    device: str,
    data_revision: str = "SYNTHETIC_OR_NONE",
    artifact_sha256s: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Emit a structured, reproducible run manifest with zero private host paths."""
    return {
        "schema": "splitter-tc-run-manifest-v1",
        "generated_at_utc": utc_now_iso(),
        "command": command,
        "git_sha": _detect_git_sha(repo_root),
        "config_sha256": sha256_json(config),
        "data_revision": data_revision,
        "seed": int(seed),
        "device": str(device),
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "artifact_sha256s": dict(artifact_sha256s or {}),
    }
