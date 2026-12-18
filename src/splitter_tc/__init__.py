"""Splitter Time-Consistent (OFL / Splitter V3c) reusable MLOps package."""

from splitter_tc.config import (
    DecodeConfig,
    RolloutConfig,
    SplitterV3cConfig,
    TrainConfig,
    build_run_manifest,
    load_json_config,
    resolve_device,
    set_deterministic_seed,
)
from splitter_tc.model import SplitterV3cModel
from splitter_tc.rollout import rollout_v3c_n_steps, schedule_coords_5tuple
from splitter_tc.s3p_loader import S3PTrainPublicLoader, SealedSplitViolationError

__version__ = "3.0.2"

__all__ = [
    "__version__",
    "DecodeConfig",
    "RolloutConfig",
    "SplitterV3cConfig",
    "TrainConfig",
    "SplitterV3cModel",
    "S3PTrainPublicLoader",
    "SealedSplitViolationError",
    "build_run_manifest",
    "load_json_config",
    "resolve_device",
    "rollout_v3c_n_steps",
    "schedule_coords_5tuple",
    "set_deterministic_seed",
]
