"""MLOps, exact 80-key parity, safetensors I/O, CLI, device policy, and S3P firewall tests (0 GPU)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "frozen_sources"))

import stc_stage_a_t032_v3_ladder_core_v1 as t032  # noqa: E402
from splitter_tc import (  # noqa: E402
    S3PTrainPublicLoader,
    SealedSplitViolationError,
    SplitterV3cConfig,
    SplitterV3cModel,
    TrainConfig,
    resolve_device,
    rollout_v3c_n_steps,
    set_deterministic_seed,
)
from splitter_tc.cli import main as cli_main  # noqa: E402
from splitter_tc.train import run_synthetic_training_smoke  # noqa: E402


class TestSplitterTCMLOps(unittest.TestCase):
    def test_01_exact_80_key_numerical_parity_with_frozen_t032(self) -> None:
        set_deterministic_seed(42)
        frozen = t032.build_v3_ladder_model("v3c", d_model=256).eval()
        modern = SplitterV3cModel(SplitterV3cConfig(d_model=256)).eval()

        self.assertEqual(len(frozen.state_dict()), 80)
        self.assertEqual(list(frozen.state_dict().keys()), list(modern.state_dict().keys()))
        modern.load_state_dict(frozen.state_dict(), strict=True)

        z0 = torch.randn(2, 1280)
        zc = z0 + 0.1 * torch.randn(2, 1280)
        hl = torch.stack([z0, zc], dim=1)
        hp = torch.tensor([[0.0, 0.2], [0.0, 0.2]], dtype=torch.float32)
        hm = torch.ones(2, 2, dtype=torch.bool)
        th = torch.randn(2, 77, 1280)
        tm = torch.ones(2, 77, dtype=torch.bool)
        tr = torch.tensor([[0.2, 0.4, 0.2, 0.4, 0.2]] * 2, dtype=torch.float32)

        with torch.no_grad():
            o_f = frozen(
                anchor_latent=z0, current_latent=zc, history_latents=hl, history_progress=hp,
                history_valid_mask=hm, text_hidden_states=th, text_valid_mask=tm, transition=tr, mode="local",
            )["delta_local"]
            o_m = modern(
                anchor_latent=z0, current_latent=zc, history_latents=hl, history_progress=hp,
                history_valid_mask=hm, text_hidden_states=th, text_valid_mask=tm, transition=tr, mode="local",
            )["delta_local"]
        self.assertEqual(float(torch.max(torch.abs(o_f - o_m)).item()), 0.0)

    def test_02_safetensors_save_and_from_pretrained_roundtrip(self) -> None:
        set_deterministic_seed(7)
        m1 = SplitterV3cModel(SplitterV3cConfig(d_model=64)).eval()
        z0 = torch.randn(1, 1280)
        th = torch.randn(1, 77, 1280)
        r1 = rollout_v3c_n_steps(model=m1, anchor_latent=z0, text_hidden_states=th, n_steps=5, alpha=1.0)
        with tempfile.TemporaryDirectory() as td:
            m1.save_pretrained(Path(td) / "ckpt")
            m2 = SplitterV3cModel.from_pretrained(Path(td) / "ckpt", device="cpu")
            r2 = rollout_v3c_n_steps(model=m2, anchor_latent=z0, text_hidden_states=th, n_steps=5, alpha=1.0)
        self.assertEqual(float(np.max(np.abs(r1["trajectory"] - r2["trajectory"]))), 0.0)

    def test_03_fail_closed_no_silent_gpu_to_cpu_training_fallback(self) -> None:
        with mock.patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                resolve_device("cuda", is_training=True, allow_cpu_fallback_for_training=False)

    def test_04_synthetic_cpu_training_smoke_and_cli(self) -> None:
        m = SplitterV3cModel(SplitterV3cConfig(d_model=64))
        res = run_synthetic_training_smoke(
            model=m,
            train_cfg=TrainConfig(updates=2, batch_size=2, lr=1e-4, device="cpu", seed=17),
        )
        self.assertEqual(res["updates_completed"], 2)
        self.assertEqual(res["device"], "cpu")
        self.assertEqual(cli_main(["check-env"]), 0)
        self.assertEqual(cli_main(["validate-config", "--config", str(REPO_ROOT / "configs/v3c_rollout_smoke.json")]), 0)
        with tempfile.TemporaryDirectory() as td:
            rc = cli_main(["rollout", "--config", str(REPO_ROOT / "configs/v3c_rollout_smoke.json"), "--out-dir", td])
            self.assertEqual(rc, 0)
            self.assertTrue((Path(td) / "trajectory.npy").is_file())
            self.assertTrue((Path(td) / "run_manifest.json").is_file())

    def test_05_s3p_sealed_split_firewall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "train.json"
            good.write_text(json.dumps({"dataset": "Mike030668/splitter3d-physics", "version": "v0.9.2-train-public", "split": "TRAIN", "clips": [{"clip_id": "s3p_0001", "group_id": "grp_001", "split": "TRAIN", "role": "base"}]}), encoding="utf-8")
            loader = S3PTrainPublicLoader(good)
            self.assertEqual(loader.summary()["clip_count"], 1)

            bad = Path(td) / "dev.json"
            bad.write_text(json.dumps({"split": "DEV8", "clips": []}), encoding="utf-8")
            with self.assertRaises(SealedSplitViolationError):
                S3PTrainPublicLoader(bad)

            bad_clip = Path(td) / "mixed.json"
            bad_clip.write_text(json.dumps({"split": "TRAIN", "clips": [{"clip_id": "x", "split": "TEST"}]}), encoding="utf-8")
            with self.assertRaises(SealedSplitViolationError):
                S3PTrainPublicLoader(bad_clip)


if __name__ == "__main__":
    unittest.main(verbosity=2)
