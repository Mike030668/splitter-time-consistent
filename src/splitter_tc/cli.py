"""Config-driven CLI (`splitter-tc`) for environment checks, validation, rollout, training smoke, and safetensors export."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from splitter_tc.config import (
    DecodeConfig,
    RolloutConfig,
    SplitterV3cConfig,
    TrainConfig,
    build_run_manifest,
    load_json_config,
    resolve_device,
    set_deterministic_seed,
    sha256_file,
)
from splitter_tc.model import SplitterV3cModel
from splitter_tc.rollout import rollout_v3c_n_steps
from splitter_tc.train import run_synthetic_training_smoke


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splitter-tc", description="Splitter Time-Consistent (OFL / V3c) CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("check-env", help="Report Python/PyTorch/CUDA environment without allocating GPU memory.")

    p_val = sub.add_parser("validate-config", help="Validate a declarative JSON config file.")
    p_val.add_argument("--config", required=True)

    p_ro = sub.add_parser("rollout", help="Run a deterministic closed-loop V3c rollout (synthetic or checkpoint).")
    p_ro.add_argument("--config", required=True)
    p_ro.add_argument("--pretrained-dir", default=None)
    p_ro.add_argument("--out-dir", default=None)

    p_tr = sub.add_parser("train", help="Run config-driven teacher-forced training (fail-closed CUDA policy).")
    p_tr.add_argument("--config", required=True)
    p_tr.add_argument("--synthetic-smoke", action="store_true")
    p_tr.add_argument("--out-dir", default=None)

    p_exp = sub.add_parser("export-safetensors", help="Convert a PyTorch state_dict .pt checkpoint to safetensors + config.json.")
    p_exp.add_argument("--pt-path", required=True)
    p_exp.add_argument("--out-dir", required=True)
    p_exp.add_argument("--d-model", type=int, default=256)

    p_dec = sub.add_parser("decode", help="Decode saved latent trajectory .npy through pinned upstream Kandinsky 2.2.")
    p_dec.add_argument("--config", required=True)
    p_dec.add_argument("--trajectory-npy", required=True)
    p_dec.add_argument("--neg-emb-npy", required=True)
    p_dec.add_argument("--out-dir", required=True)
    p_dec.add_argument("--device", default="cuda")
    p_dec.add_argument("--local-files-only", action="store_true")

    args = ap.parse_args(argv)

    if args.command == "check-env":
        rec = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        }
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0

    if args.command == "validate-config":
        raw = load_json_config(Path(args.config))
        schema = str(raw.get("schema", ""))
        if "rollout" in schema:
            SplitterV3cConfig.from_dict(raw.get("model", {}))
            RolloutConfig(**raw.get("rollout", {}))
        elif "train" in schema:
            SplitterV3cConfig.from_dict(raw.get("model", {}))
            TrainConfig(**raw.get("training", {}))
        elif "decode" in schema:
            DecodeConfig(**{k: v for k, v in raw.items() if k != "schema"})
        else:
            raise ValueError(f"Unknown config schema: {schema!r}")
        print(json.dumps({"valid": True, "schema": schema, "config_sha256": sha256_file(Path(args.config))}, indent=2))
        return 0

    if args.command == "rollout":
        raw = load_json_config(Path(args.config))
        mcfg = SplitterV3cConfig.from_dict(raw.get("model", {}))
        rcfg = RolloutConfig(**raw.get("rollout", {}))
        set_deterministic_seed(rcfg.seed)
        dev = resolve_device(rcfg.device, is_training=False)
        model = SplitterV3cModel.from_pretrained(args.pretrained_dir, device=dev) if args.pretrained_dir else SplitterV3cModel(mcfg).to(dev)
        z0 = torch.randn(1, mcfg.latent_dim, device=dev)
        th = torch.randn(1, 77, mcfg.text_dim, device=dev)
        res = rollout_v3c_n_steps(model=model, anchor_latent=z0, text_hidden_states=th, n_steps=rcfg.n_steps, alpha=rcfg.alpha, history_cap=rcfg.history_cap)
        artifacts: dict[str, str] = {}
        if args.out_dir:
            od = Path(args.out_dir)
            od.mkdir(parents=True, exist_ok=True)
            np.save(od / "trajectory.npy", res["trajectory"])
            artifacts["trajectory.npy"] = sha256_file(od / "trajectory.npy")
            mf = build_run_manifest(command="rollout", config=raw, seed=rcfg.seed, device=str(dev), artifact_sha256s=artifacts)
            (od / "run_manifest.json").write_text(json.dumps(mf, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "OK", "shape": list(res["trajectory"].shape), "metrics": res["metrics"]}, indent=2, sort_keys=True))
        return 0

    if args.command == "train":
        raw = load_json_config(Path(args.config))
        mcfg = SplitterV3cConfig.from_dict(raw.get("model", {}))
        tcfg = TrainConfig(**raw.get("training", {}))
        if not args.synthetic_smoke:
            raise SystemExit("Full corpus training requires an approved dataset manifest; pass --synthetic-smoke for offline smoke verification.")
        res = run_synthetic_training_smoke(model=SplitterV3cModel(mcfg), train_cfg=tcfg)
        if args.out_dir:
            od = Path(args.out_dir)
            od.mkdir(parents=True, exist_ok=True)
            mf = build_run_manifest(command="train_synthetic_smoke", config=raw, seed=tcfg.seed, device=res["device"])
            (od / "run_manifest.json").write_text(json.dumps(mf, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.command == "export-safetensors":
        cfg = SplitterV3cConfig(d_model=int(args.d_model))
        model = SplitterV3cModel(cfg)
        sd = torch.load(Path(args.pt_path), map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        out = model.save_pretrained(Path(args.out_dir))
        print(json.dumps({
            "exported_dir": out.name,
            "model_safetensors_sha256": sha256_file(out / "model.safetensors"),
            "config_json_sha256": sha256_file(out / "config.json"),
            "num_keys": len(sd),
        }, indent=2))
        return 0

    if args.command == "decode":
        from splitter_tc.k22_adapter import Kandinsky22PinnedAdapter

        raw = load_json_config(Path(args.config))
        dcfg = DecodeConfig(**{k: v for k, v in raw.items() if k != "schema"})
        adapter = Kandinsky22PinnedAdapter(dcfg, local_files_only=bool(args.local_files_only))
        traj = np.load(Path(args.trajectory_npy), allow_pickle=False)
        neg = np.load(Path(args.neg_emb_npy), allow_pickle=False)
        paths = adapter.decode_trajectory_to_pngs(trajectory=traj, negative_image_embeds=neg, out_dir=Path(args.out_dir), device=str(args.device))
        print(json.dumps({"decoded_frames": len(paths)}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
