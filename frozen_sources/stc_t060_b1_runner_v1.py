#!/usr/bin/env python3
"""STC-T060-B1 Runner — Prospective Text Completion, Frozen/FT/Scratch Training & Evaluation.

Strictly fail-closed on unsigned manifests (torch NOT imported during check-config).
Zero Prior, zero Vision, zero K22 decoder calls; CUDA-only live training (no silent CPU fallback).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_t060_b1_core_v1 import (
    BATCH_SIZE,
    BoundedCountLedger,
    EXPECTED_ARM_A_S42_U4096_SHA256,
    FIT80_GROUPS,
    FRAME_INDICES_32,
    GRAD_CLIP_NORM,
    HISTORY_CAP,
    LR_MAX,
    LR_MIN,
    MANDATORY_PINNED_SCRIPTS_B1,
    MAX_EVAL_FORWARDS_CEILING,
    MAX_STATIC_FALSE_MOTION_EXCESS,
    MAX_TEXT_ENCODE_BATCHES,
    MAX_TEXT_ENCODE_CLIPS,
    MAX_TOTAL_TRAINING_UPDATES,
    MEANINGFUL_SL1_MARGIN,
    N_GRID_FRAMES,
    PRIMARY_HORIZON_TAG,
    PROBE40_GROUPS,
    SEEDS,
    SL1_BETA,
    T060B1Error,
    T060_B1_MANIFEST_SCHEMA,
    TEXT_ENCODE_BATCH_SIZE,
    UPDATES_PER_UNIT,
    WARMUP_UPDATES,
    WEIGHT_DECAY,
    atomic_write_json,
    build_hybrid_proxy_32,
    compute_baselines_for_interval,
    compute_physical_law_diagnostics,
    cross_clip_e_common_and_rank,
    evaluate_prediction_vs_gt,
    paired_group_bootstrap,
    sha256_file,
    step_gram_entropy_rank_and_r,
    utc_now_iso,
)

T060_B1_RUNNER_SCHEMA = "stc-t060-b1-runner-v1"


def verify_t060_b1_manifest(
    *,
    manifest_path: Path,
    verify_script_hashes: bool = True,
) -> dict[str, Any]:
    """Fail-closed manifest check (never imports torch)."""
    manifest_path = Path(manifest_path).resolve()
    out: dict[str, Any] = {
        "schema": T060_B1_RUNNER_SCHEMA,
        "command": "check-config",
        "checked_at_utc": utc_now_iso(),
        "torch_imported": "torch" in sys.modules,
        "authorized": False,
        "error": None,
    }
    if not manifest_path.is_file():
        out["error"] = "MISSING_EXECUTION_MANIFEST"
        return out
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    out["manifest_sha256"] = sha256_file(manifest_path)

    if mf.get("schema") != T060_B1_MANIFEST_SCHEMA:
        out["error"] = f"INVALID_SCHEMA:{mf.get('schema')}"
        return out
    if int(mf.get("max_total_training_updates", 999999)) != MAX_TOTAL_TRAINING_UPDATES:
        out["error"] = "INVALID_MAX_TRAINING_UPDATES"
        return out
    if int(mf.get("updates_per_unit", 999999)) != UPDATES_PER_UNIT:
        out["error"] = "INVALID_UPDATES_PER_UNIT"
        return out
    if int(mf.get("max_text_encode_clips", 999)) != MAX_TEXT_ENCODE_CLIPS:
        out["error"] = "INVALID_TEXT_ENCODE_CLIPS_CAP"
        return out
    if int(mf.get("max_text_encode_batches", 999)) != MAX_TEXT_ENCODE_BATCHES:
        out["error"] = "INVALID_TEXT_ENCODE_BATCHES_CAP"
        return out
    if int(mf.get("max_eval_forwards_ceiling", 9999999)) > MAX_EVAL_FORWARDS_CEILING:
        out["error"] = "INVALID_EVAL_FORWARDS_CAP"
        return out
    for zcap in ("prior_calls_cap", "vision_calls_cap", "k22_calls_cap"):
        if int(mf.get(zcap, -1)) != 0:
            out["error"] = f"NONZERO_FORBIDDEN_CAP:{zcap}"
            return out
    for seal in ("heldout50_sealed", "reserve23_sealed", "excluded13_sealed", "s3p_dev8_test8_sealed", "p01_excluded", "qa_gate_b_remains_closed"):
        if not bool(mf.get(seal, False)):
            out["error"] = f"GOVERNANCE_SEAL_VIOLATION:{seal}"
            return out
    if bool(mf.get("allow_retrospective_l1_text_as_input", True)):
        out["error"] = "RETROSPECTIVE_L1_TEXT_FORBIDDEN"
        return out
    if str(mf.get("arm_a_s42_u4096_checkpoint_sha256", "")) != EXPECTED_ARM_A_S42_U4096_SHA256:
        out["error"] = "CHECKPOINT_SHA_MISMATCH"
        return out
    if tuple(mf.get("fit80_groups", [])) != FIT80_GROUPS or tuple(mf.get("probe40_groups", [])) != PROBE40_GROUPS:
        out["error"] = "FROZEN_SPLIT_GROUP_MISMATCH"
        return out

    if verify_script_hashes:
        pinned = mf.get("pinned_script_sha256s")
        if not isinstance(pinned, Mapping):
            out["error"] = "MISSING_PINNED_SCRIPTS"
            return out
        for sname in MANDATORY_PINNED_SCRIPTS_B1:
            sp = SCRIPT_DIR / sname
            if sname not in pinned or not sp.is_file() or sha256_file(sp) != str(pinned[sname]):
                out["error"] = f"SCRIPT_SHA_MISMATCH:{sname}"
                return out

    if not bool(mf.get("execution_released", False)):
        out["error"] = "EXECUTION_NOT_RELEASED"
        return out
    signoff = str(mf.get("owner_signoff_id", "")).strip()
    if not signoff or signoff.upper().startswith("PENDING"):
        out["error"] = "OWNER_SIGNOFF_PENDING_OR_EMPTY"
        return out

    out["authorized"] = True
    out["owner_signoff_id"] = signoff
    return out


def encode_80_prospective_texts(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    staged_text_dir: Path,
    vp1_text_cache_dir: Path,
    hf_prior_snapshot_dir: Path | None = None,
    verify_script_hashes: bool = True,
    encoder_fn: Callable[[list[str]], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Encode ONLY the 80 missing prospective model_text_k22 texts into a fresh T060_B1 text cache dir."""
    task_dir = Path(task_dir).resolve()
    chk = verify_t060_b1_manifest(manifest_path=manifest_path, verify_script_hashes=verify_script_hashes)
    if not chk["authorized"]:
        raise T060B1Error(f"UNAUTHORIZED_ENCODE_TEXTS:{chk.get('error')}")

    txt_files = sorted(Path(staged_text_dir).glob("*.txt"))
    if len(txt_files) != MAX_TEXT_ENCODE_CLIPS:
        raise T060B1Error(f"EXPECTED_80_STAGED_TEXTS:got={len(txt_files)}")

    ledger = BoundedCountLedger(
        task_dir / "receipts/t060_b1_text_encode_ledger.json",
        ledger_kind="text-encode",
        max_count=MAX_TEXT_ENCODE_CLIPS + 2,  # 80 missing + 2 VP1 ABI parity probes
    )

    out_text_root = task_dir / "text_cache_prospective_80"
    out_text_root.mkdir(parents=True, exist_ok=True)

    if encoder_fn is None:
        import torch
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer

        if hf_prior_snapshot_dir is None or not Path(hf_prior_snapshot_dir).is_dir():
            raise T060B1Error("MISSING_HF_PRIOR_SNAPSHOT_DIR")
        tok = CLIPTokenizer.from_pretrained(str(hf_prior_snapshot_dir), subfolder="tokenizer", local_files_only=True)
        txt_model = CLIPTextModelWithProjection.from_pretrained(
            str(hf_prior_snapshot_dir), subfolder="text_encoder", torch_dtype=torch.float16, local_files_only=True
        )
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        txt_model = txt_model.to(dev).eval()

        def _real_encode(batch_texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            enc = tok(batch_texts, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
            input_ids = enc["input_ids"].to(dev)
            attn_mask = enc["attention_mask"].to(dev)
            with torch.no_grad():
                out_t = txt_model(input_ids=input_ids, attention_mask=attn_mask)
                hidden = out_t.last_hidden_state.detach().cpu().to(torch.float16).numpy()
                # Legacy PR #24773 argmax first-49407 EOS pooling parity with VP1
                pooled = out_t.text_embeds.detach().cpu().to(torch.float16).numpy()
            return (
                hidden,
                pooled,
                enc["input_ids"].numpy().astype(np.int64),
                enc["attention_mask"].numpy().astype(np.int64),
            )

        encoder_fn = _real_encode

    # Encode in <= 10 batches of 8
    batches = [txt_files[i : i + TEXT_ENCODE_BATCH_SIZE] for i in range(0, len(txt_files), TEXT_ENCODE_BATCH_SIZE)]
    if len(batches) > MAX_TEXT_ENCODE_BATCHES:
        raise T060B1Error(f"BATCH_CAP_EXCEEDED:{len(batches)}>{MAX_TEXT_ENCODE_BATCHES}")

    manifest_rows: dict[str, Any] = {}
    for bi, batch in enumerate(batches):
        ledger.reserve(len(batch), tag=f"encode_batch_{bi:02d}", nonce=nonce)
        texts = [p.read_text(encoding="utf-8").strip() for p in batch]
        hidden_b, pooled_b, ids_b, mask_b = encoder_fn(texts)
        for j, p in enumerate(batch):
            sid = p.stem
            bdir = out_text_root / sid
            bdir.mkdir(parents=True, exist_ok=True)
            h_arr = np.asarray(hidden_b[j], dtype=np.float16).reshape(77, 1280)
            p_arr = np.asarray(pooled_b[j], dtype=np.float16).reshape(1, 1280)
            i_arr = np.asarray(ids_b[j], dtype=np.int64).reshape(1, 77)
            m_arr = np.asarray(mask_b[j], dtype=np.int64).reshape(1, 77)
            if not (bool(np.all(np.isfinite(h_arr))) and bool(np.all(np.isfinite(p_arr)))):
                raise T060B1Error(f"NONFINITE_TEXT_EMBED:{sid}")
            np.save(bdir / "hidden.npy", h_arr)
            np.save(bdir / "pooled.npy", p_arr)
            np.save(bdir / "input_ids.npy", i_arr)
            np.save(bdir / "attention_mask.npy", m_arr)
            meta = {
                "sample_id": sid,
                "lane": "text",
                "text_source": "prospective_model_text_k22",
                "hidden_shape": list(h_arr.shape),
                "pooled_shape": list(p_arr.shape),
                "hidden_sha256": sha256_file(bdir / "hidden.npy"),
                "pooled_sha256": sha256_file(bdir / "pooled.npy"),
            }
            atomic_write_json(bdir / "meta.json", meta)
            manifest_rows[sid] = meta

    # Validate tensor ABI against existing VP1 prospective bundles
    vp1_abi_checked = 0
    for d in sorted(Path(vp1_text_cache_dir).iterdir()):
        if not d.is_dir() or not (d / "meta.json").is_file():
            continue
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if "l1_natural" in str(m) or "l1_typed" in str(m):
            continue
        h_vp1 = np.load(d / "hidden.npy", allow_pickle=False)
        p_vp1 = np.load(d / "pooled.npy", allow_pickle=False)
        assert h_vp1.shape == (77, 1280) and h_vp1.dtype == np.float16
        assert p_vp1.shape == (1, 1280) and p_vp1.dtype == np.float16
        vp1_abi_checked += 1

    receipt = {
        "schema": "stc-t060-b1-prospective-text-encode-receipt-v1",
        "generated_at_utc": utc_now_iso(),
        "nonce": nonce,
        "encoded_count": len(manifest_rows),
        "batches_used": len(batches),
        "vp1_abi_bundles_verified": vp1_abi_checked,
        "prior_calls_used": 0,
        "vision_calls_used": 0,
        "k22_calls_used": 0,
        "samples": manifest_rows,
    }
    atomic_write_json(task_dir / "receipts/t060_b1_text_encode_receipt.json", receipt)
    return receipt


def _load_b1_dataset(
    *,
    cache_index_json: Path,
    local_cache_lanes_dir: Path,
    prospective_80_text_dir: Path,
) -> dict[str, dict[str, Any]]:
    idx = json.loads(Path(cache_index_json).read_text(encoding="utf-8"))
    samples = idx["samples"] if isinstance(idx["samples"], dict) else {s["sample_id"]: s for s in idx["samples"]}

    # Map VP1 prospective text bundles by sample_id
    vp1_txt_map: dict[str, Path] = {}
    txt_root = Path(local_cache_lanes_dir) / "text"
    for d in sorted(txt_root.iterdir()):
        if not d.is_dir() or not (d / "meta.json").is_file():
            continue
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if "l1_natural" in str(m) or "l1_typed" in str(m):
            continue
        vp1_txt_map[str(m["sample_id"])] = d

    data: dict[str, dict[str, Any]] = {}
    for sid, s in sorted(samples.items()):
        vpath = Path(local_cache_lanes_dir) / "visual" / f"{s['visual_key']}.npy"
        ppath = Path(local_cache_lanes_dir) / "prior" / f"{s['prior_key']}.npy"
        vis128 = np.load(vpath, allow_pickle=False)
        pri0 = np.load(ppath, allow_pickle=False)
        tdir = vp1_txt_map.get(sid) or (Path(prospective_80_text_dir) / sid)
        if not (tdir / "hidden.npy").is_file():
            raise T060B1Error(f"MISSING_PROSPECTIVE_TEXT_BUNDLE:{sid}")
        th = np.load(tdir / "hidden.npy", allow_pickle=False).astype(np.float32)
        tm = np.load(tdir / "attention_mask.npy", allow_pickle=False).astype(bool).reshape(77)
        data[sid] = {
            "sample_id": sid,
            "group_id": str(s["group_id"]),
            "role": str(s["role"]),
            "cohort_bucket": str(s["cohort_bucket"]),
            "is_probe": str(s["group_id"]) in PROBE40_GROUPS,
            "z_hybrid": build_hybrid_proxy_32(vis128, pri0, pure_e=False),
            "z_pure_e": build_hybrid_proxy_32(vis128, pri0, pure_e=True),
            "text_hidden": th,
            "text_mask_trunc": tm,
        }
    return data


def _rollout_model_b1(
    *,
    model: Any,
    core_v1: Any,
    append_history_fn: Any,
    z_seq: np.ndarray,
    text_h: np.ndarray,
    text_mask: np.ndarray,
    start_ord: int,
    k_steps: int,
    device: Any,
    eval_ledger: BoundedCountLedger | None = None,
    nonce: str = "eval",
) -> np.ndarray:
    import torch

    end_ord = int(start_ord) + int(k_steps)
    if end_ord >= N_GRID_FRAMES:
        raise T060B1Error(f"OFF_GRID_ROLLOUT:{start_ord}+{k_steps}>={N_GRID_FRAMES}")
    if eval_ledger is not None:
        eval_ledger.reserve(int(k_steps), tag=f"rollout_s{start_ord}_k{k_steps}", nonce=nonce)

    anc_t = torch.from_numpy(z_seq[0:1]).to(device=device, dtype=torch.float32)
    th_t = torch.from_numpy(text_h[None, :, :]).to(device=device, dtype=torch.float32)
    tm_t = torch.from_numpy(text_mask[None, :]).to(device=device, dtype=torch.bool)

    # Seed causal history ONLY from observed prefix [0..start_ord] (zero future history!)
    prefix_start = max(0, int(start_ord) - HISTORY_CAP + 1)
    hist_lat = torch.from_numpy(z_seq[prefix_start : start_ord + 1][None, :, :]).to(device=device, dtype=torch.float32)
    hist_prog = torch.tensor(
        [[float(o) / float(N_GRID_FRAMES - 1) for o in range(prefix_start, start_ord + 1)]],
        dtype=torch.float32,
        device=device,
    )
    hist_mask = torch.ones_like(hist_prog, dtype=torch.bool)
    cur = torch.from_numpy(z_seq[start_ord : start_ord + 1]).to(device=device, dtype=torch.float32)

    states = [cur.detach().cpu().numpy()[0]]
    with torch.no_grad():
        for step_i in range(int(k_steps)):
            src_o = int(start_ord) + step_i
            dst_o = src_o + 1
            c5 = list(core_v1.schedule_coords_5tuple(N_GRID_FRAMES, src_o, dst_o))
            ct = torch.tensor([c5], dtype=torch.float32, device=device)
            delta = model(
                anchor_latent=anc_t,
                current_latent=cur,
                history_latents=hist_lat,
                history_progress=hist_prog,
                history_valid_mask=hist_mask,
                text_hidden_states=th_t,
                text_valid_mask=tm_t,
                transition=ct,
                mode="local",
            )["delta_local"]
            cur = (cur + delta).detach()
            p_next = torch.tensor([float(dst_o) / float(N_GRID_FRAMES - 1)], dtype=torch.float32, device=device)
            hist_lat, hist_prog, hist_mask = append_history_fn(
                hist_lat, hist_prog, hist_mask, cur, p_next, history_cap=HISTORY_CAP
            )
            states.append(cur.detach().cpu().numpy()[0])
    return np.stack(states, axis=0).astype(np.float32)


def run_t060_b1_train_and_eval(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    checkpoint_path: Path,
    cache_index_json: Path,
    local_cache_lanes_dir: Path,
    prospective_80_text_dir: Path,
    device: str = "cuda:0",
    updates_per_unit: int = UPDATES_PER_UNIT,
    verify_script_hashes: bool = True,
    synthetic_dataset: dict[str, dict[str, Any]] | None = None,
    model_factory: Callable[[int], Any] | None = None,
) -> dict[str, Any]:
    """Execute B1 training (6 units: 3 FT + 3 Scratch <= 6,144 updates) and full Probe40 evaluation."""
    task_dir = Path(task_dir).resolve()
    chk = verify_t060_b1_manifest(manifest_path=manifest_path, verify_script_hashes=verify_script_hashes)
    if not chk["authorized"]:
        raise T060B1Error(f"UNAUTHORIZED_B1_RUN:{chk.get('error')}")

    import torch
    import torch.nn.functional as F
    import stc_stage_a_t032_v3_ladder_core_v1 as t032
    import stc_stage_a_t044_unified_trainer_core_v2_2 as t044

    is_synthetic = synthetic_dataset is not None
    if not is_synthetic:
        if not str(device).startswith("cuda") or not torch.cuda.is_available():
            raise T060B1Error("CUDA_UNAVAILABLE_NO_SILENT_CPU_FALLBACK")
        if sha256_file(checkpoint_path) != EXPECTED_ARM_A_S42_U4096_SHA256:
            raise T060B1Error("RUNTIME_CHECKPOINT_SHA_MISMATCH")
        dev = torch.device(device)
        dataset = _load_b1_dataset(
            cache_index_json=cache_index_json,
            local_cache_lanes_dir=local_cache_lanes_dir,
            prospective_80_text_dir=prospective_80_text_dir,
        )
    else:
        dev = torch.device("cpu")
        dataset = synthetic_dataset

    fit_sids = sorted(sid for sid, r in dataset.items() if not r["is_probe"])
    probe_sids = sorted(sid for sid, r in dataset.items() if r["is_probe"])
    if not fit_sids or not probe_sids:
        raise T060B1Error("EMPTY_FIT_OR_PROBE_SPLIT")

    upd_ledger = BoundedCountLedger(
        task_dir / "receipts/t060_b1_update_ledger.json",
        ledger_kind="update",
        max_count=MAX_TOTAL_TRAINING_UPDATES,
    )
    eval_ledger = BoundedCountLedger(
        task_dir / "receipts/t060_b1_eval_forward_ledger.json",
        ledger_kind="eval-forward",
        max_count=MAX_EVAL_FORWARDS_CEILING,
    )

    def _build_model(seed: int, load_pretrained: bool) -> Any:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        random.seed(int(seed))
        if model_factory is not None:
            return model_factory(seed).to(dev)
        m = t032.build_v3_ladder_model("v3c", d_model=256)
        if load_pretrained:
            st = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            m.load_state_dict(st, strict=True)
        return m.to(dev)

    # Precompute all valid on-grid single-step Fit80 transitions (ord k -> k+1, k=0..30)
    fit_pairs: list[tuple[str, int]] = [(sid, k) for sid in fit_sids for k in range(N_GRID_FRAMES - 1)]
    all_ones_mask = np.ones((77,), dtype=bool)

    ckpt_dir = task_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    trained_units: dict[str, Path] = {}
    train_curves: dict[str, list[dict[str, Any]]] = {}

    for arm_name, load_pre in (("arm_ft", True), ("arm_scratch", False)):
        for seed in SEEDS:
            unit_id = f"{arm_name}_s{seed}"
            out_pt = ckpt_dir / f"{unit_id}_u{updates_per_unit}.pt"
            if out_pt.is_file():
                trained_units[unit_id] = out_pt
                continue
            model = _build_model(seed, load_pretrained=load_pre)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=LR_MAX, weight_decay=WEIGHT_DECAY)
            rng = np.random.default_rng(int(seed) * 1000 + (1 if load_pre else 2))
            curve_pts: list[dict[str, Any]] = []

            for step_u in range(1, int(updates_per_unit) + 1):
                upd_ledger.reserve(1, tag=f"{unit_id}_u{step_u}", nonce=nonce)
                # Cosine LR schedule with linear warmup
                if step_u <= WARMUP_UPDATES:
                    lr_now = LR_MAX * float(step_u) / float(max(1, WARMUP_UPDATES))
                else:
                    prog = float(step_u - WARMUP_UPDATES) / float(max(1, int(updates_per_unit) - WARMUP_UPDATES))
                    lr_now = LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                idxs = rng.integers(0, len(fit_pairs), size=BATCH_SIZE)
                anc_l, cur_l, hl_l, hp_l, hm_l, th_l, tm_l, c5_l, tgt_l = [], [], [], [], [], [], [], [], []
                for idx_i in idxs:
                    sid, k = fit_pairs[int(idx_i)]
                    rec = dataset[sid]
                    z = rec["z_hybrid"]
                    p_start = max(0, k - HISTORY_CAP + 1)
                    h_lat = np.zeros((HISTORY_CAP, 1280), dtype=np.float32)
                    h_prg = np.zeros((HISTORY_CAP,), dtype=np.float32)
                    h_msk = np.zeros((HISTORY_CAP,), dtype=bool)
                    hlen = k - p_start + 1
                    h_lat[:hlen] = z[p_start : k + 1]
                    h_prg[:hlen] = np.array([float(o) / float(N_GRID_FRAMES - 1) for o in range(p_start, k + 1)], dtype=np.float32)
                    h_msk[:hlen] = True

                    anc_l.append(z[0])
                    cur_l.append(z[k])
                    hl_l.append(h_lat)
                    hp_l.append(h_prg)
                    hm_l.append(h_msk)
                    th_l.append(rec["text_hidden"])
                    tm_l.append(all_ones_mask)
                    c5_l.append(list(t032.schedule_coords_5tuple(N_GRID_FRAMES, k, k + 1)))
                    tgt_l.append(z[k + 1] - z[k])

                opt.zero_grad(set_to_none=True)
                pred_d = model(
                    anchor_latent=torch.from_numpy(np.stack(anc_l)).to(dev),
                    current_latent=torch.from_numpy(np.stack(cur_l)).to(dev),
                    history_latents=torch.from_numpy(np.stack(hl_l)).to(dev),
                    history_progress=torch.from_numpy(np.stack(hp_l)).to(dev),
                    history_valid_mask=torch.from_numpy(np.stack(hm_l)).to(dev),
                    text_hidden_states=torch.from_numpy(np.stack(th_l)).to(dev),
                    text_valid_mask=torch.from_numpy(np.stack(tm_l)).to(dev),
                    transition=torch.tensor(c5_l, dtype=torch.float32, device=dev),
                    mode="local",
                )["delta_local"]
                loss = F.smooth_l1_loss(pred_d, torch.from_numpy(np.stack(tgt_l)).to(dev), beta=SL1_BETA)
                if not bool(torch.isfinite(loss).item()):
                    raise T060B1Error(f"NONFINITE_LOSS:{unit_id}:u{step_u}")
                loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM).item())
                opt.step()
                if step_u == 1 or step_u % 64 == 0 or step_u == int(updates_per_unit):
                    curve_pts.append({"step": step_u, "lr": round(lr_now, 8), "sl1_loss": round(float(loss.item()), 6), "grad_norm": round(gnorm, 6)})

            torch.save(model.state_dict(), out_pt)
            trained_units[unit_id] = out_pt
            train_curves[unit_id] = curve_pts

    atomic_write_json(task_dir / "receipts/t060_b1_train_curves_v1.json", {"schema": "stc-t060-b1-train-curves-v1", "units": train_curves})

    # Evaluate Frozen + 3 FT + 3 Scratch + Baselines on Probe40
    probe_trajs = {sid: dataset[sid]["z_hybrid"] for sid in probe_sids}
    horizons = [
        ("anchor_start_k1", 0, 1, False),
        ("anchor_start_k4", 0, 4, False),
        ("anchor_start_k15", 0, 15, False),
        ("anchor_start_k31", 0, 31, False),
        ("prefix_warm_k1", 1, 1, True),
        ("prefix_warm_k4", 1, 4, True),
        ("prefix_warm_k15", 1, 15, True),
        (PRIMARY_HORIZON_TAG, 1, 30, True),
    ]

    # Compute Fit-Mean strictly on Fit80 per matching interval
    baselines_eval: dict[str, dict[str, dict[str, Any]]] = {}
    empirical_static_floor: dict[str, float] = {}
    for htag, s_ord, k_steps, allow_cv in horizons:
        e_ord = s_ord + k_steps
        fit_mean_d = np.mean([dataset[sid]["z_hybrid"][e_ord] - dataset[sid]["z_hybrid"][s_ord] for sid in fit_sids], axis=0)
        bpreds = compute_baselines_for_interval(
            trajs_probe=probe_trajs, fit_mean_disp=fit_mean_d, start_ord=s_ord, k_steps=k_steps, allow_const_vel=allow_cv
        )
        baselines_eval[htag] = {}
        for bname, pmap in bpreds.items():
            per_clip = {
                sid: evaluate_prediction_vs_gt(pred_end=pmap[sid], z_start=probe_trajs[sid][s_ord], gt_end=probe_trajs[sid][e_ord])
                for sid in probe_sids
            }
            baselines_eval[htag][bname] = per_clip
        stat_gt_norms = [
            float(np.linalg.norm(probe_trajs[sid][e_ord] - probe_trajs[sid][s_ord]))
            for sid in probe_sids if dataset[sid]["role"] == "counterfactual"
        ]
        empirical_static_floor[htag] = round(float(np.mean(stat_gt_norms)), 6) if stat_gt_norms else 0.0

    # Evaluate neural arms
    eval_arms: list[tuple[str, Any]] = [("arm_frozen_s42", _build_model(42, load_pretrained=True))]
    for uid, pt_path in sorted(trained_units.items()):
        m = _build_model(42, load_pretrained=False)
        m.load_state_dict(torch.load(pt_path, map_location=dev, weights_only=True), strict=True)
        eval_arms.append((uid, m))

    arm_eval: dict[str, dict[str, dict[str, Any]]] = {}
    saved_trajs: dict[str, np.ndarray] = {}
    for sid in probe_sids:
        saved_trajs[f"gt_hybrid__{sid}"] = dataset[sid]["z_hybrid"].astype(np.float32)
        saved_trajs[f"gt_pure_e__{sid}"] = dataset[sid]["z_pure_e"].astype(np.float32)

    # Causal deduplicated rollouts: 1 anchor_start_k31 (31 fwd) + 1 prefix_warm_k30 (30 fwd) per clip per arm
    # 7 arms x 40 clips x 61 = 17,080 forwards (+ 1,200 frozen trunc-mask diagnostic = 18,280 <= 25,000)
    for aid, m in eval_arms:
        m.eval()
        arm_eval[aid] = {htag: {} for htag, _, _, _ in horizons}
        for sid in probe_sids:
            roll_anc = _rollout_model_b1(
                model=m, core_v1=t032, append_history_fn=t044._append_capped_history,
                z_seq=probe_trajs[sid], text_h=dataset[sid]["text_hidden"], text_mask=all_ones_mask,
                start_ord=0, k_steps=31, device=dev, eval_ledger=eval_ledger, nonce=nonce,
            )
            roll_pre = _rollout_model_b1(
                model=m, core_v1=t032, append_history_fn=t044._append_capped_history,
                z_seq=probe_trajs[sid], text_h=dataset[sid]["text_hidden"], text_mask=all_ones_mask,
                start_ord=1, k_steps=30, device=dev, eval_ledger=eval_ledger, nonce=nonce,
            )
            saved_trajs[f"{aid}__anchor_k31__{sid}"] = roll_anc.astype(np.float32)
            saved_trajs[f"{aid}__prefix_k30__{sid}"] = roll_pre.astype(np.float32)
            for htag, s_ord, k_steps, _ in horizons:
                e_ord = s_ord + k_steps
                pred_end = roll_anc[k_steps] if s_ord == 0 else roll_pre[k_steps]
                arm_eval[aid][htag][sid] = evaluate_prediction_vs_gt(
                    pred_end=pred_end, z_start=probe_trajs[sid][s_ord], gt_end=probe_trajs[sid][e_ord]
                )

    # Diagnostic: frozen Arm A with truncated text_valid_mask on prefix_warm_k30 (1,200 forwards)
    frozen_trunc_mask_eval: dict[str, Any] = {}
    m_frozen = eval_arms[0][1]
    m_frozen.eval()
    for sid in probe_sids:
        roll_tr = _rollout_model_b1(
            model=m_frozen, core_v1=t032, append_history_fn=t044._append_capped_history,
            z_seq=probe_trajs[sid], text_h=dataset[sid]["text_hidden"], text_mask=dataset[sid]["text_mask_trunc"],
            start_ord=1, k_steps=30, device=dev, eval_ledger=eval_ledger, nonce=nonce,
        )
        saved_trajs[f"arm_frozen_s42_truncmask__prefix_k30__{sid}"] = roll_tr.astype(np.float32)
        frozen_trunc_mask_eval[sid] = evaluate_prediction_vs_gt(
            pred_end=roll_tr[30], z_start=probe_trajs[sid][1], gt_end=probe_trajs[sid][31]
        )

    arrays_dir = task_dir / "arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    np.savez(arrays_dir / "t060_b1_probe40_trajs_v1.npz", **saved_trajs)
    atomic_write_json(
        task_dir / "receipts/t060_b1_full_eval_v1.json",
        {
            "schema": "stc-t060-b1-full-eval-v1",
            "generated_at_utc": utc_now_iso(),
            "probe_sids": probe_sids,
            "probe_meta": {sid: {"group_id": dataset[sid]["group_id"], "role": dataset[sid]["role"]} for sid in probe_sids},
            "empirical_static_floor": empirical_static_floor,
            "baselines_eval": baselines_eval,
            "arm_eval": arm_eval,
            "frozen_trunc_mask_prefix_warm_k30": frozen_trunc_mask_eval,
        },
    )

    # Primary group-macro summary on PRIMARY_HORIZON_TAG (prefix_warm_k30: ord 1 -> 31)
    probe_groups_present = sorted({dataset[sid]["group_id"] for sid in probe_sids})

    def _group_macro_sl1(per_clip: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
        out_g: dict[str, float] = {}
        for g in probe_groups_present:
            vals = [float(per_clip[sid]["endpoint_sl1"]) for sid in probe_sids if dataset[sid]["group_id"] == g]
            out_g[g] = float(np.mean(vals))
        return out_g

    b_prim = {bn: _group_macro_sl1(baselines_eval[PRIMARY_HORIZON_TAG][bn]) for bn in baselines_eval[PRIMARY_HORIZON_TAG]}
    strongest_bname = min(b_prim, key=lambda bn: float(np.mean(list(b_prim[bn].values()))))
    strongest_g = b_prim[strongest_bname]

    primary_contrasts: dict[str, Any] = {}
    for aid in arm_eval:
        ag = _group_macro_sl1(arm_eval[aid][PRIMARY_HORIZON_TAG])
        diffs = [ag[g] - strongest_g[g] for g in probe_groups_present]
        stat_preds = [
            float(arm_eval[aid][PRIMARY_HORIZON_TAG][sid]["pred_disp_norm"])
            for sid in probe_sids if dataset[sid]["role"] == "counterfactual"
        ]
        stat_mean = float(np.mean(stat_preds)) if stat_preds else 0.0
        primary_contrasts[aid] = {
            "group_macro_sl1_mean": round(float(np.mean(list(ag.values()))), 6),
            "strongest_baseline": strongest_bname,
            "strongest_baseline_sl1_mean": round(float(np.mean(list(strongest_g.values()))), 6),
            "paired_diff_vs_strongest_baseline": paired_group_bootstrap(diffs, n_boot=2000, rng_seed=17),
            "static_pred_disp_mean": round(stat_mean, 6),
            "empirical_static_floor": empirical_static_floor[PRIMARY_HORIZON_TAG],
            "static_false_motion_excess": round(stat_mean - empirical_static_floor[PRIMARY_HORIZON_TAG], 6),
        }

    summary = {
        "schema": T060_B1_RUNNER_SCHEMA,
        "generated_at_utc": utc_now_iso(),
        "nonce": nonce,
        "primary_horizon": PRIMARY_HORIZON_TAG,
        "meaningful_sl1_margin": MEANINGFUL_SL1_MARGIN,
        "max_static_false_motion_excess": MAX_STATIC_FALSE_MOTION_EXCESS,
        "updates_used": int(upd_ledger.snapshot()["used_count"]),
        "max_updates_ceiling": MAX_TOTAL_TRAINING_UPDATES,
        "eval_forwards_used": int(eval_ledger.snapshot()["used_count"]),
        "max_eval_forwards_ceiling": MAX_EVAL_FORWARDS_CEILING,
        "prior_calls_used": 0,
        "vision_calls_used": 0,
        "k22_calls_used": 0,
        "empirical_static_floor": empirical_static_floor,
        "primary_contrasts": primary_contrasts,
    }
    atomic_write_json(task_dir / "receipts/t060_b1_eval_summary_v1.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="STC-T060-B1 Runner (Controlled Motion Learning)")
    sub = ap.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check-config")
    p_chk.add_argument("--execution-manifest", required=True)
    p_chk.add_argument("--out", default=None)

    p_enc = sub.add_parser("encode-texts")
    p_enc.add_argument("--task-dir", required=True)
    p_enc.add_argument("--execution-manifest", required=True)
    p_enc.add_argument("--nonce", required=True)
    p_enc.add_argument("--staged-text-dir", required=True)
    p_enc.add_argument("--vp1-text-cache-dir", required=True)
    p_enc.add_argument("--hf-prior-snapshot-dir", required=True)

    p_run = sub.add_parser("train-and-eval")
    p_run.add_argument("--task-dir", required=True)
    p_run.add_argument("--execution-manifest", required=True)
    p_run.add_argument("--nonce", required=True)
    p_run.add_argument("--checkpoint", required=True)
    p_run.add_argument("--cache-index-json", required=True)
    p_run.add_argument("--local-cache-lanes-dir", required=True)
    p_run.add_argument("--prospective-80-text-dir", required=True)

    args = ap.parse_args(argv)
    if args.command == "check-config":
        rec = verify_t060_b1_manifest(manifest_path=Path(args.execution_manifest))
        if args.out:
            atomic_write_json(Path(args.out), rec)
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["authorized"] else 3

    if args.command == "encode-texts":
        try:
            rec = encode_80_prospective_texts(
                task_dir=Path(args.task_dir),
                manifest_path=Path(args.execution_manifest),
                nonce=str(args.nonce),
                staged_text_dir=Path(args.staged_text_dir),
                vp1_text_cache_dir=Path(args.vp1_text_cache_dir),
                hf_prior_snapshot_dir=Path(args.hf_prior_snapshot_dir),
            )
            print(json.dumps(rec, indent=2, sort_keys=True))
            return 0
        except T060B1Error as exc:
            print(json.dumps({"authorized": False, "error": str(exc)}, indent=2))
            return 3

    if args.command == "train-and-eval":
        try:
            rec = run_t060_b1_train_and_eval(
                task_dir=Path(args.task_dir),
                manifest_path=Path(args.execution_manifest),
                nonce=str(args.nonce),
                checkpoint_path=Path(args.checkpoint),
                cache_index_json=Path(args.cache_index_json),
                local_cache_lanes_dir=Path(args.local_cache_lanes_dir),
                prospective_80_text_dir=Path(args.prospective_80_text_dir),
            )
            print(json.dumps(rec, indent=2, sort_keys=True))
            return 0
        except T060B1Error as exc:
            print(json.dumps({"authorized": False, "error": str(exc)}, indent=2))
            return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
