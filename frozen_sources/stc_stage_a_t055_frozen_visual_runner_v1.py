#!/usr/bin/env python3
"""STC-T055 Conditional Frozen Kandinsky 2.2 (768x768, 50 steps) Visual Runner (v1).

Subcommands:
- `prepare-and-check`: Builds deterministic 250-call plan, precomputed `(1,4,96,96)` noise & `1280`
  rollout embeddings, latent diagnostics, TGIF reference PNGs, and T053 per-video bootstrap repro.
- `check-config`: Fail-closed CPU validation of plan, NPZ SHA-256, ABI, and owner manifest.
- `run-visual`: Fail-closed GPU execution under Owner authorization & launch ledger (`<=2` launches):
    Phase A (K22 Prior only -> negative embedding -> unload <256 MiB) ->
    Phase B (K22 Decoder 768x768 50 steps only -> <=250 calls + progressive save + thermal pacing -> unload <256 MiB) ->
    Phase C (CPU contact sheets, GIF/MP4, deterministic blind sheets + blank CSV + private key).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_stage_a_t053_v2_external_supervisor_v1 import HARDWARE_PROFILES  # noqa: E402
from stc_track_b_s3p_vp1_runtime_v1 import ThermalHeartbeatReader  # noqa: E402
from stc_track_b_t048_wp1_supervisor_v1 import query_local_rtx5080_snapshot  # noqa: E402
from stc_track_b_t048_wp1_vectorize_v1 import apply_wp1_hardware_profile  # noqa: E402
from stc_track_b_t048_wp2_runner_v1 import CycleLaunchCapError  # noqa: E402
import stc_track_b_t051_core_v1 as t051_core  # noqa: E402
from stc_stage_a_t055_frozen_visual_core_v1 import (  # noqa: E402
    DECODER_DTYPE,
    DECODER_GUIDANCE_SCALE,
    DECODER_HEIGHT,
    DECODER_NOISE_SEEDS,
    DECODER_NUM_INFERENCE_STEPS,
    DECODER_WIDTH,
    LATENT_CHANNELS,
    LATENT_HEIGHT,
    LATENT_WIDTH,
    MAX_DECODER_CALLS_CEILING,
    NEGATIVE_PRIOR_SEED,
    NEGATIVE_PRIOR_STEPS,
    NEGATIVE_PROMPT_STANDARD,
    PRIOR_CALLS_CAP,
    T055Error,
    atomic_write_json,
    build_t055_prepare_and_check,
    sha256_bytes,
    sha256_file,
)

T055_RUNNER_SCHEMA = "stage-a-t055-frozen-visual-runner-v1"
MAX_ACTUAL_GPU_LAUNCHES_T055 = 2
MAX_POST_PHASE_RESIDUAL_MIB = 256.0
DEFAULT_THERMAL_CFG_PATH = SCRIPT_DIR / "s3p_track_b_vp1_runtime_v1.template.json"
_SYNTHETIC_TEST_TOKEN = object()


class T055AuthorizationError(T055Error):
    """Raised when explicit Owner authorization or signed manifest is missing/invalid."""


class T055LaunchLedger:
    """Atomic file-locked launch ledger capped strictly at max_launches=2."""

    def __init__(self, path: Path, *, max_launches: int = MAX_ACTUAL_GPU_LAUNCHES_T055) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.max_launches = int(max_launches)

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _read_raw(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "schema_version": "stage-a-t055-launch-ledger-v1",
                "max_actual_gpu_launches": self.max_launches,
                "launches_used": 0,
                "active_launch": None,
                "launches": [],
            }
        return json.loads(self.path.read_text(encoding="utf-8"))

    def reserve(self, nonce: str, *, hardware_profile: str, manifest_sha256: str) -> dict[str, Any]:
        with self._locked():
            led = self._read_raw()
            if led.get("active_launch") is not None:
                raise CycleLaunchCapError(f"Unfinalized active launch present: {led['active_launch']}")
            eff_max = min(self.max_launches, int(led.get("max_actual_gpu_launches", self.max_launches)))
            if int(led.get("launches_used", 0)) >= eff_max or len(led.get("launches", [])) >= eff_max:
                raise CycleLaunchCapError(f"T055 GPU launch cap reached: {led['launches_used']} >= {eff_max}")
            if any(str(x.get("nonce")) == nonce for x in led.get("launches", [])):
                raise CycleLaunchCapError(f"Duplicate launch nonce rejected: {nonce}")
            led["launches_used"] = int(led.get("launches_used", 0)) + 1
            led["active_launch"] = {
                "nonce": str(nonce),
                "hardware_profile": str(hardware_profile),
                "manifest_sha256": str(manifest_sha256),
                "reserved_utc": datetime.now(timezone.utc).isoformat(),
                "status": "RESERVED",
            }
            atomic_write_json(self.path, led)
            return led

    def finalize(self, nonce: str, *, status: str, decoded_calls: int, summary_sha256: str | None = None) -> dict[str, Any]:
        with self._locked():
            led = self._read_raw()
            active = led.get("active_launch")
            if active is None or str(active.get("nonce")) != str(nonce):
                raise CycleLaunchCapError(f"Cannot finalize unknown/inactive nonce={nonce}")
            rec = dict(active)
            rec.update(
                {
                    "finalized_utc": datetime.now(timezone.utc).isoformat(),
                    "status": str(status),
                    "decoded_calls": int(decoded_calls),
                    "summary_sha256": summary_sha256,
                }
            )
            led["launches"].append(rec)
            led["active_launch"] = None
            atomic_write_json(self.path, led)
            return led

    def finalize_aborted_active(
        self,
        nonce: str,
        *,
        status: str,
        decoded_calls: int | None = None,
        summary_sha256: str | None = None,
    ) -> dict[str, Any]:
        with self._locked():
            led = self._read_raw()
            active = led.get("active_launch")
            if active is None or str(active.get("nonce")) != str(nonce):
                raise CycleLaunchCapError(f"Cannot finalize aborted inactive nonce={nonce}")
            rec = dict(active)
            rec.update(
                {
                    "finalized_utc": datetime.now(timezone.utc).isoformat(),
                    "status": str(status),
                    "decoded_calls": int(decoded_calls) if decoded_calls is not None else 0,
                    "summary_sha256": summary_sha256,
                    "aborted_external_supervisor": True,
                }
            )
            led["launches"].append(rec)
            led["active_launch"] = None
            atomic_write_json(self.path, led)
            return led


def flush_gpu_memory(device: torch.device) -> float:
    for _ in range(3):
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            return round(torch.cuda.memory_allocated(device) / (1024.0 ** 2), 2)
    return 0.0


def _cuda_allocated_mib(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            return round(torch.cuda.memory_allocated(device) / (1024.0 ** 2), 2)
    return 0.0


def _cuda_peak_allocated_mib(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            return round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2)
    return 0.0


def _load_real_k22_prior_only(*, hf_cache_dir: Path, device: torch.device) -> Any:
    from diffusers import KandinskyV22PriorPipeline

    prior_kw = {
        "revision": t051_core.EXPECTED_PRIOR_REV,
        "local_files_only": True,
        "torch_dtype": torch.float16,
        "low_cpu_mem_usage": False,
        "cache_dir": str(hf_cache_dir),
    }
    prior = KandinskyV22PriorPipeline.from_pretrained(t051_core.EXPECTED_PRIOR_REPO, **prior_kw).to(device)
    prior.set_progress_bar_config(disable=True)
    return prior


def _load_real_k22_decoder_only(*, hf_cache_dir: Path, device: torch.device) -> Any:
    from diffusers import DDPMScheduler, KandinskyV22Pipeline

    dec_kw = {
        "revision": t051_core.EXPECTED_DECODER_REV,
        "local_files_only": True,
        "torch_dtype": torch.float16,
        "low_cpu_mem_usage": False,
        "cache_dir": str(hf_cache_dir),
    }
    decoder = KandinskyV22Pipeline.from_pretrained(t051_core.EXPECTED_DECODER_REPO, **dec_kw).to(device)
    decoder.scheduler = DDPMScheduler.from_config(decoder.scheduler.config)
    decoder.set_progress_bar_config(disable=True)
    return decoder


def run_t055_check_config(
    *,
    task_dir: Path,
    owner_signed_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed CPU config & precomputed-latent verification before GPU execution."""
    task_dir = Path(task_dir).resolve()
    plan_path = task_dir / "receipts" / "t055_render_plan.json"
    abi_path = task_dir / "receipts" / "t055_decoder_abi_768_audit.json"
    npz_path = task_dir / "work" / "t055_precomputed_latents_768.npz"
    diag_path = task_dir / "receipts" / "t055_latent_diagnostics.json"
    repro_path = task_dir / "receipts" / "t053_v2_dev50_paired_bootstrap_repro.json"

    for p in (plan_path, abi_path, npz_path, diag_path, repro_path):
        if not p.is_file():
            raise T055Error(f"Missing required T055 prepared artifact: {p}")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    abi = json.loads(abi_path.read_text(encoding="utf-8"))

    if not plan.get("all_fixtures_ok") or not plan.get("zero_training_updates"):
        raise T055Error("T055 plan fixture/zero-update gate is not satisfied")
    custody = plan.get("custody", {})
    if (
        custody.get("legal_eval_partition") != "DEV50"
        or custody.get("reserve23_opened") is not False
        or custody.get("heldout50_opened") is not False
        or custody.get("excluded13_opened") is not False
    ):
        raise T055Error("Split custody violation in t055_render_plan.json")

    planned = int(plan.get("planned_decoder_calls", -1))
    jobs = list(plan.get("render_jobs", []))
    if planned <= 0 or planned > MAX_DECODER_CALLS_CEILING or len(jobs) != planned:
        raise T055Error(f"Planned decoder call ceiling invalid: planned={planned}, jobs={len(jobs)}")

    if (
        int(abi.get("height", -1)) != DECODER_HEIGHT
        or int(abi.get("width", -1)) != DECODER_WIDTH
        or int(abi.get("num_inference_steps", -1)) != DECODER_NUM_INFERENCE_STEPS
        or list(abi.get("latent_shape", [])) != [1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH]
        or abi.get("negative_prompt_motion_leak_free") is not True
    ):
        raise T055Error("Decoder 768x768 ABI audit mismatch")

    act_npz_sha = sha256_file(npz_path)
    if act_npz_sha != str(plan.get("precomputed_latents_npz_sha256", "")):
        raise T055Error("Precomputed latents NPZ SHA-256 mismatch")

    with np.load(npz_path, allow_pickle=False) as npz:
        for job in jobs:
            ek = str(job["embed_npz_key"])
            ik = str(job["init_latent_npz_key"])
            if ek not in npz or ik not in npz:
                raise T055Error(f"Missing NPZ key for job {job['job_id']}")
            e_arr = np.asarray(npz[ek], dtype=np.float32)
            i_arr = np.asarray(npz[ik], dtype=np.float16)
            if e_arr.shape != (1, 1280) or not np.all(np.isfinite(e_arr)):
                raise T055Error(f"Corrupt embedding {ek}")
            if i_arr.shape != (1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH) or not np.all(np.isfinite(i_arr)):
                raise T055Error(f"Corrupt init latent {ik}")

    manifest_sha = None
    if owner_signed_manifest_path is not None:
        mp = Path(owner_signed_manifest_path).resolve()
        if not mp.is_file():
            raise T055AuthorizationError(f"Missing owner signed manifest: {mp}")
        manifest_sha = sha256_file(mp)
        m_doc = json.loads(mp.read_text(encoding="utf-8"))
        if (
            m_doc.get("schema") != "stage-a-t055-owner-execution-manifest-v1"
            or m_doc.get("zero_optimizer_updates") is not True
            or m_doc.get("reserve23_sealed") is not True
            or m_doc.get("heldout50_sealed") is not True
            or m_doc.get("excluded13_sealed") is not True
            or not str(m_doc.get("nonce", "")).strip()
            or not str(m_doc.get("owner_signoff_id", "")).strip()
        ):
            raise T055AuthorizationError("Owner signed manifest schema/custody fields invalid")
        if str(m_doc.get("render_plan_sha256", "")) != sha256_file(plan_path):
            raise T055AuthorizationError("Owner signed manifest render_plan_sha256 mismatch")
        if str(m_doc.get("precomputed_latents_npz_sha256", "")) != act_npz_sha:
            raise T055AuthorizationError("Owner signed manifest precomputed_latents_npz_sha256 mismatch")

    return {
        "ok": True,
        "schema_version": T055_RUNNER_SCHEMA,
        "planned_decoder_calls": planned,
        "render_plan_sha256": sha256_file(plan_path),
        "precomputed_latents_npz_sha256": act_npz_sha,
        "owner_signed_manifest_sha256": manifest_sha,
    }


def _try_load_valid_existing_png(png_path: Path, *, expect_exact_decoder_dims: bool) -> Image.Image | None:
    if not png_path.is_file() or png_path.stat().st_size <= 0:
        return None
    try:
        with Image.open(png_path) as im:
            im.load()
            rgb = im.convert("RGB")
            w, h = rgb.size
            if expect_exact_decoder_dims and (w, h) != (DECODER_WIDTH, DECODER_HEIGHT):
                return None
            if w < 64 or h < 64:
                return None
            return rgb.copy()
    except Exception:
        return None


def _write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)


def _make_contact_sheet(
    *,
    title: str,
    row_specs: Sequence[tuple[str, Sequence[Image.Image | None]]],
    col_headers: Sequence[str],
    out_path: Path,
    tile_sz: int = 192,
) -> None:
    label_w = 220
    pad = 8
    header_h = 52
    n_rows = len(row_specs)
    n_cols = len(col_headers)
    w = label_w + n_cols * (tile_sz + pad) + pad
    h = header_h + n_rows * (tile_sz + pad) + pad
    canvas = Image.new("RGB", (w, h), color=(248, 249, 251))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(20, 20, 20))
    for c_i, ch in enumerate(col_headers):
        x = label_w + c_i * (tile_sz + pad) + 4
        draw.text((x, 30), ch, fill=(40, 40, 40))

    for r_i, (r_label, imgs) in enumerate(row_specs):
        y = header_h + r_i * (tile_sz + pad)
        draw.text((pad, y + tile_sz // 2 - 8), r_label, fill=(25, 25, 25))
        for c_i, im in enumerate(imgs):
            x = label_w + c_i * (tile_sz + pad)
            if im is None:
                draw.rectangle([x, y, x + tile_sz - 1, y + tile_sz - 1], outline=(200, 200, 200), fill=(235, 235, 235))
                draw.text((x + tile_sz // 2 - 12, y + tile_sz // 2 - 6), "N/A", fill=(120, 120, 120))
            else:
                thumb = im.resize((tile_sz, tile_sz), resample=Image.BICUBIC)
                canvas.paste(thumb, (x, y))
                draw.rectangle([x, y, x + tile_sz - 1, y + tile_sz - 1], outline=(180, 180, 180))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def _export_sequence_gif_and_mp4(
    *,
    frames_rgb: Sequence[Image.Image | None],
    gif_path: Path,
    mp4_path: Path | None = None,
    fps: float = 2.0,
) -> tuple[bool, bool]:
    """Export strictly ordered 6-frame RGB sequence (no frame-0 duplication!) to GIF and optional MP4."""
    valid_frames = [f.convert("RGB") for f in frames_rgb if f is not None]
    if len(valid_frames) != len(frames_rgb) or not valid_frames:
        return False, False
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / float(fps)))
    valid_frames[0].save(
        gif_path,
        format="GIF",
        save_all=True,
        append_images=valid_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    mp4_ok = False
    if mp4_path is not None:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure even dimensions for YUV420P
        arrs = []
        for fr in valid_frames:
            w, h = fr.size
            if w % 2 != 0 or h % 2 != 0:
                fr = fr.resize((w - (w % 2), h - (h % 2)), resample=Image.BICUBIC)
            arrs.append(np.asarray(fr, dtype=np.uint8))
        try:
            iio.imwrite(str(mp4_path), np.stack(arrs, axis=0), fps=float(fps))
            mp4_ok = mp4_path.is_file() and mp4_path.stat().st_size > 0
        except Exception:
            mp4_ok = False
    return gif_path.is_file() and gif_path.stat().st_size > 0, mp4_ok


def _build_phase_c_media_and_blinding(
    *,
    plan: Mapping[str, Any],
    work_dir: Path,
    receipts_dir: Path,
    analysis_dir: Path,
    rendered_by_job_id: Mapping[str, Image.Image | None],
) -> dict[str, Any]:
    cases = list(plan["cases"])
    real_dir = work_dir / "real_frames"
    ordered_dir = analysis_dir / "contact_sheets"
    blind_dir = analysis_dir / "blind_sheets"
    seq_dir = analysis_dir / "sequences"
    ordered_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)
    seq_dir.mkdir(parents=True, exist_ok=True)

    # Load extracted ground-truth TGIF frames
    real_imgs: dict[tuple[str, int], Image.Image] = {}
    for case in cases:
        cid = str(case["case_id"])
        for o in case["ords"]:
            p = real_dir / cid / f"real_t{int(o):02d}.png"
            if p.is_file():
                with Image.open(p) as im:
                    real_imgs[(cid, int(o))] = im.convert("RGB")

    def _seq_for(cid: str, d_seed: int, cond_id: str, ords: Sequence[int]) -> list[Image.Image | None]:
        anc_key = f"{cid}_s{d_seed}_anchor_z0_t{int(ords[0]):02d}"
        anc_im = rendered_by_job_id.get(anc_key)
        if cond_id == "persistence":
            return [anc_im for _ in ords]
        return [anc_im] + [rendered_by_job_id.get(f"{cid}_s{d_seed}_{cond_id}_t{int(o):02d}") for o in ords[1:]]

    ordered_files: list[str] = []
    gif_count = 0
    mp4_count = 0
    blind_pool: list[dict[str, Any]] = []

    for case in cases:
        cid = str(case["case_id"])
        ords = [int(x) for x in case["ords"]]
        col_headers = [f"t{o:02d}" for o in ords]

        # 1) Main & Native ordered sheets per seed
        for d_seed in DECODER_NOISE_SEEDS:
            real_seq = [real_imgs.get((cid, o)) for o in ords]
            rows: list[tuple[str, list[Image.Image | None]]] = [
                ("Real TGIF", real_seq),
                ("Native CLIP E0/Ef", [rendered_by_job_id.get(f"{cid}_s{d_seed}_native_e0_t{ords[0]:02d}")] + [None] * 4 + [rendered_by_job_id.get(f"{cid}_s{d_seed}_native_efinal_t{ords[-1]:02d}")]),
                ("Persistence z0", _seq_for(cid, d_seed, "persistence", ords)),
                ("Own Obs Proxy", _seq_for(cid, d_seed, "own_proxy", ords)),
                ("Stage1 (512u, s42)", _seq_for(cid, d_seed, "s1_s42_indep", ords)),
                ("ArmA SL1 (s42)", _seq_for(cid, d_seed, "arm_a_s42_indep", ords)),
                ("ArmB DirMag (s42)", _seq_for(cid, d_seed, "arm_b_s42_indep", ords)),
            ]
            fname = f"{cid}_s{d_seed}_main_ordered.png"
            _make_contact_sheet(
                title=f"STC-T055 Main | {cid} (TGIF={case['id_movi']}, N={case['n_frames']}) | Seed={d_seed}",
                row_specs=rows,
                col_headers=col_headers,
                out_path=ordered_dir / fname,
            )
            ordered_files.append(fname)

            for cond_lbl, cond_id in (
                ("own_proxy", "own_proxy"),
                ("persistence", "persistence"),
                ("s1_s42_indep", "s1_s42_indep"),
                ("arm_a_s42_indep", "arm_a_s42_indep"),
                ("arm_b_s42_indep", "arm_b_s42_indep"),
            ):
                seq = _seq_for(cid, d_seed, cond_id, ords)
                g_ok, m_ok = _export_sequence_gif_and_mp4(
                    frames_rgb=seq,
                    gif_path=seq_dir / cid / f"s{d_seed}_{cond_lbl}.gif",
                    mp4_path=seq_dir / cid / f"s{d_seed}_{cond_lbl}.mp4",
                )
                gif_count += int(g_ok)
                mp4_count += int(m_ok)

            # Export Real TGIF 6-frame ref once per case (under seed 17 pass)
            if d_seed == DECODER_NOISE_SEEDS[0]:
                g_ok, m_ok = _export_sequence_gif_and_mp4(
                    frames_rgb=real_seq,
                    gif_path=seq_dir / cid / "real_tgif_6f.gif",
                    mp4_path=seq_dir / cid / "real_tgif_6f.mp4",
                )
                gif_count += int(g_ok)
                mp4_count += int(m_ok)

            blind_pool.append(
                {
                    "panel_kind": "main_indep",
                    "case_id": cid,
                    "id_movi": case["id_movi"],
                    "decoder_seed": d_seed,
                    "ords": ords,
                    "arms": ["persistence", "own_proxy", "s1_s42_indep", "arm_a_s42_indep", "arm_b_s42_indep"],
                }
            )

        # 2) Recursive ordered sheets (c01, c03)
        if cid in ("c01", "c03"):
            for d_seed in DECODER_NOISE_SEEDS:
                real_seq = [real_imgs.get((cid, o)) for o in ords]
                rows_rec: list[tuple[str, list[Image.Image | None]]] = [
                    ("Real TGIF", real_seq),
                    ("ArmA Indep", _seq_for(cid, d_seed, "arm_a_s42_indep", ords)),
                    ("ArmA RecFixed", _seq_for(cid, d_seed, "arm_a_s42_rec_fixed", ords)),
                    ("ArmA RecGeoFB", _seq_for(cid, d_seed, "arm_a_s42_rec_geofeedback", ords)),
                    ("ArmB Indep", _seq_for(cid, d_seed, "arm_b_s42_indep", ords)),
                    ("ArmB RecFixed", _seq_for(cid, d_seed, "arm_b_s42_rec_fixed", ords)),
                    ("ArmB RecGeoFB", _seq_for(cid, d_seed, "arm_b_s42_rec_geofeedback", ords)),
                ]
                fname_rec = f"{cid}_s{d_seed}_recursive_ordered.png"
                _make_contact_sheet(
                    title=f"STC-T055 Recursive | {cid} (TGIF={case['id_movi']}, N={case['n_frames']}) | Seed={d_seed}",
                    row_specs=rows_rec,
                    col_headers=col_headers,
                    out_path=ordered_dir / fname_rec,
                )
                ordered_files.append(fname_rec)
                for cond_id in (
                    "arm_a_s42_rec_fixed",
                    "arm_a_s42_rec_geofeedback",
                    "arm_b_s42_rec_fixed",
                    "arm_b_s42_rec_geofeedback",
                ):
                    seq = _seq_for(cid, d_seed, cond_id, ords)
                    g_ok, m_ok = _export_sequence_gif_and_mp4(
                        frames_rgb=seq,
                        gif_path=seq_dir / cid / f"s{d_seed}_{cond_id}.gif",
                        mp4_path=seq_dir / cid / f"s{d_seed}_{cond_id}.mp4",
                    )
                    gif_count += int(g_ok)
                    mp4_count += int(m_ok)

                blind_pool.append(
                    {
                        "panel_kind": "recursive_compare",
                        "case_id": cid,
                        "id_movi": case["id_movi"],
                        "decoder_seed": d_seed,
                        "ords": ords,
                        "arms": [
                            "arm_a_s42_indep",
                            "arm_a_s42_rec_fixed",
                            "arm_a_s42_rec_geofeedback",
                            "arm_b_s42_indep",
                            "arm_b_s42_rec_fixed",
                            "arm_b_s42_rec_geofeedback",
                        ],
                    }
                )

        # 3) Cross-seed ordered sheet (c02, seed 17)
        if cid == "c02":
            rows_cs: list[tuple[str, list[Image.Image | None]]] = [
                ("Real TGIF", [real_imgs.get((cid, o)) for o in ords]),
                ("S1 seed17", _seq_for(cid, 17, "s1_s17_indep", ords)),
                ("S1 seed42", _seq_for(cid, 17, "s1_s42_indep", ords)),
                ("S1 seed101", _seq_for(cid, 17, "s1_s101_indep", ords)),
                ("ArmA seed17", _seq_for(cid, 17, "arm_a_s17_indep", ords)),
                ("ArmA seed42", _seq_for(cid, 17, "arm_a_s42_indep", ords)),
                ("ArmA seed101", _seq_for(cid, 17, "arm_a_s101_indep", ords)),
                ("ArmB seed17", _seq_for(cid, 17, "arm_b_s17_indep", ords)),
                ("ArmB seed42", _seq_for(cid, 17, "arm_b_s42_indep", ords)),
                ("ArmB seed101", _seq_for(cid, 17, "arm_b_s101_indep", ords)),
            ]
            fname_cs = "c02_s17_cross_seed_ordered.png"
            _make_contact_sheet(
                title=f"STC-T055 Cross-Seed | c02 (TGIF={case['id_movi']}, N={case['n_frames']}) | NoiseSeed=17",
                row_specs=rows_cs,
                col_headers=col_headers,
                out_path=ordered_dir / fname_cs,
            )
            ordered_files.append(fname_cs)

    # Deterministic blinded sheets (zero arm identity leaks in titles or CSV!)
    rng = random.Random(20261210)
    shuffled_panels = list(blind_pool)
    rng.shuffle(shuffled_panels)
    rubric_rows: list[dict[str, Any]] = []
    private_key_rows: list[dict[str, Any]] = []
    opt_labels = ("Option A", "Option B", "Option C", "Option D", "Option E", "Option F")

    for b_idx, panel in enumerate(shuffled_panels, start=1):
        cid = str(panel["case_id"])
        d_seed = int(panel["decoder_seed"])
        ords = [int(x) for x in panel["ords"]]
        bs_id = f"BLIND_{b_idx:02d}"
        perm = list(panel["arms"])
        rng.shuffle(perm)
        rows_b: list[tuple[str, list[Image.Image | None]]] = [
            ("Real Ref Frames", [real_imgs.get((cid, o)) for o in ords]),
        ]
        for o_i, arm in enumerate(perm):
            lbl = opt_labels[o_i]
            rows_b.append((lbl, _seq_for(cid, d_seed, arm, ords)))
            rubric_rows.append(
                {
                    "blind_sheet_id": bs_id,
                    "panel_kind": panel["panel_kind"],
                    "case_id": cid,
                    "decoder_seed": d_seed,
                    "candidate_label": lbl,
                    "base_frame_usable": "",
                    "temporal_progression_clarity": "",
                    "motion_fidelity_vs_ref": "",
                    "identity_retention": "",
                    "rank_best_1_to_k": "",
                    "reviewer_notes": "",
                }
            )
            private_key_rows.append(
                {
                    "blind_sheet_id": bs_id,
                    "panel_kind": panel["panel_kind"],
                    "case_id": cid,
                    "decoder_seed": d_seed,
                    "candidate_label": lbl,
                    "true_condition_id": arm,
                }
            )
        _make_contact_sheet(
            title=f"STC-T055 Blind Review | {bs_id} | Panel={panel['panel_kind']} | NoiseSeed={d_seed}",
            row_specs=rows_b,
            col_headers=[f"t{o:02d}" for o in ords],
            out_path=blind_dir / f"{bs_id}.png",
        )

    _write_csv_atomic(
        analysis_dir / "t055_blind_scoring_template.csv",
        [
            "blind_sheet_id",
            "panel_kind",
            "case_id",
            "decoder_seed",
            "candidate_label",
            "base_frame_usable",
            "temporal_progression_clarity",
            "motion_fidelity_vs_ref",
            "identity_retention",
            "rank_best_1_to_k",
            "reviewer_notes",
        ],
        rubric_rows,
    )
    atomic_write_json(
        receipts_dir / "t055_blind_key_PRIVATE.json",
        {"schema_version": "stage-a-t055-blind-key-private-v1", "mappings": private_key_rows},
    )
    return {
        "ordered_sheets_count": len(ordered_files),
        "blind_sheets_count": len(shuffled_panels),
        "blind_rubric_rows": len(rubric_rows),
        "gif_files_count": gif_count,
        "mp4_files_count": mp4_count,
    }


def execute_t055_visual_pipeline(
    *,
    task_dir: Path,
    owner_signed_manifest_path: Path | None,
    nonce: str,
    owner_decoder_authorized: bool,
    hardware_profile: str = "local_rtx5080_laptop",
    device: str = "cuda:0",
    heartbeat_path: Path | None = None,
    thermal_config_path: Path = DEFAULT_THERMAL_CFG_PATH,
    hf_cache_dir: Path | None = None,
    resume_existing: bool = True,
    pipeline_factory: Any = _SYNTHETIC_TEST_TOKEN,
    thermal_query_fn: Callable[[], dict[str, Any]] | None = None,
    max_calls_override: int | None = None,
    proactive_pause_temp_c: float = 72.0,
    proactive_resume_temp_c: float = 66.0,
    inter_call_pause_sec: float = 0.5,
) -> dict[str, Any]:
    """Execute fail-closed phased K22 768x768 50-step visual inference."""
    if not owner_decoder_authorized:
        raise T055AuthorizationError("STC-T055 GPU decoding requires explicit --owner-decoder-authorized")
    if hardware_profile not in HARDWARE_PROFILES:
        raise T055Error(f"Unsupported hardware_profile={hardware_profile}")

    task_dir = Path(task_dir).resolve()
    receipts_dir = task_dir / "receipts"
    work_dir = task_dir / "work"
    analysis_dir = task_dir / "analysis"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    is_synthetic = pipeline_factory is not _SYNTHETIC_TEST_TOKEN
    cfg_check = run_t055_check_config(task_dir=task_dir, owner_signed_manifest_path=owner_signed_manifest_path)
    plan = json.loads((receipts_dir / "t055_render_plan.json").read_text(encoding="utf-8"))
    npz_path = task_dir / str(plan["precomputed_latents_npz_relpath"])
    jobs = list(plan["render_jobs"])
    planned = int(cfg_check["planned_decoder_calls"])
    eff_max_calls = planned if max_calls_override is None else min(planned, int(max_calls_override))
    if eff_max_calls > MAX_DECODER_CALLS_CEILING:
        raise T055Error(f"eff_max_calls={eff_max_calls} exceeds 250")

    ledger_path = receipts_dir / "t055_launch_ledger_v1.json"
    ledger = None if is_synthetic else T055LaunchLedger(ledger_path)
    reserved_ok = False
    if ledger is not None:
        ledger.reserve(
            nonce,
            hardware_profile=hardware_profile,
            manifest_sha256=str(cfg_check["owner_signed_manifest_sha256"] or ""),
        )
        reserved_ok = True

    hb_reader: ThermalHeartbeatReader | None = None
    if heartbeat_path is not None:
        raw_tcfg = json.loads(Path(thermal_config_path).read_text(encoding="utf-8"))
        eff_tcfg = apply_wp1_hardware_profile(raw_tcfg, hardware_profile=hardware_profile)
        hb_reader = ThermalHeartbeatReader(heartbeat_path, eff_tcfg)

    dev = torch.device(device)
    eff_query = thermal_query_fn or (query_local_rtx5080_snapshot if not is_synthetic else None)
    eff_hf = hf_cache_dir or t051_core.default_hf_transformers_cache_dir()

    decoded_calls_used = 0
    resumed_existing_renders = 0
    prior_calls_used = 0
    thermal_pacing_events = 0
    thermal_pacing_sec = 0.0
    thermal_pacing_cap_events = 0
    status_final = "COMPLETED"

    jsonl_path = receipts_dir / "t055_render_progress.jsonl"
    rendered_by_job_id: dict[str, Image.Image | None] = {}
    render_rows: list[dict[str, Any]] = []
    gpu_phases: dict[str, Any] = {
        "splitter_gpu_mib": 0.0,
        "phase_a_prior_loaded_allocated_mib": 0.0,
        "phase_a_peak_allocated_mib": 0.0,
        "phase_a_post_unload_allocated_mib": 0.0,
        "phase_a_prior_unloaded_before_decoder": False,
        "phase_b_decoder_loaded_allocated_mib": 0.0,
        "phase_b_peak_allocated_mib": 0.0,
        "phase_b_post_unload_allocated_mib": 0.0,
        "decoder_movq_scale_factor_verified": None,
    }
    repeat_results: list[dict[str, Any]] = []
    summary_path = receipts_dir / "t055_execution_summary.json"

    def _reset_peak() -> None:
        if dev.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(dev):
                torch.cuda.reset_peak_memory_stats(dev)

    try:
        if hb_reader is not None:
            hb_reader.read_fresh(phase="start", require_advance=False)

        phased_hooks: Mapping[str, Any] | None = None
        if is_synthetic:
            fac_res = pipeline_factory()
            phased_hooks = fac_res if isinstance(fac_res, Mapping) else None
            if phased_hooks is None:
                raise T055Error("Synthetic pipeline_factory must return hook dict {load_prior, unload_prior, load_decoder, unload_decoder}")

        # ---- Phase A: K22 Prior ONLY -> negative prompt embedding -> unload <256 MiB ----
        _reset_peak()
        prior = phased_hooks["load_prior"]() if is_synthetic else _load_real_k22_prior_only(hf_cache_dir=eff_hf, device=dev)
        gpu_phases["phase_a_prior_loaded_allocated_mib"] = _cuda_allocated_mib(dev)
        if prior_calls_used >= PRIOR_CALLS_CAP:
            raise T055Error("Prior calls cap exceeded")
        neg_gen = torch.Generator(device=dev.type if dev.type == "cuda" else "cpu").manual_seed(NEGATIVE_PRIOR_SEED)
        prior_calls_used += 1
        with torch.no_grad():
            neg_emb = prior(
                prompt=NEGATIVE_PROMPT_STANDARD,
                num_inference_steps=NEGATIVE_PRIOR_STEPS,
                num_images_per_prompt=1,
                generator=neg_gen,
            ).image_embeds.to(dtype=torch.float16)
        neg_emb_cpu = neg_emb.detach().to("cpu", dtype=torch.float16).contiguous()
        neg_emb_sha = sha256_bytes(neg_emb_cpu.numpy().tobytes())
        gpu_phases["phase_a_peak_allocated_mib"] = _cuda_peak_allocated_mib(dev)
        del neg_emb
        if is_synthetic and "unload_prior" in phased_hooks:
            phased_hooks["unload_prior"](prior)
        else:
            try:
                prior.to("cpu")
            except Exception:
                pass
        del prior
        post_a_mib = flush_gpu_memory(dev)
        gpu_phases["phase_a_post_unload_allocated_mib"] = post_a_mib
        if not is_synthetic and dev.type == "cuda" and post_a_mib >= MAX_POST_PHASE_RESIDUAL_MIB:
            raise T055Error(f"Prior GPU memory failed to unload cleanly before Decoder: {post_a_mib:.2f} MiB")
        gpu_phases["phase_a_prior_unloaded_before_decoder"] = True

        # ---- Phase B: K22 Decoder ONLY (768x768, 50 steps) -> unload <256 MiB ----
        _reset_peak()
        decoder = phased_hooks["load_decoder"]() if is_synthetic else _load_real_k22_decoder_only(hf_cache_dir=eff_hf, device=dev)
        gpu_phases["phase_b_decoder_loaded_allocated_mib"] = _cuda_allocated_mib(dev)
        movq_sf = getattr(decoder, "movq_scale_factor", 8)
        if (DECODER_HEIGHT // int(movq_sf), DECODER_WIDTH // int(movq_sf)) != (LATENT_HEIGHT, LATENT_WIDTH):
            raise T055Error(
                f"Decoder movq_scale_factor={movq_sf} mismatches 768x768 latent {(LATENT_HEIGHT, LATENT_WIDTH)}"
            )
        gpu_phases["decoder_movq_scale_factor_verified"] = int(movq_sf)
        neg_emb_dev = neg_emb_cpu.to(device=dev, dtype=torch.float16)

        def _invoke_decoder(emb_f32: torch.Tensor, init_lat: torch.Tensor, d_seed: int) -> tuple[Image.Image | None, str, str | None]:
            nonlocal decoded_calls_used, thermal_pacing_events, thermal_pacing_sec, thermal_pacing_cap_events
            if decoded_calls_used >= eff_max_calls or (resumed_existing_renders + decoded_calls_used) >= MAX_DECODER_CALLS_CEILING:
                raise T055Error(f"Hard decoder call cap reached ({resumed_existing_renders}+{decoded_calls_used}/{MAX_DECODER_CALLS_CEILING})")
            snap = hb_reader.read_fresh(phase="loop", require_advance=False) if hb_reader is not None else (eff_query() if eff_query is not None else None)
            if hardware_profile == "local_rtx5080_laptop" and snap is not None and float(snap["gpu_temp_c"]) >= float(proactive_pause_temp_c):
                thermal_pacing_events += 1
                cool_t0 = time.monotonic()
                while float(snap["gpu_temp_c"]) > float(proactive_resume_temp_c):
                    if (time.monotonic() - cool_t0) >= 90.0:
                        thermal_pacing_cap_events += 1
                        break
                    time.sleep(1.0)
                    snap = hb_reader.read_fresh(phase="loop", require_advance=False) if hb_reader is not None else (eff_query() if eff_query is not None else snap)
                thermal_pacing_sec += time.monotonic() - cool_t0
            decoded_calls_used += 1
            try:
                g = torch.Generator(device=dev.type if dev.type == "cuda" else "cpu").manual_seed(int(d_seed))
                lat_dev = init_lat.to(device=dev, dtype=torch.float16)
                with torch.no_grad():
                    im = decoder(
                        image_embeds=emb_f32.to(device=dev, dtype=torch.float16).reshape(1, 1280),
                        negative_image_embeds=neg_emb_dev,
                        height=DECODER_HEIGHT,
                        width=DECODER_WIDTH,
                        num_inference_steps=DECODER_NUM_INFERENCE_STEPS,
                        guidance_scale=DECODER_GUIDANCE_SCALE,
                        latents=lat_dev.clone(),
                        generator=g,
                    ).images[0]
                if not is_synthetic and inter_call_pause_sec > 0.0:
                    time.sleep(float(inter_call_pause_sec))
                return im, "OK", None
            except Exception as exc:
                return None, f"ERROR:{type(exc).__name__}", str(exc)[:180]

        with np.load(npz_path, allow_pickle=False) as npz:
            for job in jobs:
                jid = str(job["job_id"])
                png_path = work_dir / str(job["png_relpath"])
                png_path.parent.mkdir(parents=True, exist_ok=True)
                emb_t = torch.from_numpy(np.array(npz[job["embed_npz_key"]], dtype=np.float32, copy=True))
                init_t = torch.from_numpy(np.array(npz[job["init_latent_npz_key"]], dtype=np.float16, copy=True))
                d_seed = int(job["decoder_seed"])

                cached_im = (
                    _try_load_valid_existing_png(png_path, expect_exact_decoder_dims=not is_synthetic)
                    if (resume_existing and not bool(job["is_repeat_probe"]))
                    else None
                )
                if cached_im is not None:
                    im = cached_im
                    st = "OK"
                    err_msg = None
                    origin = "RESUMED_EXISTING"
                    resumed_existing_renders += 1
                    png_sha = sha256_file(png_path)
                else:
                    im, st, err_msg = _invoke_decoder(emb_t, init_t, d_seed)
                    png_sha = None
                    if im is not None:
                        im.save(png_path, format="PNG")
                        png_sha = sha256_file(png_path)
                    origin = f"LAUNCH:{nonce}"

                rendered_by_job_id[jid] = im
                row = {
                    "job_id": jid,
                    "block": str(job["block"]),
                    "case_id": str(job["case_id"]),
                    "id_movi": str(job["id_movi"]),
                    "decoder_seed": d_seed,
                    "condition_id": str(job["condition_id"]),
                    "target_ordinal": int(job["target_ordinal"]),
                    "is_repeat_probe": bool(job["is_repeat_probe"]),
                    "repeat_of_job_id": job.get("repeat_of_job_id") or "",
                    "render_origin": origin,
                    "embed_sha256": str(job["embed_sha256"]),
                    "init_latent_sha256": str(job["init_latent_sha256"]),
                    "negative_image_embeds_sha256": neg_emb_sha,
                    "status": st,
                    "error_detail": err_msg or "",
                    "png_sha256": png_sha or "",
                    "png_relpath": str(job["png_relpath"]),
                }
                render_rows.append(row)
                with jsonl_path.open("a", encoding="utf-8") as jf:
                    jf.write(json.dumps(row, sort_keys=True) + "\n")

                if bool(job["is_repeat_probe"]) and job.get("repeat_of_job_id"):
                    orig_id = str(job["repeat_of_job_id"])
                    orig_im = rendered_by_job_id.get(orig_id)
                    orig_p = work_dir / f"raw_renders/{job['case_id']}/{orig_id}.png"
                    orig_sha = sha256_file(orig_p) if orig_p.is_file() else None
                    max_px = (
                        int(np.max(np.abs(np.asarray(im, dtype=np.int16) - np.asarray(orig_im, dtype=np.int16))))
                        if (im is not None and orig_im is not None)
                        else None
                    )
                    repeat_results.append(
                        {
                            "repeat_job_id": jid,
                            "orig_job_id": orig_id,
                            "status": st,
                            "orig_png_sha256": orig_sha,
                            "repeat_png_sha256": png_sha,
                            "identical_png_sha256": bool(orig_sha is not None and orig_sha == png_sha),
                            "max_pixel_abs_diff": max_px,
                        }
                    )

        gpu_phases["phase_b_peak_allocated_mib"] = _cuda_peak_allocated_mib(dev)
        del neg_emb_dev
        if is_synthetic and "unload_decoder" in phased_hooks:
            phased_hooks["unload_decoder"](decoder)
        else:
            try:
                decoder.to("cpu")
            except Exception:
                pass
        del decoder
        gpu_phases["phase_b_post_unload_allocated_mib"] = flush_gpu_memory(dev)

        # ---- Phase C: CPU packaging -> contact sheets, GIF/MP4, blind sheets ----
        _write_csv_atomic(
            receipts_dir / "t055_render_receipts.csv",
            [
                "job_id",
                "block",
                "case_id",
                "id_movi",
                "decoder_seed",
                "condition_id",
                "target_ordinal",
                "is_repeat_probe",
                "repeat_of_job_id",
                "render_origin",
                "embed_sha256",
                "init_latent_sha256",
                "negative_image_embeds_sha256",
                "status",
                "error_detail",
                "png_sha256",
                "png_relpath",
            ],
            render_rows,
        )
        media_summary = _build_phase_c_media_and_blinding(
            plan=plan,
            work_dir=work_dir,
            receipts_dir=receipts_dir,
            analysis_dir=analysis_dir,
            rendered_by_job_id=rendered_by_job_id,
        )

        failed = sum(1 for r in render_rows if r["status"] != "OK")
        status_final = "COMPLETED" if failed == 0 else "COMPLETED_WITH_RENDER_ERRORS"
        summary_doc = {
            "schema_version": T055_RUNNER_SCHEMA,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": status_final,
            "nonce": str(nonce),
            "hardware_profile": str(hardware_profile),
            "zero_optimizer_updates": True,
            "decoder_abi": {
                "height": DECODER_HEIGHT,
                "width": DECODER_WIDTH,
                "latent_shape": [1, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH],
                "num_inference_steps": DECODER_NUM_INFERENCE_STEPS,
                "guidance_scale": DECODER_GUIDANCE_SCALE,
                "dtype": DECODER_DTYPE,
            },
            "prior_calls_used": prior_calls_used,
            "new_decoder_calls_this_launch": decoded_calls_used,
            "resumed_existing_renders": resumed_existing_renders,
            "total_jobs_accounted": len(render_rows),
            "failed_renders": failed,
            "negative_image_embeds_sha256": neg_emb_sha,
            "repeatability_probes": repeat_results,
            "thermal_pacing": {
                "events": thermal_pacing_events,
                "cap_events_90s": thermal_pacing_cap_events,
                "total_pacing_sec": round(thermal_pacing_sec, 2),
                "pause_threshold_c": proactive_pause_temp_c,
                "resume_threshold_c": proactive_resume_temp_c,
            },
            "gpu_staging_phases": gpu_phases,
            "media_summary": media_summary,
        }
        atomic_write_json(summary_path, summary_doc)
        return summary_doc
    except Exception:
        status_final = "ABORTED_EXCEPTION"
        raise
    finally:
        if ledger is not None and reserved_ok:
            s_sha = sha256_file(summary_path) if summary_path.is_file() else None
            ledger.finalize(
                nonce,
                status=status_final,
                decoded_calls=decoded_calls_used,
                summary_sha256=s_sha,
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="STC-T055 Frozen Historical Visual Runner (v1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-and-check")
    p_prep.add_argument("--task-dir", required=True)
    p_prep.add_argument("--device", default="cpu")

    p_chk = sub.add_parser("check-config")
    p_chk.add_argument("--task-dir", required=True)
    p_chk.add_argument("--owner-signed-manifest", default=None)

    p_run = sub.add_parser("run-visual")
    p_run.add_argument("--task-dir", required=True)
    p_run.add_argument("--owner-signed-manifest", required=True)
    p_run.add_argument("--nonce", required=True)
    p_run.add_argument("--owner-decoder-authorized", action="store_true")
    p_run.add_argument("--hardware-profile", default="local_rtx5080_laptop")
    p_run.add_argument("--device", default="cuda:0")
    p_run.add_argument("--heartbeat-path", default=None)
    p_run.add_argument("--no-resume-existing", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "prepare-and-check":
        res = build_t055_prepare_and_check(
            out_task_dir=Path(args.task_dir),
            device=torch.device(args.device),
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if args.cmd == "check-config":
        res = run_t055_check_config(
            task_dir=Path(args.task_dir),
            owner_signed_manifest_path=Path(args.owner_signed_manifest) if args.owner_signed_manifest else None,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if args.cmd == "run-visual":
        res = execute_t055_visual_pipeline(
            task_dir=Path(args.task_dir),
            owner_signed_manifest_path=Path(args.owner_signed_manifest),
            nonce=args.nonce,
            owner_decoder_authorized=bool(args.owner_decoder_authorized),
            hardware_profile=args.hardware_profile,
            device=args.device,
            heartbeat_path=Path(args.heartbeat_path) if args.heartbeat_path else None,
            resume_existing=not bool(args.no_resume_existing),
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
