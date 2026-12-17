#!/usr/bin/env python3
"""T048 WP1 Bounded Vectorization Runtime (v1).

Reuses verified VP1 K22 cache contracts (`stc_track_b_s3p_vp1_runtime_v1`) so:
- All 40 VP1 visual + source-only prior (`model_text_k22`) caches hit with 0 re-encode.
- At most 80 newly admitted TRAIN clips (<= 2 chunks of <= 40 clips) are decoded and vectorized.
- Separate L1 Natural (`120` bundles) and L1 Typed (`120` bundles) CLIP text caches are materialized.
- Source-only prior (`z_0`) stays byte-for-byte identical between Natural and Typed arms.
- Fixed repeat gate verifies fp16 visual/text/prior serialization parity with 0 extra video decodes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_track_b_s3p_vp1_runtime_v1 import (  # noqa: E402
    COMPAT_PROFILE_ID,
    ActualResourceAccountingLedger,
    BudgetExceededError,
    CacheCustodyError,
    DisjointCacheStoreV1,
    ThermalHeartbeatReader,
    VP1RuntimeError,
    VerifiedLocalTokenizerGate,
    _SYNTHETIC_TEST_TOKEN as _VP1_SYNTHETIC_TOKEN,
    atomic_write_json,
    build_prior_cache_key_v2,
    build_real_k22_runtime_adapters_v1,
    build_text_cache_key_v2,
    build_visual_cache_key_v2,
    canonical_json_bytes,
    decode_and_verify_npy_bytes,
    encode_npy_array,
    probe_and_stream_decode_rgb24_v1,
    sha256_bytes,
    sha256_file,
    verify_local_model_assets_v1,
)

WP1_RUNTIME_SCHEMA = "stc-t048-wp1-vectorize-v1"
MAX_NEW_CLIPS_PER_CHUNK = 40
MAX_NEW_CLIPS_TOTAL = 80
_SYNTHETIC_TEST_TOKEN = object()

VP1_BASELINE_RUNTIME_VERSIONS: dict[str, str] = {
    "diffusers": "0.42.1",
    "huggingface_hub": "2.4.0",
    "pillow": "13.0.0",
    "safetensors": "0.8.0",
    "tokenizers": "0.23.3",
    "torch": "2.11.0+cu126",
    "transformers": "5.22.2",
}

LOCAL_RTX5080_POLICY_OVERRIDES: dict[str, Any] = {
    "gpu_temp_start_max_c": 75.0,
    "gpu_temp_warning_c": 79.0,
    "gpu_temp_abort_c": 81.0,
    "shared_gpu_owner_headroom_mib": 2048,
    "task_vram_ceiling_mib": 12288,
}


def apply_wp1_hardware_profile(cfg: Mapping[str, Any], hardware_profile: str = "server_v100s") -> dict[str, Any]:
    out = json.loads(json.dumps(dict(cfg)))
    if hardware_profile == "server_v100s":
        return out
    if hardware_profile == "local_rtx5080_laptop":
        pol = out.setdefault("thermal_and_vram_policy", {})
        pol.update(LOCAL_RTX5080_POLICY_OVERRIDES)
        ex = out.setdefault("execution_policy", {})
        ex["target_gpu_uuid"] = "GPU-d8b53edf-4f35-8089-ec39-ef67ee4f3614"
        ex["target_gpu_index"] = 0
        return out
    raise T048WP1Error(f"Unsupported hardware_profile: {hardware_profile!r}")


def _resolve_vp1_runtime_versions(
    *,
    hardware_profile: str,
    execution_mode: str,
    active_rt_versions: Mapping[str, str],
    vp1_runtime_versions_override: Mapping[str, str] | None,
) -> dict[str, str]:
    if vp1_runtime_versions_override is not None:
        return dict(vp1_runtime_versions_override)
    if execution_mode == "REAL_LOCAL_PINNED_ASSETS" and hardware_profile == "local_rtx5080_laptop":
        return dict(VP1_BASELINE_RUNTIME_VERSIONS)
    return dict(active_rt_versions)


def _imageio_ffmpeg_stream_decode_rgb24_v1(
    *,
    video_path: Path,
    expected_frames: int,
    expected_width: int,
    expected_height: int,
    expected_time_base: str,
    expected_avg_frame_rate: str,
    expected_pts_list: list[int],
    expected_pts_sha256: str,
    batch_size: int,
    max_live_rgb_buffer_bytes: int,
    ffprobe_timeout_sec: float,
    ffmpeg_timeout_sec: float,
    on_batch: Callable[[int, bytes, int, int], None],
) -> dict[str, Any]:
    """Local bundled ffmpeg RGB24 decoder enforcing exact time_base, frame_rate, dimensions, and PTS parity."""
    import imageio_ffmpeg  # type: ignore

    _ = ffprobe_timeout_sec
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    frame_bytes = expected_width * expected_height * 3
    batch_bytes_target = batch_size * frame_bytes
    if batch_bytes_target > max_live_rgb_buffer_bytes:
        raise BudgetExceededError(
            f"single batch RGB buffer {batch_bytes_target} > max_live_rgb_buffer_bytes {max_live_rgb_buffer_bytes}"
        )

    proc = subprocess.Popen(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-nostdin",
            "-v",
            "info",
            "-xerror",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-vf",
            "showinfo",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-threads",
            "1",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    stderr_chunks: list[bytes] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        while True:
            ch = proc.stderr.read(65536)
            if not ch:
                break
            stderr_chunks.append(ch)

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()

    start_mono = time.monotonic()
    total_rgb_bytes = 0
    num_batches = expected_frames // batch_size

    try:
        for b_idx in range(num_batches):
            if (time.monotonic() - start_mono) > ffmpeg_timeout_sec:
                proc.kill()
                raise VP1RuntimeError(f"ffmpeg decode exceeded timeout {ffmpeg_timeout_sec}s")
            buf = bytearray()
            while len(buf) < batch_bytes_target:
                chunk = proc.stdout.read(batch_bytes_target - len(buf))
                if not chunk:
                    break
                buf.extend(chunk)
            if len(buf) != batch_bytes_target:
                raise VP1RuntimeError(f"unexpected EOF during RGB batch {b_idx}: got {len(buf)} != {batch_bytes_target}")
            total_rgb_bytes += len(buf)
            on_batch(b_idx, bytes(buf), expected_width, expected_height)
            del buf

        trailing = proc.stdout.read(16)
        if trailing:
            raise VP1RuntimeError(f"extra decoded frame bytes beyond {expected_frames} frames")
        rc = proc.wait(timeout=max(1.0, ffmpeg_timeout_sec - (time.monotonic() - start_mono)))
    except Exception:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3.0)
        raise
    finally:
        err_thread.join(timeout=5.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None and not pipe.closed:
                try:
                    pipe.close()
                except Exception:
                    pass

    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
    if rc != 0:
        raise VP1RuntimeError(f"imageio_ffmpeg failed rc={rc}: {stderr_text[-400:]}")

    cfg_m = re.search(r"config in time_base:\s*([^\s,]+),\s*frame_rate:\s*([^\s,]+)", stderr_text)
    if not cfg_m or (cfg_m.group(1), cfg_m.group(2)) != (expected_time_base, expected_avg_frame_rate):
        raise VP1RuntimeError(
            f"stream contract mismatch in showinfo: got={cfg_m.groups() if cfg_m else None}, expected={(expected_time_base, expected_avg_frame_rate)}"
        )
    sizes = set(re.findall(r"\bs:(\d+x\d+)\b", stderr_text))
    if sizes != {f"{expected_width}x{expected_height}"}:
        raise VP1RuntimeError(f"frame dimension mismatch in showinfo: got={sorted(sizes)}, expected={expected_width}x{expected_height}")

    ordered = re.findall(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:", stderr_text)
    parsed = [(int(n), int(p)) for n, p in ordered]
    if parsed != list(enumerate(expected_pts_list)):
        raise VP1RuntimeError(f"decoded showinfo presentation order/PTS mismatch: count={len(parsed)}")
    decoded_pts_sha = sha256_bytes(canonical_json_bytes([p for _, p in parsed]))
    if decoded_pts_sha != expected_pts_sha256:
        raise VP1RuntimeError(f"decoded pts_sha256 mismatch: {decoded_pts_sha} != {expected_pts_sha256}")

    return {
        "decoder_backend": "imageio_ffmpeg",
        "frame_count": expected_frames,
        "width": expected_width,
        "height": expected_height,
        "total_rgb_bytes": total_rgb_bytes,
    }


class T048WP1Error(RuntimeError):
    """Fail-closed T048 WP1 error."""


def _with_allowlist_clips(cfg: Mapping[str, Any], allowlist: Mapping[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(dict(cfg)))
    cad = out.setdefault("cohort_and_admission", {})
    clips_map = cad.setdefault("clips", {})
    for c in allowlist["clips"]:
        sid = str(c["sample_id"])
        if sid not in clips_map:
            clips_map[sid] = {"sample_id": sid, "time_base": str(c["time_base"])}
        elif str(clips_map[sid]["time_base"]) != str(c["time_base"]):
            raise T048WP1Error(f"VP1 time_base mismatch for {sid}: {clips_map[sid]['time_base']} != {c['time_base']}")
    return out


def _ledger_commit(ledger: ActualResourceAccountingLedger, key: str, delta: int) -> None:
    ledger.reserve({key: int(delta)})
    ledger.record_attempt(key, int(delta))
    ledger.record_complete({key: int(delta)})


def build_t048_wp1_config(template_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Derive bounded T048 WP1 config preserving exact K22 profile, thermal, and VRAM policies."""
    cfg = json.loads(json.dumps(dict(template_cfg)))
    cfg["schema_version"] = WP1_RUNTIME_SCHEMA
    cfg["task_id"] = "T048"
    cfg["gate_name"] = "T048_WP1_L1_VP2_VECTORIZATION"
    cfg["gate_status"] = "OWNER_ACTIVATED"
    cfg["primary_and_repeat_budget"] = {
        "primary": {
            "vision_batch_size": 16,
            "max_new_clips_per_chunk": MAX_NEW_CLIPS_PER_CHUNK,
            "max_new_clips_total": MAX_NEW_CLIPS_TOTAL,
        },
        "fixed_repeat": {
            "repeat_vision_batch_index": 0,
        },
        "cumulative_ceilings": {
            "max_video_file_decodes": 40,
            "max_unique_frames": 5120,
            "vision_batch_size": 16,
            "max_vision_forward_calls": 321,
            "max_prior_internal_zero_image_encoder_calls": 41,
            "max_caption_text_encoder_calls": 161,
            "max_prior_internal_text_encoder_calls": 82,
            "max_total_text_encoder_calls": 243,
            "max_prior_scheduler_steps": 1230,
            "max_prior_transformer_calls": 1230,
            "max_prior_single_sample_denoiser_evals": 2460,
            "max_decoded_source_member_bytes": 5000000,
            "max_archive_transport_bytes": 268435456,
            "max_total_cache_bytes": 268435456,
            "max_vram_bytes": 17179869184,
            "min_free_vram_headroom_bytes": 2684354560,
            "max_wall_clock_seconds": 1800,
            "max_retries_per_clip": 0,
        },
        "repeat_tolerances": dict(template_cfg["primary_and_repeat_budget"]["repeat_tolerances"]),
    }
    return cfg


def _cosine_and_max_abs(a: list[float], b: list[float], min_denom: float = 1e-6) -> dict[str, float]:
    if len(a) != len(b) or not a:
        raise T048WP1Error("vector shape mismatch for similarity check")
    dot = 0.0
    na = 0.0
    nb = 0.0
    max_abs = 0.0
    for x, y in zip(a, b):
        xf = float(x)
        yf = float(y)
        dot += xf * yf
        na += xf * xf
        nb += yf * yf
        d = abs(xf - yf)
        if d > max_abs:
            max_abs = d
    denom = max(math.sqrt(na) * math.sqrt(nb), min_denom)
    return {"cosine": float(dot / denom), "max_abs": float(max_abs)}


def _read_verified_text(path: Path, expected_sha256: str, label: str) -> str:
    if not path.is_file():
        raise T048WP1Error(f"Missing staged text file for {label}: {path}")
    raw = path.read_bytes()
    actual = sha256_bytes(raw)
    if actual != expected_sha256:
        raise T048WP1Error(f"Staged text SHA256 mismatch for {label}: {actual} != {expected_sha256}")
    return raw.decode("utf-8")


def _verify_vp1_reused_clips(
    *,
    cfg: Mapping[str, Any],
    allow_clips: list[Mapping[str, Any]],
    cache: DisjointCacheStoreV1,
    asset_att: Mapping[str, Any],
    rt_versions: Mapping[str, str],
) -> dict[str, dict[str, str]]:
    vp1_clips = [c for c in allow_clips if bool(c["vp1_reused"])]
    if len(vp1_clips) != 40:
        raise T048WP1Error(f"Expected 40 VP1 reused clips in allowlist, got {len(vp1_clips)}")
    keys_by_sid: dict[str, dict[str, str]] = {}
    for clip in vp1_clips:
        sid = str(clip["sample_id"])
        v_key = build_visual_cache_key_v2(
            cfg=cfg,
            sample_id=sid,
            video_sha256=str(clip["source_video_sha256"]),
            pts_sha256=str(clip["pts_sha256"]),
            asset_attestation=asset_att,
            runtime_versions=rt_versions,
        )
        p_key = build_prior_cache_key_v2(
            cfg=cfg,
            sample_id=sid,
            text_sha256=str(clip["model_text_k22_sha256"]),
            asset_attestation=asset_att,
            runtime_versions=rt_versions,
        )
        v_hit = cache.verify_existing_flat("visual", v_key, expected_shape=(128, 1280), expected_dtype="<f2", quarantine_partial=False)
        if v_hit is None:
            raise CacheCustodyError(f"VP1_REUSE_VISUAL_CACHE_MISS: {sid} key={v_key}")
        p_hit = cache.verify_existing_flat("prior", p_key, expected_shape=(1, 1280), expected_dtype="<f2", quarantine_partial=False)
        if p_hit is None:
            raise CacheCustodyError(f"VP1_REUSE_PRIOR_CACHE_MISS: {sid} key={p_key}")
        keys_by_sid[sid] = {"visual_key": v_key, "prior_key": p_key}
    return keys_by_sid


def check_wp1_cache_inventory(
    *,
    cfg: Mapping[str, Any],
    allowlist: Mapping[str, Any],
    assets_dir: Path,
    cache_root: Path,
    staged_root: Path | None = None,
    execution_mode: str = "REAL_LOCAL_PINNED_ASSETS",
    runtime_versions_override: Mapping[str, str] | None = None,
    vp1_runtime_versions_override: Mapping[str, str] | None = None,
    hardware_profile: str = "server_v100s",
    require_full_complete: bool = False,
) -> dict[str, Any]:
    """Verify exact VP1 40/40 cache hit and report full 120-clip visual/prior/L1-text cache index."""
    cfg = apply_wp1_hardware_profile(_with_allowlist_clips(cfg, allowlist), hardware_profile)
    asset_att = verify_local_model_assets_v1(assets_dir, cfg)
    if execution_mode == "REAL_LOCAL_PINNED_ASSETS":
        import diffusers
        import huggingface_hub
        import PIL
        import safetensors
        import tokenizers
        import torch
        import transformers

        rt_versions = {
            "torch": str(torch.__version__),
            "diffusers": str(diffusers.__version__),
            "transformers": str(transformers.__version__),
            "tokenizers": str(tokenizers.__version__),
            "huggingface_hub": str(huggingface_hub.__version__),
            "safetensors": str(safetensors.__version__),
            "pillow": str(PIL.__version__),
        }
    elif runtime_versions_override is not None:
        rt_versions = dict(runtime_versions_override)
    else:
        raise T048WP1Error("runtime_versions_override required outside REAL_LOCAL_PINNED_ASSETS")

    vp1_rt_versions = _resolve_vp1_runtime_versions(
        hardware_profile=hardware_profile,
        execution_mode=execution_mode,
        active_rt_versions=rt_versions,
        vp1_runtime_versions_override=vp1_runtime_versions_override,
    )

    cache = DisjointCacheStoreV1(cache_root)
    allow_clips = list(allowlist["clips"])
    vp1_keys = _verify_vp1_reused_clips(
        cfg=cfg,
        allow_clips=allow_clips,
        cache=cache,
        asset_att=asset_att,
        rt_versions=vp1_rt_versions,
    )

    index_by_sid: dict[str, dict[str, Any]] = {}
    counts = {"vp1_visual_hit": 0, "vp1_prior_hit": 0, "new_visual_hit": 0, "new_prior_hit": 0, "l1_natural_hit": 0, "l1_typed_hit": 0}

    for clip in allow_clips:
        sid = str(clip["sample_id"])
        if clip["split"] != "train":
            raise T048WP1Error(f"Non-train clip refused: {sid}")
        vis_prior_rt = vp1_rt_versions if bool(clip["vp1_reused"]) else rt_versions
        v_key = build_visual_cache_key_v2(
            cfg=cfg,
            sample_id=sid,
            video_sha256=str(clip["source_video_sha256"]),
            pts_sha256=str(clip["pts_sha256"]),
            asset_attestation=asset_att,
            runtime_versions=vis_prior_rt,
        )
        p_key = build_prior_cache_key_v2(
            cfg=cfg,
            sample_id=sid,
            text_sha256=str(clip["model_text_k22_sha256"]),
            asset_attestation=asset_att,
            runtime_versions=vis_prior_rt,
        )
        nat_key = build_text_cache_key_v2(
            cfg=cfg,
            sample_id=sid,
            text_sha256=str(clip["l1_natural_sha256"]),
            asset_attestation=asset_att,
            runtime_versions=rt_versions,
        )
        typ_key = build_text_cache_key_v2(
            cfg=cfg,
            sample_id=sid,
            text_sha256=str(clip["l1_typed_sha256"]),
            asset_attestation=asset_att,
            runtime_versions=rt_versions,
        )
        v_hit = cache.verify_existing_flat("visual", v_key, expected_shape=(128, 1280), expected_dtype="<f2", quarantine_partial=False)
        p_hit = cache.verify_existing_flat("prior", p_key, expected_shape=(1, 1280), expected_dtype="<f2", quarantine_partial=False)
        nat_hit = cache.verify_existing_text_bundle(nat_key, quarantine_partial=False)
        typ_hit = cache.verify_existing_text_bundle(typ_key, quarantine_partial=False)

        if clip["vp1_reused"]:
            counts["vp1_visual_hit"] += int(v_hit is not None)
            counts["vp1_prior_hit"] += int(p_hit is not None)
        else:
            counts["new_visual_hit"] += int(v_hit is not None)
            counts["new_prior_hit"] += int(p_hit is not None)
        counts["l1_natural_hit"] += int(nat_hit is not None)
        counts["l1_typed_hit"] += int(typ_hit is not None)

        if require_full_complete and (v_hit is None or p_hit is None or nat_hit is None or typ_hit is None):
            raise CacheCustodyError(f"INCOMPLETE_CACHE_ENTRY for {sid}")

        index_by_sid[sid] = {
            "sample_id": sid,
            "group_id": str(clip["group_id"]),
            "role": str(clip["role"]),
            "cohort_bucket": str(clip["cohort_bucket"]),
            "chunk_id": str(clip["chunk_id"]),
            "vp1_reused": bool(clip["vp1_reused"]),
            "is_static_counterfactual": bool(clip["is_static_counterfactual"]),
            "visual_key": v_key,
            "prior_key": p_key,
            "l1_natural_text_key": nat_key,
            "l1_typed_text_key": typ_key,
            "visual_ready": v_hit is not None,
            "prior_ready": p_hit is not None,
            "l1_natural_ready": nat_hit is not None,
            "l1_typed_ready": typ_hit is not None,
        }

    return {
        "schema_version": "stc-t048-wp1-cache-index-v1",
        "cache_namespace": str(cfg["compatibility_profile"]["cache_namespace"]),
        "hardware_profile": hardware_profile,
        "assets_manifest_sha256": str(asset_att["assets_manifest_sha256"]),
        "runtime_versions": rt_versions,
        "vp1_runtime_versions": vp1_rt_versions,
        "vp1_reused_verified": len(vp1_keys),
        "counts": counts,
        "all_120_complete": (
            counts["vp1_visual_hit"] == 40
            and counts["vp1_prior_hit"] == 40
            and counts["new_visual_hit"] == 80
            and counts["new_prior_hit"] == 80
            and counts["l1_natural_hit"] == 120
            and counts["l1_typed_hit"] == 120
        ),
        "samples": index_by_sid,
    }


def run_wp1_chunk_v1(
    *,
    chunk_id: str,
    cfg: Mapping[str, Any],
    allowlist: Mapping[str, Any],
    assets_dir: Path,
    staged_root: Path,
    cache_root: Path,
    heartbeat_path: Path,
    device: str = "cuda:0",
    hardware_profile: str = "server_v100s",
    vp1_runtime_versions_override: Mapping[str, str] | None = None,
    execution_mode: str = "REAL_LOCAL_PINNED_ASSETS",
    runtime_adapters: Mapping[str, Any] | None = None,
    _test_token: object | None = None,
) -> dict[str, Any]:
    """Execute one bounded WP1 chunk (`chunk_01` or `chunk_02`), <= 40 new TRAIN clips + L1 text lanes."""
    if chunk_id not in ("chunk_01", "chunk_02"):
        raise T048WP1Error(f"Unsupported WP1 chunk_id: {chunk_id!r}")
    if execution_mode == "REAL_LOCAL_PINNED_ASSETS":
        if runtime_adapters is not None or _test_token is not None:
            raise T048WP1Error("REAL_LOCAL_PINNED_ASSETS forbids synthetic adapters")
    elif execution_mode == "SYNTHETIC_INTEGRATION_TEST":
        if _test_token is not _SYNTHETIC_TEST_TOKEN or not runtime_adapters:
            raise T048WP1Error("SYNTHETIC_INTEGRATION_TEST requires _test_token and runtime_adapters")
    else:
        raise T048WP1Error(f"Unknown execution_mode: {execution_mode!r}")

    cfg = apply_wp1_hardware_profile(_with_allowlist_clips(cfg, allowlist), hardware_profile)
    allow_clips = list(allowlist["clips"])
    chunk_new_clips = [c for c in allow_clips if c["chunk_id"] == chunk_id]
    vp1_clips = [c for c in allow_clips if bool(c["vp1_reused"])]
    if len(chunk_new_clips) != MAX_NEW_CLIPS_PER_CHUNK:
        raise T048WP1Error(f"Expected {MAX_NEW_CLIPS_PER_CHUNK} new clips in {chunk_id}, got {len(chunk_new_clips)}")
    for c in allow_clips:
        if c["split"] != "train":
            raise T048WP1Error(f"DEV/TEST clip blocked: {c['sample_id']}")

    asset_att = verify_local_model_assets_v1(assets_dir, cfg)
    hb_reader = ThermalHeartbeatReader(heartbeat_path, cfg)
    hb_start = hb_reader.read_fresh(phase="start")

    cache = DisjointCacheStoreV1(cache_root)
    cache.acquire_exclusive_lock()
    ledger = ActualResourceAccountingLedger(cfg)
    quarantined = cache.quarantine_orphan_tmps()

    adapters = (
        build_real_k22_runtime_adapters_v1(assets_dir=assets_dir, cfg=cfg, device=device, ledger=ledger)
        if execution_mode == "REAL_LOCAL_PINNED_ASSETS"
        else dict(runtime_adapters)  # type: ignore[arg-type]
    )

    try:
        tok_gate = VerifiedLocalTokenizerGate(
            tokenizer=adapters["tokenizer"],
            asset_attestation=asset_att,
            execution_mode=execution_mode,
            _test_token=_VP1_SYNTHETIC_TOKEN if _test_token is _SYNTHETIC_TEST_TOKEN else _test_token,
        )
        prior_meta = adapters.get("prior_metadata", {})
        if prior_meta.get("architecture_class") != "PriorTransformer" or prior_meta.get("scheduler_class") != "UnCLIPScheduler":
            raise T048WP1Error("Prior pipeline must use PriorTransformer and UnCLIPScheduler")
        if prior_meta.get("decoder_enabled", False) is not False:
            raise T048WP1Error("Image decoder must be disabled in WP1")

        rt_versions = dict(adapters["runtime_versions"])
        vp1_rt_versions = _resolve_vp1_runtime_versions(
            hardware_profile=hardware_profile,
            execution_mode=execution_mode,
            active_rt_versions=rt_versions,
            vp1_runtime_versions_override=vp1_runtime_versions_override,
        )
        _verify_vp1_reused_clips(
            cfg=cfg,
            allow_clips=allow_clips,
            cache=cache,
            asset_att=asset_att,
            rt_versions=vp1_rt_versions,
        )

        vision_fn = adapters["vision_encode_rgb_batch"]
        text_fn = adapters["text_encode_caption"]
        prior_fn = adapters["prior_generate"]
        stream_decode_fn = adapters.get("stream_decode_clip")
        batch_size = int(cfg["primary_and_repeat_budget"]["primary"]["vision_batch_size"])
        dec_bounds = cfg["decode_and_cache_bounds"]
        pts_map = allowlist["pts_ticks_by_sha256"]

        # Pre-check text clips: chunk_01 encodes VP1 (40) + chunk_01 (40) L1 texts; chunk_02 encodes chunk_02 (40) L1 texts.
        text_target_clips = (vp1_clips + chunk_new_clips) if chunk_id == "chunk_01" else chunk_new_clips
        repeat_sid: str | None = None
        repeat_rgb: tuple[bytes, int, int] | None = None
        repeat_l1_tok: dict[str, Any] | None = None
        repeat_k22_text: str | None = None
        repeat_k22_tok: dict[str, Any] | None = None
        resumed_visual_cache_hits = 0
        resumed_prior_cache_hits = 0
        thermal_pacing_events = 0
        thermal_pacing_seconds = 0.0
        chunk_clip_receipts: dict[str, Any] = {}

        # 1) Encode NEW clips visual + source-only prior (40 clips max)
        for idx, clip in enumerate(chunk_new_clips):
            hb_reader.read_fresh(phase="loop", require_advance=False)
            sid = str(clip["sample_id"])
            vid_path = staged_root / "media" / f"{sid}.mp4"
            if not vid_path.is_file():
                raise T048WP1Error(f"Missing staged mp4: {vid_path}")
            v_sha, v_bytes = sha256_file(vid_path)
            if v_sha != str(clip["source_video_sha256"]):
                raise T048WP1Error(f"Video sha256 mismatch for {sid}: {v_sha}")
            pts_sha = str(clip["pts_sha256"])
            pts_list = [int(x) for x in pts_map[pts_sha]]

            # Check existing immutable visual cache first
            v_key = build_visual_cache_key_v2(
                cfg=cfg,
                sample_id=sid,
                video_sha256=v_sha,
                pts_sha256=pts_sha,
                asset_attestation=asset_att,
                runtime_versions=rt_versions,
            )
            v_hit = cache.verify_existing_flat("visual", v_key, expected_shape=(128, 1280), expected_dtype="<f2")
            visual_reused = False
            if v_hit is not None:
                visual_reused = True
                resumed_visual_cache_hits += 1
            else:
                if repeat_sid is None:
                    repeat_sid = sid
                _ledger_commit(ledger, "video_file_decodes", 1)
                _ledger_commit(ledger, "unique_frames", 128)
                _ledger_commit(ledger, "decoded_source_member_bytes", v_bytes)
                all_feats: list[float] = []

                def _on_batch(b_idx: int, raw_rgb24: bytes, w: int, h: int) -> None:
                    nonlocal repeat_rgb
                    ledger.record_byte_flow(decode_rgb_bytes=len(raw_rgb24), live_rgb_bytes=len(raw_rgb24))
                    if sid == repeat_sid and b_idx == 0 and repeat_rgb is None:
                        repeat_rgb = (raw_rgb24, w, h)
                    _ledger_commit(ledger, "vision_forward_calls", 1)
                    feats = vision_fn(raw_rgb24, batch_size, w, h)
                    all_feats.extend(float(x) for x in feats)

                if stream_decode_fn is not None:
                    stream_decode_fn(clip=clip, video_path=vid_path, batch_size=batch_size, on_batch=_on_batch)
                else:
                    dec_fn = (
                        probe_and_stream_decode_rgb24_v1
                        if (shutil.which("ffprobe") and shutil.which("ffmpeg"))
                        else _imageio_ffmpeg_stream_decode_rgb24_v1
                    )
                    dec_fn(
                        video_path=vid_path,
                        expected_frames=128,
                        expected_width=int(clip["width"]),
                        expected_height=int(clip["height"]),
                        expected_time_base=str(clip["time_base"]),
                        expected_avg_frame_rate=str(clip["avg_frame_rate"]),
                        expected_pts_list=pts_list,
                        expected_pts_sha256=pts_sha,
                        batch_size=batch_size,
                        max_live_rgb_buffer_bytes=int(dec_bounds["max_live_rgb_buffer_bytes"]),
                        ffprobe_timeout_sec=float(dec_bounds["ffprobe_timeout_sec"]),
                        ffmpeg_timeout_sec=float(dec_bounds["ffmpeg_timeout_sec"]),
                        on_batch=_on_batch,
                    )
                if len(all_feats) != 128 * 1280:
                    raise T048WP1Error(f"Unexpected visual embedding count for {sid}: {len(all_feats)}")
                v_blob = encode_npy_array(all_feats, shape=(128, 1280), dtype="<f2")
                _ledger_commit(ledger, "total_cache_bytes", len(v_blob))
                v_meta = cache.publish_flat_immutable(
                    "visual",
                    v_key,
                    npy_blob=v_blob,
                    meta={
                        "sample_id": sid,
                        "group_id": clip["group_id"],
                        "role": clip["role"],
                        "time_base": clip["time_base"],
                        "pts_sha256": pts_sha,
                        "preprocessing_profile": cfg["tokenizer_and_prior_contract"]["preprocessing_profile"],
                    },
                    expected_shape=(128, 1280),
                    expected_dtype="<f2",
                )
                ledger.record_byte_flow(cache_write_bytes=int(v_meta["total_written_bytes"]))

            # Source-only prior (`model_text_k22`)
            k22_text = _read_verified_text(staged_root / "text_model_k22" / f"{sid}.txt", str(clip["model_text_k22_sha256"]), f"{sid}:k22")
            k22_tok = tok_gate.validate_for_both_lanes(k22_text)
            if sid == repeat_sid:
                repeat_k22_text = k22_text
                repeat_k22_tok = k22_tok
            p_key = build_prior_cache_key_v2(
                cfg=cfg,
                sample_id=sid,
                text_sha256=str(clip["model_text_k22_sha256"]),
                asset_attestation=asset_att,
                runtime_versions=rt_versions,
            )
            p_hit = cache.verify_existing_flat("prior", p_key, expected_shape=(1, 1280), expected_dtype="<f2")
            if p_hit is not None:
                resumed_prior_cache_hits += 1
            else:
                _ledger_commit(ledger, "prior_internal_zero_image_encoder_calls", 1)
                _ledger_commit(ledger, "prior_internal_text_encoder_calls", 2)
                _ledger_commit(ledger, "total_text_encoder_calls", 2)
                _ledger_commit(ledger, "prior_scheduler_steps", 30)
                _ledger_commit(ledger, "prior_transformer_calls", 30)
                _ledger_commit(ledger, "prior_single_sample_denoiser_evals", 60)
                prior_vals = [float(x) for x in prior_fn(sid, k22_text)]
                p_blob = encode_npy_array(prior_vals, shape=(1, 1280), dtype="<f2")
                _ledger_commit(ledger, "total_cache_bytes", len(p_blob))
                p_meta = cache.publish_flat_immutable(
                    "prior",
                    p_key,
                    npy_blob=p_blob,
                    meta={
                        "sample_id": sid,
                        "group_id": clip["group_id"],
                        "role": clip["role"],
                        "prior_source": "model_text_k22_source_only_identical_across_arms",
                        "prior_class": "PriorTransformer",
                        "guidance_scale": float(cfg["tokenizer_and_prior_contract"]["guidance_scale"]),
                        "steps": int(cfg["tokenizer_and_prior_contract"]["num_inference_steps"]),
                        "prior_seed": int(cfg["tokenizer_and_prior_contract"]["prior_seed"]),
                        "generator_device": str(cfg["tokenizer_and_prior_contract"]["generator_device"]),
                    },
                    expected_shape=(1, 1280),
                    expected_dtype="<f2",
                )
                ledger.record_byte_flow(cache_write_bytes=int(p_meta["total_written_bytes"]))

            chunk_clip_receipts[sid] = {"visual_key": v_key, "prior_key": p_key, "visual_reused": visual_reused}

            if (
                hardware_profile == "local_rtx5080_laptop"
                and execution_mode == "REAL_LOCAL_PINNED_ASSETS"
                and ((not visual_reused) or (p_hit is None))
            ):
                import torch  # local thermal pacing between GPU clips

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                hb_cool = hb_reader.read_fresh(phase="loop", require_advance=False)
                if float(hb_cool["gpu_temp_c"]) >= 71.0:
                    thermal_pacing_events += 1
                    t_cool_0 = time.monotonic()
                    while float(hb_cool["gpu_temp_c"]) > 67.0 and (time.monotonic() - t_cool_0) < 25.0:
                        time.sleep(1.0)
                        hb_cool = hb_reader.read_fresh(phase="loop", require_advance=False)
                    thermal_pacing_seconds += float(time.monotonic() - t_cool_0)

        if repeat_sid is None:
            repeat_sid = str(chunk_new_clips[0]["sample_id"])

        # 2) Encode L1 Natural & L1 Typed CLIP text bundles (NO prior calls!)
        for clip in text_target_clips:
            hb_reader.read_fresh(phase="loop", require_advance=False)
            sid = str(clip["sample_id"])
            for variant, dir_name, sha_field in (
                ("l1_natural", "l1_natural", "l1_natural_sha256"),
                ("l1_typed", "l1_typed", "l1_typed_sha256"),
            ):
                txt = _read_verified_text(staged_root / dir_name / f"{sid}.txt", str(clip[sha_field]), f"{sid}:{variant}")
                tok_res = tok_gate.validate_for_both_lanes(txt)
                if sid == repeat_sid and variant == "l1_natural":
                    repeat_l1_tok = tok_res
                t_key = build_text_cache_key_v2(
                    cfg=cfg,
                    sample_id=sid,
                    text_sha256=str(clip[sha_field]),
                    asset_attestation=asset_att,
                    runtime_versions=rt_versions,
                )
                t_hit = cache.verify_existing_text_bundle(t_key)
                if t_hit is None:
                    _ledger_commit(ledger, "caption_text_encoder_calls", 1)
                    _ledger_commit(ledger, "total_text_encoder_calls", 1)
                    enc = text_fn(tok_res)
                    t_meta = cache.publish_text_bundle_immutable(
                        t_key,
                        pooled_blob=encode_npy_array(enc["pooled"], shape=(1, 1280), dtype="<f2"),
                        hidden_blob=encode_npy_array(enc["hidden"], shape=(77, 1280), dtype="<f2"),
                        mask_blob=encode_npy_array(enc["attention_mask"], shape=(1, 77), dtype="<i8"),
                        ids_blob=encode_npy_array(enc["input_ids"], shape=(1, 77), dtype="<i8"),
                        meta={
                            "sample_id": sid,
                            "group_id": clip["group_id"],
                            "role": clip["role"],
                            "text_variant": variant,
                            "text_sha256": str(clip[sha_field]),
                            "l1_eligibility": "RETROSPECTIVE_ONLY_NO_PROSPECTIVE_CONDITIONING",
                            "raw_token_count": tok_res["raw_token_count"],
                            "argmax_eos_index": tok_res["argmax_eos_index"],
                            "true_eos_index": tok_res["true_eos_index"],
                            "effective_eos_pooling_behavior": tok_res["effective_eos_pooling_behavior"],
                            "tokenizer_execution_status": tok_res["tokenizer_execution_status"],
                            "raw_l1_text_included": False,
                        },
                    )
                    ledger.record_byte_flow(cache_write_bytes=int(t_meta["total_written_bytes"]))
                chunk_clip_receipts.setdefault(sid, {})[f"{variant}_key"] = t_key

        # 3) Fixed Repeat Gate on repeat_sid (0 extra video decodes)
        tol = cfg["primary_and_repeat_budget"]["repeat_tolerances"]
        min_den = float(tol["min_norm_denominator"])
        rep_clip = next(c for c in chunk_new_clips if c["sample_id"] == repeat_sid)
        rep_v_key = build_visual_cache_key_v2(
            cfg=cfg,
            sample_id=repeat_sid,
            video_sha256=str(rep_clip["source_video_sha256"]),
            pts_sha256=str(rep_clip["pts_sha256"]),
            asset_attestation=asset_att,
            runtime_versions=rt_versions,
        )
        rep_p_key = build_prior_cache_key_v2(
            cfg=cfg,
            sample_id=repeat_sid,
            text_sha256=str(rep_clip["model_text_k22_sha256"]),
            asset_attestation=asset_att,
            runtime_versions=rt_versions,
        )
        rep_t_key = build_text_cache_key_v2(
            cfg=cfg,
            sample_id=repeat_sid,
            text_sha256=str(rep_clip["l1_natural_sha256"]),
            asset_attestation=asset_att,
            runtime_versions=rt_versions,
        )
        repeat_metrics: dict[str, Any] = {"repeat_sample_id": repeat_sid, "video_file_decodes_on_repeat": 0}
        if repeat_rgb is not None:
            raw_b, w, h = repeat_rgb
            _ledger_commit(ledger, "vision_forward_calls", 1)
            rep_v_live = [float(x) for x in vision_fn(raw_b, batch_size, w, h)]
            v_cached = cache.verify_existing_flat("visual", rep_v_key, expected_shape=(128, 1280), expected_dtype="<f2")
            assert v_cached is not None
            rep_v_cmp = _cosine_and_max_abs(rep_v_live, v_cached["values"][: len(rep_v_live)], min_den)
            repeat_metrics["visual_batch0"] = rep_v_cmp
            if rep_v_cmp["cosine"] < tol["fp16_serialized_vs_fp16_repeat"]["min_cosine"] or rep_v_cmp["max_abs"] > tol["fp16_serialized_vs_fp16_repeat"]["max_abs"]:
                raise T048WP1Error(f"Visual repeat tolerance exceeded: {rep_v_cmp}")
        if repeat_l1_tok is not None:
            _ledger_commit(ledger, "caption_text_encoder_calls", 1)
            _ledger_commit(ledger, "total_text_encoder_calls", 1)
            rep_t_live = text_fn(repeat_l1_tok)
            t_cached = cache.verify_existing_text_bundle(rep_t_key)
            assert t_cached is not None
            rep_tp_cmp = _cosine_and_max_abs([float(x) for x in rep_t_live["pooled"]], t_cached["files"]["pooled.npy"]["values"], min_den)
            repeat_metrics["text_pooled"] = rep_tp_cmp
            if rep_tp_cmp["cosine"] < tol["fp16_serialized_vs_fp16_repeat"]["min_cosine"]:
                raise T048WP1Error(f"Text repeat tolerance exceeded: {rep_tp_cmp}")
        if repeat_k22_text is not None and repeat_k22_tok is not None:
            _ledger_commit(ledger, "prior_internal_zero_image_encoder_calls", 1)
            _ledger_commit(ledger, "prior_internal_text_encoder_calls", 2)
            _ledger_commit(ledger, "total_text_encoder_calls", 2)
            _ledger_commit(ledger, "prior_scheduler_steps", 30)
            _ledger_commit(ledger, "prior_transformer_calls", 30)
            _ledger_commit(ledger, "prior_single_sample_denoiser_evals", 60)
            rep_p_live = [float(x) for x in prior_fn(repeat_sid, repeat_k22_text)]
            p_cached = cache.verify_existing_flat("prior", rep_p_key, expected_shape=(1, 1280), expected_dtype="<f2")
            assert p_cached is not None
            rep_p_cmp = _cosine_and_max_abs(rep_p_live, p_cached["values"], min_den)
            repeat_metrics["prior_same_seed"] = rep_p_cmp
            if rep_p_cmp["cosine"] < tol["prior_fp16_same_seed_repeat"]["min_cosine"]:
                raise T048WP1Error(f"Prior repeat tolerance exceeded: {rep_p_cmp}")

        hb_end = hb_reader.read_fresh(phase="loop", require_advance=False)
        alloc_b, res_b = adapters["sample_cuda_vram"]()
        own_vram_b = max(hb_start["own_process_vram_mib"], hb_end["own_process_vram_mib"]) * 1024 * 1024
        ledger.record_vram_measurement(allocated_bytes=alloc_b, reserved_bytes=res_b, process_vram_bytes=own_vram_b)
        reconciliation = ledger.reconcile_with_hooks(adapters["observed_hooks"])

        inv = check_wp1_cache_inventory(
            cfg=cfg,
            allowlist=allowlist,
            assets_dir=assets_dir,
            cache_root=cache_root,
            staged_root=staged_root,
            execution_mode=execution_mode,
            runtime_versions_override=rt_versions,
            vp1_runtime_versions_override=vp1_rt_versions,
            hardware_profile=hardware_profile,
            require_full_complete=False,
        )

        return {
            "schema_version": WP1_RUNTIME_SCHEMA,
            "ok": True,
            "chunk_id": chunk_id,
            "hardware_profile": hardware_profile,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "execution_mode": execution_mode,
            "compat_profile": COMPAT_PROFILE_ID,
            "assets_manifest_sha256": asset_att["assets_manifest_sha256"],
            "runtime_versions": rt_versions,
            "vp1_runtime_versions": vp1_rt_versions,
            "vp1_reused_verified": inv["vp1_reused_verified"],
            "new_clips_processed": len(chunk_new_clips),
            "resumed_visual_cache_hits": resumed_visual_cache_hits,
            "resumed_prior_cache_hits": resumed_prior_cache_hits,
            "thermal_pacing": {
                "events": thermal_pacing_events,
                "seconds": round(thermal_pacing_seconds, 2),
                "trigger_c": 71.0 if hardware_profile == "local_rtx5080_laptop" else None,
                "target_c": 67.0 if hardware_profile == "local_rtx5080_laptop" else None,
            },
            "wsl2_pid_vram_note": (
                "WSL2 WDDM compute_apps omits Linux child PID VRAM; PyTorch CUDA max_memory_reserved and GPU-wide free_vram_mib delta remain recorded."
                if (int(hb_end["own_process_vram_mib"]) == 0 and int(res_b) > 0)
                else None
            ),
            "text_clips_processed": len(text_target_clips),
            "repeat_verification": repeat_metrics,
            "reconciliation": reconciliation,
            "telemetry": ledger.snapshot(),
            "thermal_start": hb_start,
            "thermal_end": hb_end,
            "quarantined_orphan_tmps": quarantined,
            "cache_counts": inv["counts"],
            "all_120_complete": inv["all_120_complete"],
            "cache_index": inv,
            "raw_l1_text_included": False,
        }
    finally:
        cache.release_exclusive_lock()


def main() -> int:
    parser = argparse.ArgumentParser(description="T048 WP1 Bounded Vectorization Runtime")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("check-cache", "run-chunk"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--allowlist", type=Path, required=True)
        p.add_argument("--assets-dir", type=Path, required=True)
        p.add_argument("--cache-root", type=Path, required=True)
        p.add_argument("--out-manifest", type=Path, required=True)
        p.add_argument("--hardware-profile", choices=("server_v100s", "local_rtx5080_laptop"), default="server_v100s")
        p.add_argument("--vp1-runtime-versions-json", type=Path, default=None)
        if name == "check-cache":
            p.add_argument("--require-complete", action="store_true")
        else:
            p.add_argument("--chunk-id", choices=("chunk_01", "chunk_02"), required=True)
            p.add_argument("--staged-root", type=Path, required=True)
            p.add_argument("--heartbeat", type=Path, required=True)
            p.add_argument("--out-receipt", type=Path, required=True)
            p.add_argument("--device", type=str, default="cuda:0")

    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    allowlist = json.loads(args.allowlist.read_text(encoding="utf-8"))
    vp1_rt_ovr = json.loads(args.vp1_runtime_versions_json.read_text(encoding="utf-8")) if args.vp1_runtime_versions_json else None

    if args.cmd == "check-cache":
        inv = check_wp1_cache_inventory(
            cfg=cfg,
            allowlist=allowlist,
            assets_dir=args.assets_dir,
            cache_root=args.cache_root,
            vp1_runtime_versions_override=vp1_rt_ovr,
            hardware_profile=args.hardware_profile,
            require_full_complete=bool(args.require_complete),
        )
        atomic_write_json(args.out_manifest, inv)
        print(json.dumps({"ok": True, "vp1_reused_verified": inv["vp1_reused_verified"], "counts": inv["counts"], "all_120_complete": inv["all_120_complete"]}, indent=2))
        return 0

    res = run_wp1_chunk_v1(
        chunk_id=args.chunk_id,
        cfg=cfg,
        allowlist=allowlist,
        assets_dir=args.assets_dir,
        staged_root=args.staged_root,
        cache_root=args.cache_root,
        heartbeat_path=args.heartbeat,
        device=args.device,
        hardware_profile=args.hardware_profile,
        vp1_runtime_versions_override=vp1_rt_ovr,
    )
    inv = res.pop("cache_index")
    atomic_write_json(args.out_manifest, inv)
    atomic_write_json(args.out_receipt, res)
    print(json.dumps({
        "ok": True,
        "chunk_id": res["chunk_id"],
        "vp1_reused_verified": res["vp1_reused_verified"],
        "cache_counts": res["cache_counts"],
        "all_120_complete": res["all_120_complete"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
