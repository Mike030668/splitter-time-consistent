#!/usr/bin/env python3
"""Guarded Functional Runtime v1 for S3P Track B VP1 Consolidated Empirical Cycle (T043).

Implements `STC_T042_DS_VP0_EMPIRICAL_REVIEW_AND_VP1_TASK_20261201.md` under
`STC_RESEARCH_FIRST_AND_ENGINEERING_AUTONOMY_POLICY_V1.md` and `EXISTING_SERVER_ZONE_POLICY_V1`:
  - Pure Python stdlib at module top-level (zero third-party imports under `-S -B`).
  - Frozen compatibility profile `s3p_k22_modern_compat_profile_v2_20261201` and disjoint
    cache namespace `s3p_k22_modern_v2_20261201` (`prior_seed=20261201`, CPU generator).
  - Exact frozen `T039` `VP1` cohort (`wave == "1"`): 8 TRAIN groups (`grp_000..grp_070`),
    40 clips (5,120 unique frames, 1,538,822 B).
  - Fail-closed reuse of the 5 verified `VP0` (`grp_000`) caches (full SHA-256 + dtype +
    shape + finiteness + `stage3_vp0` receipt key match; zero re-decode, zero re-encode),
    followed by vectorization of the 35 new clips (`4,480` frames, `1,377,769 B`) and fixed
    repeat gate on `s3p_0050` batch 0 + text + prior.
  - Exact finite budget reconciliation (`35 / 4480 / 281 / 36 / 108 / 1080 / 2160`,
    `0` retries/clip, `<=1800s` wall, `<=32 MiB` full-40 cache, `<=16 GiB` VRAM).
  - Explicitly closes `ffmpeg` `stdout`/`stderr` pipes (`0` `ResourceWarning`s under `-W error::ResourceWarning`).
  - `run-vp2` hard-locked (`exit 3`).
"""

from __future__ import annotations

import argparse
import csv
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping


SCHEMA_VERSION = "s3p-vp1-runtime-config-v1"
POLICY_ID = "EXISTING_SERVER_ZONE_POLICY_V1"
MANIFEST_SCHEMA = "s3p-vp1-stage-manifest-v1"
COMPAT_PROFILE_ID = "s3p_k22_modern_compat_profile_v2_20261201"
CACHE_NAMESPACE = "s3p_k22_modern_v2_20261201"

HF_PRIOR_REPO_ID = "kandinsky-community/kandinsky-2-2-prior"
HF_PRIOR_REVISION = "9fc51ad5732afc5d031724219d22e6c42179c5a8"

CLIP_MAX_TOKENS = 77
CLIP_BOS_TOKEN_ID = 49406
CLIP_EOS_TOKEN_ID = 49407
CLIP_PAD_TOKEN_ID = 49407
EXPECTED_TEXT_ENCODER_CONFIG_TOKENS = {
    "bos_token_id": 0,
    "eos_token_id": 2,
    "pad_token_id": 1,
    "vocab_size": 49408,
}
EFFECTIVE_EOS_BEHAVIOR = "LEGACY_PR24773_ARGMAX_FIRST_49407_VERIFIED_NO_CONFIG_EDIT"
PREPROCESSING_PROFILE = "DIRECT_CLIP_IMAGE_PROCESSOR_PIL_224_NO_OUTER_768_RESIZE"

VP1_GROUPS = ("grp_000", "grp_010", "grp_020", "grp_030", "grp_040", "grp_050", "grp_060", "grp_070")
VP0_REUSED_SAMPLE_IDS = ("s3p_0000", "s3p_0001", "s3p_0002", "s3p_0003", "s3p_0004")
VP1_TOTAL_CLIPS = 40
VP1_NEW_CLIPS = 35
VP1_TOTAL_SOURCE_BYTES_40 = 1538822
VP1_NEW_SOURCE_BYTES_35 = 1377769
VP1_CACHE_CAP_BYTES = 33554432

FORBIDDEN_WEIGHT_EXTS = (".bin", ".pkl", ".pickle", ".pt", ".pth", ".ckpt")
MANDATORY_PIN_KEYS = ("config_json", "runtime_py", "supervisor_py", "roster_csv", "allowlist_json")
STAGES_VALID = ("stage2_preflight", "stage3_vp1")

L1_NOT_MOUNTED = "NOT_MOUNTED_NO_ACCEPTED_L1_RECEIPT"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_TELEMETRY_KEYS = (
    "video_file_decodes",
    "unique_frames",
    "vision_forward_calls",
    "prior_internal_zero_image_encoder_calls",
    "caption_text_encoder_calls",
    "prior_internal_text_encoder_calls",
    "total_text_encoder_calls",
    "prior_scheduler_steps",
    "prior_transformer_calls",
    "prior_single_sample_denoiser_evals",
    "decoded_source_member_bytes",
    "archive_transport_bytes",
    "total_cache_bytes",
    "vram_bytes",
    "wall_clock_seconds",
    "retries_per_clip",
)

USAGE_TO_CAP_KEY = {
    "video_file_decodes": "max_video_file_decodes",
    "unique_frames": "max_unique_frames",
    "vision_forward_calls": "max_vision_forward_calls",
    "prior_internal_zero_image_encoder_calls": "max_prior_internal_zero_image_encoder_calls",
    "caption_text_encoder_calls": "max_caption_text_encoder_calls",
    "prior_internal_text_encoder_calls": "max_prior_internal_text_encoder_calls",
    "total_text_encoder_calls": "max_total_text_encoder_calls",
    "prior_scheduler_steps": "max_prior_scheduler_steps",
    "prior_transformer_calls": "max_prior_transformer_calls",
    "prior_single_sample_denoiser_evals": "max_prior_single_sample_denoiser_evals",
    "decoded_source_member_bytes": "max_decoded_source_member_bytes",
    "archive_transport_bytes": "max_archive_transport_bytes",
    "total_cache_bytes": "max_total_cache_bytes",
    "vram_bytes": "max_vram_bytes",
    "wall_clock_seconds": "max_wall_clock_seconds",
    "retries_per_clip": "max_retries_per_clip",
}

_SYNTHETIC_TEST_TOKEN = object()


class VP1RuntimeError(RuntimeError):
    """Base fail-closed error for Track B VP1 runtime v1."""


class ConfigValidationError(VP1RuntimeError):
    pass


class ReleaseCustodyError(VP1RuntimeError):
    pass


class AssetAttestationError(VP1RuntimeError):
    pass


class TokenizerGateError(VP1RuntimeError):
    pass


class AdmissionDeniedError(VP1RuntimeError):
    pass


class CacheCustodyError(VP1RuntimeError):
    pass


class BudgetExceededError(VP1RuntimeError):
    pass


class ThermalGateError(VP1RuntimeError):
    pass


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and bool(HEX64_RE.match(val))


def normalize_gpu_uuid(raw: str) -> str:
    return str(raw).strip().lower()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_safe_regular_file(path: Path, *, allowed_root: Path | None = None) -> Path:
    if not path.exists():
        raise AssetAttestationError(f"missing security-critical file: {path}")
    if path.is_symlink():
        raise AssetAttestationError(f"symlink rejected for security-critical file: {path}")
    if not path.is_file():
        raise AssetAttestationError(f"not a regular file: {path}")
    resolved = path.resolve(strict=True)
    if allowed_root is not None:
        root_res = allowed_root.resolve(strict=True)
        try:
            rel = resolved.relative_to(root_res)
        except ValueError as exc:
            raise AdmissionDeniedError(f"path {path} escapes allowed root {allowed_root}") from exc
        cur = root_res
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                raise AdmissionDeniedError(f"symlink component inside staged root rejected: {cur}")
    return resolved


def sha256_file(path: Path, *, allow_symlink: bool = False) -> tuple[str, int]:
    if not path.exists():
        raise AssetAttestationError(f"missing file for sha256 verification: {path}")
    if not allow_symlink and path.is_symlink():
        raise AssetAttestationError(f"symlink rejected for security-critical file: {path}")
    if not path.is_file():
        raise AssetAttestationError(f"not a regular file: {path}")
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_bytes(path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def cast_float16_values(values: list[float]) -> list[float]:
    packed = struct.pack(f"<{len(values)}e", *(float(x) for x in values))
    out = list(struct.unpack(f"<{len(values)}e", packed))
    if not all(math.isfinite(x) for x in out):
        raise CacheCustodyError("value overflowed to non-finite under float16 cast")
    return out


_DTYPE_STRUCT = {
    "<f2": ("e", 2, "float"),
    "<f4": ("f", 4, "float"),
    "<i8": ("q", 8, "int"),
}


def encode_npy_array(
    values: list[Any],
    *,
    shape: tuple[int, ...],
    dtype: str = "<f2",
) -> bytes:
    """Encode contiguous float16/float32/int64 array into NumPy .npy v1.0 without numpy/pickle."""
    if dtype not in _DTYPE_STRUCT:
        raise CacheCustodyError(f"unsupported .npy dtype {dtype!r}; allowed: {sorted(_DTYPE_STRUCT)}")
    fmt_char, elem_size, kind = _DTYPE_STRUCT[dtype]
    flat: list[Any] = []

    def _flatten(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for x in node:
                _flatten(x)
        elif kind == "int":
            if not _is_strict_int(node):
                raise CacheCustodyError(f"expected strict int for {dtype}, got {node!r}")
            flat.append(int(node))
        else:
            fval = float(node)
            if not math.isfinite(fval):
                raise CacheCustodyError(f"non-finite value rejected before serialization: {fval!r}")
            flat.append(fval)

    _flatten(values)
    expected = 1
    for dim in shape:
        if not _is_strict_int(dim) or dim <= 0:
            raise CacheCustodyError(f"invalid positive shape dim: {shape!r}")
        expected *= dim
    if len(flat) != expected:
        raise CacheCustodyError(f"payload element count {len(flat)} != expected shape {shape} ({expected})")

    raw_payload = struct.pack(f"<{expected}{fmt_char}", *flat)
    if kind == "float":
        for idx in range(0, len(raw_payload), elem_size):
            val = struct.unpack_from(f"<{fmt_char}", raw_payload, idx)[0]
            if not math.isfinite(val):
                raise CacheCustodyError("value became non-finite under serialized dtype precision")

    header_dict = f"{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape!r}, }}".encode("latin1")
    preamble_len = 10 + len(header_dict) + 1
    pad_len = (-preamble_len) % 64
    header_bytes = header_dict + (b" " * pad_len) + b"\n"
    total_header_len = len(header_bytes)
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", total_header_len) + header_bytes + raw_payload


def decode_and_verify_npy_bytes(
    blob: bytes,
    *,
    expected_shape: tuple[int, ...] | None = None,
    expected_dtype: str | None = None,
) -> dict[str, Any]:
    """Decode and strictly verify .npy bytes with zero pickle support."""
    if len(blob) < 16:
        raise CacheCustodyError("truncated .npy payload")
    if blob[:1] == b"\x80":
        raise CacheCustodyError("FORBIDDEN_PICKLE_MAGIC_REJECTED")
    if not blob.startswith(b"\x93NUMPY"):
        raise CacheCustodyError("invalid .npy magic header")
    major, minor = blob[6], blob[7]
    if (major, minor) == (1, 0):
        hlen = struct.unpack_from("<H", blob, 8)[0]
        header_start = 10
    elif (major, minor) == (2, 0):
        hlen = struct.unpack_from("<I", blob, 8)[0]
        header_start = 12
    else:
        raise CacheCustodyError(f"unsupported .npy format version {(major, minor)}")
    header_end = header_start + hlen
    if header_end > len(blob):
        raise CacheCustodyError("truncated .npy header")
    header_text = blob[header_start:header_end].decode("latin1")
    if "|O" in header_text or "object" in header_text.lower():
        raise CacheCustodyError("object dtype (.npy pickle) rejected")

    m_descr = re.search(r"'descr':\s*'([^']+)'", header_text)
    m_fort = re.search(r"'fortran_order':\s*(True|False)", header_text)
    m_shape = re.search(r"'shape':\s*\(([^)]*)\)", header_text)
    if not (m_descr and m_fort and m_shape):
        raise CacheCustodyError(f"unparseable .npy header: {header_text!r}")
    dtype = m_descr.group(1)
    if dtype not in _DTYPE_STRUCT:
        raise CacheCustodyError(f"unexpected .npy dtype {dtype!r}")
    if m_fort.group(1) != "False":
        raise CacheCustodyError("fortran_order=True rejected")
    dims = tuple(int(p.strip()) for p in m_shape.group(1).split(",") if p.strip())
    if expected_shape is not None and dims != tuple(expected_shape):
        raise CacheCustodyError(f"shape mismatch: got {dims}, expected {expected_shape}")
    if expected_dtype is not None and dtype != expected_dtype:
        raise CacheCustodyError(f"dtype mismatch: got {dtype}, expected {expected_dtype}")

    fmt_char, elem_size, kind = _DTYPE_STRUCT[dtype]
    count = 1
    for d in dims:
        count *= d
    payload = blob[header_end:]
    if len(payload) != count * elem_size:
        raise CacheCustodyError(f"payload length mismatch: got {len(payload)}, expected {count * elem_size}")
    values = list(struct.unpack(f"<{count}{fmt_char}", payload))
    if kind == "float":
        non_finite = sum(1 for v in values if not math.isfinite(v))
        if non_finite:
            raise CacheCustodyError(f"non-finite entries in cached payload: count={non_finite}")
    return {
        "shape": dims,
        "dtype": dtype,
        "count": count,
        "values": values,
        "sha256": sha256_bytes(blob),
        "byte_size": len(blob),
    }


def compute_repeat_metrics(
    a: list[float],
    b: list[float],
    *,
    min_norm_denominator: float = 1e-6,
    max_abs_limit: float | None = None,
    min_cosine_limit: float | None = None,
) -> dict[str, Any]:
    if len(a) != len(b) or not a:
        raise BudgetExceededError(f"repeat tensor length mismatch or empty: {len(a)} vs {len(b)}")
    max_abs = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            raise BudgetExceededError("non-finite value in repeat comparison")
        diff = abs(float(x) - float(y))
        if diff > max_abs:
            max_abs = diff
        dot += float(x) * float(y)
        na += float(x) * float(x)
        nb += float(y) * float(y)
    denom = math.sqrt(na) * math.sqrt(nb)
    valid_denom = denom >= min_norm_denominator
    cosine = (dot / denom) if valid_denom else 0.0
    passed = True
    if max_abs_limit is not None and max_abs > max_abs_limit:
        passed = False
    if min_cosine_limit is not None and (not valid_denom or cosine < min_cosine_limit):
        passed = False
    return {
        "max_abs": max_abs,
        "cosine": cosine,
        "min_cosine": cosine,
        "denominator": denom,
        "denominator_valid_fraction": 1.0 if valid_denom else 0.0,
        "passed": passed,
    }


def compute_per_row_repeat_metrics(
    a: list[float],
    b: list[float],
    *,
    rows: int,
    cols: int,
    min_norm_denominator: float = 1e-6,
    max_abs_limit: float | None = None,
    min_cosine_limit: float | None = None,
) -> dict[str, Any]:
    if rows <= 0 or cols <= 0 or len(a) != rows * cols or len(b) != rows * cols:
        raise BudgetExceededError(f"invalid matrix shape ({rows},{cols}) for len={len(a)},{len(b)}")
    batch_m = compute_repeat_metrics(
        a, b, min_norm_denominator=min_norm_denominator, max_abs_limit=max_abs_limit, min_cosine_limit=min_cosine_limit
    )
    row_metrics: list[dict[str, Any]] = []
    for r in range(rows):
        sl = slice(r * cols, (r + 1) * cols)
        rm = compute_repeat_metrics(
            a[sl],
            b[sl],
            min_norm_denominator=min_norm_denominator,
            max_abs_limit=max_abs_limit,
            min_cosine_limit=min_cosine_limit,
        )
        rm["row_index"] = r
        row_metrics.append(rm)
    min_row_cos = min(m["cosine"] for m in row_metrics)
    max_row_abs = max(m["max_abs"] for m in row_metrics)
    valid_frac = sum(m["denominator_valid_fraction"] for m in row_metrics) / float(rows)
    all_rows_passed = all(m["passed"] for m in row_metrics)
    return {
        "batch_aggregate": batch_m,
        "rows": rows,
        "cols": cols,
        "per_row_min_cosine": min_row_cos,
        "per_row_max_abs": max_row_abs,
        "per_row_denominator_valid_fraction": valid_frac,
        "per_row_all_passed": all_rows_passed,
        "max_abs": max(batch_m["max_abs"], max_row_abs),
        "min_cosine": min(batch_m["cosine"], min_row_cos),
        "denominator_valid_fraction": min(batch_m["denominator_valid_fraction"], valid_frac),
        "passed": bool(batch_m["passed"] and all_rows_passed),
        "per_row": row_metrics,
    }


def validate_vp1_runtime_config_v1(cfg: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(cfg, Mapping):
        return {"ok": False, "errors": ["config must be a mapping"]}
    if cfg.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must equal {SCHEMA_VERSION!r}")

    compat = cfg.get("compatibility_profile", {})
    if compat.get("profile_id") != COMPAT_PROFILE_ID:
        errors.append(f"compatibility_profile.profile_id must equal {COMPAT_PROFILE_ID!r}")
    if compat.get("equality_certification") != "FORBIDDEN_BY_DIMENSIONS_ONLY":
        errors.append("compatibility_profile.equality_certification must be FORBIDDEN_BY_DIMENSIONS_ONLY")
    if compat.get("cache_namespace") != CACHE_NAMESPACE:
        errors.append(f"compatibility_profile.cache_namespace must equal {CACHE_NAMESPACE!r}")
    if compat.get("historical_500_1_mixing_forbidden") is not True:
        errors.append("historical_500_1_mixing_forbidden must be true")

    pol = cfg.get("execution_policy", {})
    if pol.get("policy_id") != POLICY_ID or pol.get("manifest_schema") != MANIFEST_SCHEMA:
        errors.append("execution_policy policy_id/manifest_schema mismatch")
    if tuple(pol.get("mandatory_pin_keys", [])) != MANDATORY_PIN_KEYS:
        errors.append("execution_policy.mandatory_pin_keys mismatch")
    if pol.get("one_shot_nonce_required") is not True or pol.get("stage_specific_ledgers") is not True:
        errors.append("execution_policy requires one_shot_nonce_required and stage_specific_ledgers")
    if pol.get("prospective_text_authorized_strict_bool") is not True:
        errors.append("execution_policy.prospective_text_authorized_strict_bool must be true")
    if not pol.get("target_gpu_uuid"):
        errors.append("execution_policy.target_gpu_uuid missing")

    therm = cfg.get("thermal_and_vram_policy", {})
    if therm.get("gpu_temp_start_max_c") != 80 or therm.get("gpu_temp_start_strict_lt") is not True:
        errors.append("thermal start policy must enforce GPU < 80C")
    if therm.get("gpu_temp_abort_c") != 83 or therm.get("hbm_temp_abort_c") != 85:
        errors.append("thermal abort policy must enforce GPU >= 83C / HBM >= 85C")
    if therm.get("ceiling_is_not_reservation") is not True:
        errors.append("task_vram_ceiling_mib must explicitly declare ceiling_is_not_reservation=true")
    if not _is_strict_int(therm.get("shared_gpu_owner_headroom_mib")) or therm["shared_gpu_owner_headroom_mib"] < 1024:
        errors.append("shared_gpu_owner_headroom_mib must be >= 1024 MiB")
    if float(therm.get("query_timeout_sec", 99.0)) > float(therm.get("max_observation_gap_sec", 0.0)):
        errors.append("query_timeout_sec must be <= max_observation_gap_sec")

    assets = cfg.get("model_assets", {})
    if assets.get("repo_id") != HF_PRIOR_REPO_ID or assets.get("revision") != HF_PRIOR_REVISION:
        errors.append("model_assets repo_id/revision mismatch")
    if assets.get("disallow_pickle_bin_weights") is not True:
        errors.append("disallow_pickle_bin_weights must be true")
    files = assets.get("files", {})
    if not isinstance(files, Mapping) or len(files) != 13:
        errors.append("model_assets.files must pin exactly 13 allowlisted files")
    else:
        for rel, meta in files.items():
            if not isinstance(meta, Mapping) or not _is_hex64(meta.get("sha256")) or not _is_strict_int(meta.get("size_bytes")):
                errors.append(f"invalid asset entry for {rel!r}")
            if str(rel).lower().endswith(FORBIDDEN_WEIGHT_EXTS):
                errors.append(f"forbidden weight extension in asset pin: {rel!r}")

    tok = cfg.get("tokenizer_and_prior_contract", {})
    if tok.get("clip_max_tokens") != CLIP_MAX_TOKENS or tok.get("allow_truncation") is not False:
        errors.append("tokenizer must pin clip_max_tokens=77 and allow_truncation=false")
    if tok.get("forbid_config_edits") is not True:
        errors.append("tokenizer_and_prior_contract.forbid_config_edits must be true")
    if tok.get("preprocessing_profile") != PREPROCESSING_PROFILE:
        errors.append("preprocessing_profile must be explicitly versioned")
    persist = tok.get("persist_text_artifacts", {})
    if persist != {"pooled": [1, 1280], "hidden": [77, 1280], "attention_mask": [1, 77], "input_ids": [1, 77]}:
        errors.append("persist_text_artifacts must require pooled, hidden [77,1280], attention_mask, input_ids")
    if tok.get("prior_architecture_class") != "PriorTransformer" or tok.get("forbid_unet") is not True:
        errors.append("prior_architecture_class must be PriorTransformer with forbid_unet=true")
    if tok.get("scheduler_class") != "UnCLIPScheduler":
        errors.append("scheduler_class must be UnCLIPScheduler")
    if tok.get("guidance_scale") != 4.0 or tok.get("negative_prompt") is not None or tok.get("num_inference_steps") != 30:
        errors.append("Prior contract must pin guidance_scale=4.0, negative_prompt=None, num_inference_steps=30")
    if tok.get("decoder_enabled") is not False:
        errors.append("decoder_enabled must be false")

    dec_bounds = cfg.get("decode_and_cache_bounds", {})
    if not _is_strict_int(dec_bounds.get("max_live_rgb_buffer_bytes")) or dec_bounds["max_live_rgb_buffer_bytes"] < 48 * 1024 * 1024:
        errors.append("max_live_rgb_buffer_bytes must be >= 48 MiB")
    if dec_bounds.get("allow_repeat_redecode_on_cache_hit") is not False:
        errors.append("allow_repeat_redecode_on_cache_hit must be false")

    cohort = cfg.get("cohort_and_admission", {})
    if cohort.get("cohort_id") != "train40_wave1" or cohort.get("split") != "train" or str(cohort.get("wave")) != "1":
        errors.append("cohort_and_admission must pin train40_wave1 / split=train / wave=1")
    if tuple(cohort.get("groups", [])) != VP1_GROUPS:
        errors.append("cohort_and_admission.groups must equal exact 8 wave=1 TRAIN groups")
    sids = cohort.get("sample_ids", [])
    if not isinstance(sids, list) or len(sids) != VP1_TOTAL_CLIPS or len(set(sids)) != VP1_TOTAL_CLIPS:
        errors.append("cohort_and_admission.sample_ids must contain exact 40 unique clips")
    if tuple(cohort.get("vp0_reused_sample_ids", [])) != VP0_REUSED_SAMPLE_IDS:
        errors.append("cohort_and_admission.vp0_reused_sample_ids must pin exact 5 VP0 clips")
    new_sids = cohort.get("new_sample_ids", [])
    if not isinstance(new_sids, list) or len(new_sids) != VP1_NEW_CLIPS or set(new_sids) & set(VP0_REUSED_SAMPLE_IDS):
        errors.append("cohort_and_admission.new_sample_ids must contain exact 35 disjoint new clips")
    elif set(new_sids) | set(VP0_REUSED_SAMPLE_IDS) != set(sids):
        errors.append("vp0_reused_sample_ids union new_sample_ids must equal sample_ids")
    if (
        cohort.get("l1_requires_signed_manifest") is not True
        or cohort.get("vp2_locked") is not True
        or cohort.get("vp3_locked") is not True
        or cohort.get("vp4_locked") is not True
    ):
        errors.append("l1_requires_signed_manifest, vp2_locked, vp3_locked, and vp4_locked must be true")

    clips = cohort.get("clips", {})
    if not isinstance(clips, Mapping) or len(clips) != VP1_TOTAL_CLIPS or set(clips.keys()) != set(sids):
        errors.append("cohort clips must contain exact 40 VP1 sample_ids")
    else:
        total_40 = 0
        new_35 = 0
        for sid in sids:
            c = clips[sid]
            if c.get("split") != "train" or str(c.get("wave")) != "1" or c.get("group_id") not in VP1_GROUPS:
                errors.append(f"non-TRAIN or non-wave1 clip forbidden: {sid}")
                continue
            exp_vp0 = sid in VP0_REUSED_SAMPLE_IDS
            if c.get("vp0_pre_cached") is not exp_vp0:
                errors.append(f"vp0_pre_cached mismatch on {sid}: {c.get('vp0_pre_cached')} != {exp_vp0}")
            sb = int(c["source_bytes"])
            total_40 += sb
            if not exp_vp0:
                new_35 += sb
        if total_40 != VP1_TOTAL_SOURCE_BYTES_40 or cohort.get("expected_decoded_source_bytes_total_40") != VP1_TOTAL_SOURCE_BYTES_40:
            errors.append(f"expected total 40-clip bytes={VP1_TOTAL_SOURCE_BYTES_40}, got {total_40}")
        if new_35 != VP1_NEW_SOURCE_BYTES_35 or cohort.get("expected_new_decoded_source_bytes_35") != VP1_NEW_SOURCE_BYTES_35:
            errors.append(f"expected new 35-clip bytes={VP1_NEW_SOURCE_BYTES_35}, got {new_35}")

    budget = cfg.get("primary_and_repeat_budget", {})
    prim = budget.get("primary", {})
    rep = budget.get("fixed_repeat", {})
    ceil = budget.get("cumulative_ceilings", {})
    pairs = (
        ("video_file_decodes", "max_video_file_decodes"),
        ("unique_frames", "max_unique_frames"),
        ("vision_forward_calls", "max_vision_forward_calls"),
        ("prior_internal_zero_image_encoder_calls", "max_prior_internal_zero_image_encoder_calls"),
        ("caption_text_encoder_calls", "max_caption_text_encoder_calls"),
        ("prior_internal_text_encoder_calls", "max_prior_internal_text_encoder_calls"),
        ("total_text_encoder_calls", "max_total_text_encoder_calls"),
        ("prior_scheduler_steps", "max_prior_scheduler_steps"),
        ("prior_transformer_calls", "max_prior_transformer_calls"),
        ("prior_single_sample_denoiser_evals", "max_prior_single_sample_denoiser_evals"),
    )
    for k, c_k in pairs:
        if not (_is_strict_int(prim.get(k)) and _is_strict_int(rep.get(k)) and _is_strict_int(ceil.get(c_k))):
            errors.append(f"non-int primary/repeat/ceiling budget entry for {k}")
        elif prim[k] + rep[k] > ceil[c_k]:
            errors.append(f"primary({prim[k]}) + fixed_repeat({rep[k]}) exceeds ceiling {c_k}({ceil[c_k]})")
    if prim.get("caption_text_encoder_calls", 0) + prim.get("prior_internal_text_encoder_calls", 0) != prim.get("total_text_encoder_calls", -1):
        errors.append("primary total_text_encoder_calls mismatch")
    if rep.get("caption_text_encoder_calls", 0) + rep.get("prior_internal_text_encoder_calls", 0) != rep.get("total_text_encoder_calls", -1):
        errors.append("fixed_repeat total_text_encoder_calls mismatch")
    if ceil.get("max_video_file_decodes") != 35 or ceil.get("max_unique_frames") != 4480:
        errors.append("VP1 ceilings must pin max_video_file_decodes=35 and max_unique_frames=4480")
    if ceil.get("max_total_cache_bytes") != VP1_CACHE_CAP_BYTES:
        errors.append(f"max_total_cache_bytes must equal {VP1_CACHE_CAP_BYTES}")
    if ceil.get("max_wall_clock_seconds") != 1800 or ceil.get("max_retries_per_clip") != 0:
        errors.append("VP1 ceilings must pin max_wall_clock_seconds=1800 and max_retries_per_clip=0")
    if rep.get("repeat_sample_id") not in set(new_sids):
        errors.append("fixed_repeat.repeat_sample_id must be a new uncached VP1 clip (e.g., s3p_0050)")

    return {"ok": not errors, "errors": errors}


def verify_stage_execution_manifest_v1(
    manifest: Any,
    *,
    cfg: Mapping[str, Any],
    expected_stage: str,
    expected_file_paths: Mapping[str, Path],
    asset_attestation: Mapping[str, Any] | None = None,
    stage1_receipt_path: Path | None = None,
    stage2_receipt_path: Path | None = None,
    vp0_stage3_receipt_path: Path | None = None,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of VP1 stage execution manifest and predecessor receipts."""
    if expected_stage not in STAGES_VALID:
        raise ReleaseCustodyError(f"invalid expected_stage: {expected_stage!r}")
    if not isinstance(manifest, Mapping):
        raise ReleaseCustodyError("execution manifest must be a mapping")
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise ReleaseCustodyError(f"manifest schema_version mismatch: {manifest.get('schema_version')!r}")
    if manifest.get("policy_id") != POLICY_ID:
        raise ReleaseCustodyError(f"manifest policy_id mismatch: {manifest.get('policy_id')!r}")
    if manifest.get("stage") != expected_stage:
        raise ReleaseCustodyError(f"manifest stage mismatch: {manifest.get('stage')!r} != {expected_stage!r}")
    if manifest.get("vp2_authorized") is not False:
        raise ReleaseCustodyError("vp2_authorized must be strict boolean false")
    if expected_stage == "stage3_vp1" and manifest.get("vp1_authorized") is not True:
        raise ReleaseCustodyError("stage3_vp1 requires vp1_authorized strict boolean true")

    pt_auth = manifest.get("prospective_text_authorized")
    if not isinstance(pt_auth, bool):
        raise ReleaseCustodyError(f"prospective_text_authorized must be strict bool, got {type(pt_auth).__name__}")

    nonce = manifest.get("nonce")
    if not isinstance(nonce, str) or len(nonce.strip()) < 12:
        raise ReleaseCustodyError("missing or short stage execution nonce (<12 chars)")

    expires = manifest.get("expires_at_epoch")
    if not _is_strict_num(expires):
        raise ReleaseCustodyError("manifest missing numeric expires_at_epoch")
    now = time.time() if now_epoch is None else float(now_epoch)
    if float(expires) <= now:
        raise ReleaseCustodyError(f"manifest expired: {expires} <= {now}")

    expected_uuid = str(cfg["execution_policy"]["target_gpu_uuid"])
    got_uuid = str(manifest.get("target_gpu_uuid", ""))
    if normalize_gpu_uuid(got_uuid) != normalize_gpu_uuid(expected_uuid):
        raise ReleaseCustodyError(f"target_gpu_uuid mismatch: {got_uuid!r} != {expected_uuid!r}")

    mandatory_set = set(MANDATORY_PIN_KEYS)
    if set(expected_file_paths.keys()) != mandatory_set:
        raise ReleaseCustodyError(
            f"caller must supply exact mandatory file set {sorted(mandatory_set)}; got {sorted(expected_file_paths.keys())}"
        )
    pinned = manifest.get("pinned_sha256")
    if not isinstance(pinned, Mapping) or set(pinned.keys()) != mandatory_set:
        raise ReleaseCustodyError("pinned_sha256 exact key set mismatch")

    observed_pins: dict[str, str] = {}
    for key in MANDATORY_PIN_KEYS:
        exp_sha = pinned.get(key)
        if not _is_hex64(exp_sha):
            raise ReleaseCustodyError(f"invalid 64-hex pin for {key!r}")
        got_sha, _ = sha256_file(expected_file_paths[key], allow_symlink=False)
        if got_sha != exp_sha:
            raise ReleaseCustodyError(f"pin mismatch for {key}: got {got_sha}, expected {exp_sha}")
        observed_pins[key] = got_sha

    exp_assets_sha = manifest.get("assets_manifest_sha256")
    if not _is_hex64(exp_assets_sha):
        raise ReleaseCustodyError("manifest missing valid assets_manifest_sha256")
    if asset_attestation is not None and asset_attestation.get("assets_manifest_sha256") != exp_assets_sha:
        raise ReleaseCustodyError("assets_manifest_sha256 mismatch")

    preds = manifest.get("predecessor_receipts")
    if not isinstance(preds, Mapping) or not _is_hex64(preds.get("stage1_receipt_sha256")):
        raise ReleaseCustodyError("manifest missing predecessor_receipts.stage1_receipt_sha256")
    if stage1_receipt_path is not None:
        s1_sha, _ = sha256_file(stage1_receipt_path, allow_symlink=False)
        if s1_sha != preds["stage1_receipt_sha256"]:
            raise ReleaseCustodyError(f"stage1 receipt sha mismatch: {s1_sha} != {preds['stage1_receipt_sha256']}")
        s1_obj = json.loads(stage1_receipt_path.read_text(encoding="utf-8"))
        if s1_obj.get("status") != "COMPLETED" or s1_obj.get("assets_manifest_sha256") != exp_assets_sha:
            raise ReleaseCustodyError("stage1 receipt status or assets_manifest_sha256 invalid")

    vp0_receipt_obj: dict[str, Any] | None = None
    if expected_stage == "stage3_vp1":
        for rk, rp in (
            ("stage2_receipt_sha256", stage2_receipt_path),
            ("vp0_stage3_receipt_sha256", vp0_stage3_receipt_path),
        ):
            if not _is_hex64(preds.get(rk)):
                raise ReleaseCustodyError(f"stage3_vp1 requires predecessor_receipts.{rk}")
            if rp is None:
                raise ReleaseCustodyError(f"stage3_vp1 requires concrete path for {rk}")
            got_rsha, _ = sha256_file(rp, allow_symlink=False)
            if got_rsha != preds[rk]:
                raise ReleaseCustodyError(f"{rk} mismatch: {got_rsha} != {preds[rk]}")

        assert stage2_receipt_path is not None and vp0_stage3_receipt_path is not None
        s2_obj = json.loads(stage2_receipt_path.read_text(encoding="utf-8"))
        if s2_obj.get("ok") is not True or s2_obj.get("stage") != "stage2_preflight":
            raise ReleaseCustodyError("stage2 preflight receipt invalid")
        vp0_receipt_obj = json.loads(vp0_stage3_receipt_path.read_text(encoding="utf-8"))
        if (
            vp0_receipt_obj.get("ok") is not True
            or vp0_receipt_obj.get("vp0_run_status") != "COMPLETE_VP0"
            or vp0_receipt_obj.get("repeat_all_passed") is not True
            or vp0_receipt_obj.get("assets_manifest_sha256") != exp_assets_sha
        ):
            raise ReleaseCustodyError("vp0_stage3_receipt invalid or incomplete")

    return {
        "verified": True,
        "policy_id": POLICY_ID,
        "stage": expected_stage,
        "nonce": nonce.strip(),
        "manifest_sha256": sha256_bytes(canonical_json_bytes(manifest)),
        "observed_pins": observed_pins,
        "assets_manifest_sha256": exp_assets_sha,
        "target_gpu_uuid": expected_uuid,
        "prospective_text_authorized": pt_auth,
        "vp0_stage3_receipt": vp0_receipt_obj,
        "vp0_stage3_receipt_sha256": preds.get("vp0_stage3_receipt_sha256"),
    }


class OneShotNonceLedger:
    def __init__(self, ledger_path: Path, *, stage: str):
        if stage not in STAGES_VALID:
            raise ReleaseCustodyError(f"invalid ledger stage: {stage!r}")
        self.ledger_path = ledger_path
        self.stage = stage
        self.lock_path = ledger_path.with_suffix(".lock")

    def _entry_key(self, nonce: str) -> str:
        return f"{self.stage}:{nonce}"

    def _with_lock(self, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                if self.ledger_path.exists():
                    data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                else:
                    data = {"schema_version": "s3p-vp1-stage-nonce-ledger-v1", "stage": self.stage, "entries": {}}
                if data.get("stage") != self.stage:
                    raise ReleaseCustodyError(
                        f"ledger stage mismatch: file={data.get('stage')!r} != expected={self.stage!r}"
                    )
                updated = fn(data)
                atomic_write_json(self.ledger_path, updated)
                return updated
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def reserve(self, nonce: str, *, manifest_sha256: str) -> dict[str, Any]:
        if not nonce or not _is_hex64(manifest_sha256):
            raise ReleaseCustodyError("invalid nonce or manifest_sha256")
        key = self._entry_key(nonce)

        def _op(data: dict[str, Any]) -> dict[str, Any]:
            entries = data.setdefault("entries", {})
            if key in entries:
                raise ReleaseCustodyError(f"ONE_SHOT_NONCE_ALREADY_CONSUMED: {key} ({entries[key]['status']})")
            entries[key] = {
                "stage": self.stage,
                "nonce": nonce,
                "status": "RESERVED",
                "manifest_sha256": manifest_sha256,
                "reserved_at_epoch": time.time(),
            }
            return data

        return self._with_lock(_op)["entries"][key]

    def finalize(self, nonce: str, *, status: str, reason: str) -> dict[str, Any]:
        if status not in ("COMPLETED", "ABORTED"):
            raise ReleaseCustodyError(f"invalid final ledger status: {status!r}")
        key = self._entry_key(nonce)

        def _op(data: dict[str, Any]) -> dict[str, Any]:
            entries = data.setdefault("entries", {})
            if key not in entries:
                raise ReleaseCustodyError(f"cannot finalize unreserved stage nonce: {key}")
            if entries[key]["status"] != "RESERVED":
                raise ReleaseCustodyError(f"stage nonce {key} already finalized as {entries[key]['status']}")
            entries[key]["status"] = status
            entries[key]["finalized_at_epoch"] = time.time()
            entries[key]["reason"] = reason
            return data

        return self._with_lock(_op)["entries"][key]


def verify_local_model_assets_v1(assets_dir: Path, cfg: Mapping[str, Any]) -> dict[str, Any]:
    if not assets_dir.exists() or not assets_dir.is_dir():
        raise AssetAttestationError(f"assets directory missing: {assets_dir}")

    pinned_files: Mapping[str, Mapping[str, Any]] = cfg["model_assets"]["files"]
    pinned_rel_set = set(pinned_files.keys())

    found_files: set[str] = set()
    for child in assets_dir.rglob("*"):
        if child.is_symlink():
            raise AssetAttestationError(f"FORBIDDEN_SYMLINK_IN_ASSETS: {child}")
        if child.is_file():
            rel = child.relative_to(assets_dir).as_posix()
            if child.suffix.lower() in FORBIDDEN_WEIGHT_EXTS:
                raise AssetAttestationError(f"FORBIDDEN_PICKLE_WEIGHT_FILE: {child}")
            found_files.add(rel)

    extra = sorted(found_files - pinned_rel_set)
    if extra:
        raise AssetAttestationError(f"UNALLOWLISTED_EXTRA_FILES_IN_ASSETS: {extra}")

    verified: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for rel, meta in pinned_files.items():
        got_sha, got_size = sha256_file(assets_dir / rel, allow_symlink=False)
        if got_size != int(meta["size_bytes"]):
            raise AssetAttestationError(f"asset size mismatch for {rel}: {got_size} != {meta['size_bytes']}")
        if got_sha != meta["sha256"]:
            raise AssetAttestationError(f"asset sha256 mismatch for {rel}: {got_sha} != {meta['sha256']}")
        verified[rel] = {"size_bytes": got_size, "sha256": got_sha}
        total_bytes += got_size

    te_cfg = json.loads((assets_dir / "text_encoder/config.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((assets_dir / "tokenizer/tokenizer_config.json").read_text(encoding="utf-8"))
    pr_cfg = json.loads((assets_dir / "prior/config.json").read_text(encoding="utf-8"))
    sch_cfg = json.loads((assets_dir / "scheduler/scheduler_config.json").read_text(encoding="utf-8"))

    for key, expected in EXPECTED_TEXT_ENCODER_CONFIG_TOKENS.items():
        if te_cfg.get(key) != expected:
            raise AssetAttestationError(f"text_encoder/config.json {key}={te_cfg.get(key)!r} != {expected!r}")
    if tok_cfg.get("model_max_length") != CLIP_MAX_TOKENS or tok_cfg.get("tokenizer_class") != "CLIPTokenizer":
        raise AssetAttestationError("tokenizer_config.json does not match CLIPTokenizer / 77")
    if pr_cfg.get("embedding_dim") != 1280 or pr_cfg.get("num_embeddings") != CLIP_MAX_TOKENS:
        raise AssetAttestationError("prior/config.json embedding_dim/num_embeddings mismatch")
    if sch_cfg.get("_class_name", sch_cfg.get("scheduler_class")) != "UnCLIPScheduler":
        raise AssetAttestationError("scheduler_config.json is not UnCLIPScheduler")

    return {
        "attested": True,
        "file_count": len(verified),
        "total_bytes": total_bytes,
        "assets_manifest_sha256": sha256_bytes(canonical_json_bytes(verified)),
        "verified_files": verified,
        "text_encoder_config_special_tokens": {k: te_cfg[k] for k in EXPECTED_TEXT_ENCODER_CONFIG_TOKENS},
        "effective_eos_pooling_behavior": EFFECTIVE_EOS_BEHAVIOR,
        "config_edits_permitted": False,
    }


def _extract_token_ids(raw_out: Any) -> tuple[list[int], list[int] | None, bool]:
    if isinstance(raw_out, Mapping):
        ids = raw_out.get("input_ids")
        mask = raw_out.get("attention_mask")
        trunc = bool(raw_out.get("truncated", False) or raw_out.get("overflowing_tokens"))
    elif hasattr(raw_out, "input_ids"):
        ids = getattr(raw_out, "input_ids")
        mask = getattr(raw_out, "attention_mask", None)
        trunc = bool(getattr(raw_out, "truncated", False))
    else:
        raise TokenizerGateError(f"unsupported tokenizer output type: {type(raw_out).__name__}")

    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if mask is not None and hasattr(mask, "tolist"):
        mask = mask.tolist()
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    if isinstance(mask, list) and mask and isinstance(mask[0], list):
        mask = mask[0]
    if not isinstance(ids, list) or not ids or not all(_is_strict_int(x) and x >= 0 for x in ids):
        raise TokenizerGateError("tokenizer returned malformed input_ids")
    mask_out = [int(x) for x in mask] if isinstance(mask, list) else None
    return [int(x) for x in ids], mask_out, trunc


class VerifiedLocalTokenizerGate:
    def __init__(
        self,
        *,
        tokenizer: Any,
        asset_attestation: Mapping[str, Any],
        execution_mode: str = "REAL_LOCAL_PINNED_ASSETS",
        _test_token: object | None = None,
    ):
        if not isinstance(asset_attestation, Mapping) or asset_attestation.get("attested") is not True:
            raise TokenizerGateError("tokenizer requires verified local asset_attestation first")
        if tokenizer is None or not callable(tokenizer):
            raise TokenizerGateError("missing callable tokenizer")
        if execution_mode == "REAL_LOCAL_PINNED_ASSETS":
            if getattr(tokenizer, "_is_synthetic_test_tokenizer", False):
                raise TokenizerGateError("SYNTHETIC_CALLABLE_CANNOT_CLAIM_REAL_TOKENIZER_EXECUTION")
            if "CLIPTokenizer" not in type(tokenizer).__name__:
                raise TokenizerGateError(f"expected CLIPTokenizer instance, got {type(tokenizer).__name__!r}")
        elif execution_mode == "SYNTHETIC_INTEGRATION_TEST":
            if _test_token is not _SYNTHETIC_TEST_TOKEN:
                raise TokenizerGateError("SYNTHETIC_INTEGRATION_TEST requires internal _SYNTHETIC_TEST_TOKEN")
        else:
            raise TokenizerGateError(f"unknown execution_mode: {execution_mode!r}")

        self.tokenizer = tokenizer
        self.asset_attestation = dict(asset_attestation)
        self.execution_mode = execution_mode
        self.status_label = (
            "ACTUAL_PINNED_TOKENIZER_EXECUTION"
            if execution_mode == "REAL_LOCAL_PINNED_ASSETS"
            else "SYNTHETIC_INTEGRATION_TEST_ONLY"
        )

    def validate_for_both_lanes(self, text: str) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise TokenizerGateError("empty or non-string caption rejected")

        raw_out = self.tokenizer(text, truncation=False, padding=False)
        raw_ids, _, raw_trunc = _extract_token_ids(raw_out)
        if raw_trunc:
            raise TokenizerGateError("hidden truncation signal reported during unpadded tokenization")
        if len(raw_ids) > CLIP_MAX_TOKENS:
            raise TokenizerGateError(f"raw token length {len(raw_ids)} > {CLIP_MAX_TOKENS}; truncation forbidden")
        if raw_ids[0] != CLIP_BOS_TOKEN_ID or raw_ids[-1] != CLIP_EOS_TOKEN_ID:
            raise TokenizerGateError(
                f"invalid BOS/EOS framing: expected ({CLIP_BOS_TOKEN_ID},{CLIP_EOS_TOKEN_ID}), got ({raw_ids[0]},{raw_ids[-1]})"
            )
        if raw_ids.count(CLIP_EOS_TOKEN_ID) != 1 or raw_ids.count(CLIP_BOS_TOKEN_ID) != 1:
            raise TokenizerGateError("duplicate BOS or EOS token detected in raw sequence")
        if len(raw_ids) > 2 and max(raw_ids[1:-1]) >= CLIP_EOS_TOKEN_ID:
            raise TokenizerGateError("interior token id >= 49407 breaks PR #24773 argmax pooling invariant")

        pad_out = self.tokenizer(text, padding="max_length", max_length=CLIP_MAX_TOKENS, truncation=False)
        pad_ids, pad_mask, pad_trunc = _extract_token_ids(pad_out)
        if pad_trunc or len(pad_ids) != CLIP_MAX_TOKENS:
            raise TokenizerGateError(f"padded tensor length invalid: {len(pad_ids)} != {CLIP_MAX_TOKENS}")
        if pad_ids[: len(raw_ids)] != raw_ids:
            raise TokenizerGateError("padded token prefix diverges from raw unpadded token ids")
        if any(tok != CLIP_PAD_TOKEN_ID for tok in pad_ids[len(raw_ids) :]):
            raise TokenizerGateError(f"non-{CLIP_PAD_TOKEN_ID} pad token found beyond EOS")
        expected_mask = [1] * len(raw_ids) + [0] * (CLIP_MAX_TOKENS - len(raw_ids))
        if pad_mask != expected_mask:
            raise TokenizerGateError("attention_mask misaligned with BOS/EOS token count")

        argmax_idx = max(range(len(pad_ids)), key=lambda i: (pad_ids[i], -i))
        true_eos_idx = len(raw_ids) - 1
        if argmax_idx != true_eos_idx:
            raise TokenizerGateError(f"EOS argmax pooling index {argmax_idx} != true EOS {true_eos_idx}")

        return {
            "passed": True,
            "lanes_verified": ("text_encoder", "prior"),
            "raw_token_count": len(raw_ids),
            "padded_length": len(pad_ids),
            "raw_input_ids": raw_ids,
            "padded_input_ids": pad_ids,
            "attention_mask": pad_mask,
            "argmax_eos_index": argmax_idx,
            "true_eos_index": true_eos_idx,
            "effective_eos_pooling_behavior": EFFECTIVE_EOS_BEHAVIOR,
            "tokenizer_execution_status": self.status_label,
            "assets_manifest_sha256": self.asset_attestation["assets_manifest_sha256"],
        }


def l1_receipt_status_v1(signed_l1_receipt: Any = None, *, signature_verified: bool = False) -> dict[str, Any]:
    if not signed_l1_receipt or not signature_verified:
        return {"l1_mounted": False, "l1_receipt_status": L1_NOT_MOUNTED}
    return {"l1_mounted": True, "l1_receipt_status": "MOUNTED_ACCEPTED"}


class SignedAdmissionBrokerV1:
    """Default-deny positive broker binding, hashing, and consuming immutable staged bytes for VP1."""

    def __init__(
        self,
        *,
        cfg: Mapping[str, Any],
        roster_csv_path: Path,
        allowlist_json_path: Path,
        manifest_verification: Mapping[str, Any],
        staged_root: Path | None = None,
        l1_receipt: Mapping[str, Any] | None = None,
        l1_signature_verified: bool = False,
    ):
        if not manifest_verification.get("verified"):
            raise AdmissionDeniedError("stage manifest must be verified before initializing admission broker")
        self.cfg = cfg
        self.staged_root = staged_root
        self.prospective_text_authorized = bool(manifest_verification.get("prospective_text_authorized", False))
        self.l1_state = l1_receipt_status_v1(l1_receipt, signature_verified=l1_signature_verified)

        pins = manifest_verification["observed_pins"]
        roster_sha, _ = sha256_file(roster_csv_path, allow_symlink=False)
        allow_sha, _ = sha256_file(allowlist_json_path, allow_symlink=False)
        if roster_sha != pins["roster_csv"] or allow_sha != pins["allowlist_json"]:
            raise AdmissionDeniedError("ADMIT_DENY_PINNED_ROSTER_OR_ALLOWLIST_BYTES_MISMATCH")

        self.roster: dict[str, dict[str, str]] = {}
        with roster_csv_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                sid = str(row.get("sample_id", "")).strip()
                if sid:
                    self.roster[sid] = {k: str(v).strip() for k, v in row.items()}

        expected_sids = list(cfg["cohort_and_admission"]["sample_ids"])
        allow_obj = json.loads(allowlist_json_path.read_text(encoding="utf-8"))
        entries = allow_obj.get("clips") if isinstance(allow_obj, Mapping) else allow_obj
        if not isinstance(entries, list) or len(entries) != VP1_TOTAL_CLIPS:
            raise AdmissionDeniedError(f"ADMIT_DENY_ALLOWLIST_MUST_PIN_EXACT_{VP1_TOTAL_CLIPS}_CLIPS")

        self.allowlist: dict[str, dict[str, Any]] = {}
        for row in entries:
            sid = str(row.get("sample_id", "")).strip()
            if not sid or sid in self.allowlist:
                raise AdmissionDeniedError(f"ADMIT_DENY_INVALID_ALLOWLIST_ENTRY: {sid!r}")
            self.allowlist[sid] = dict(row)
        if set(self.allowlist.keys()) != set(expected_sids):
            raise AdmissionDeniedError("ADMIT_DENY_ALLOWLIST_NOT_EXACT_VP1_TRAIN40")

        for sid in expected_sids:
            exp = self.allowlist[sid]
            cfg_clip = self.cfg["cohort_and_admission"]["clips"][sid]
            for field in ("group_id", "role", "split", "wave", "source_video_sha256", "pts_sha256", "text_sha256"):
                if str(exp.get(field)) != str(cfg_clip.get(field)):
                    raise AdmissionDeniedError(f"ADMIT_DENY_ALLOWLIST_CONFIG_MISMATCH: {sid}.{field}")
            if bool(exp.get("vp0_pre_cached")) != bool(cfg_clip.get("vp0_pre_cached")):
                raise AdmissionDeniedError(f"ADMIT_DENY_VP0_PRECACHED_MISMATCH: {sid}")
            rrow = self.roster.get(sid)
            if (
                not rrow
                or rrow.get("split") != "train"
                or str(rrow.get("wave")) != "1"
                or rrow.get("group_id") != cfg_clip["group_id"]
                or rrow.get("role") != cfg_clip["role"]
            ):
                raise AdmissionDeniedError(f"ADMIT_DENY_ROSTER_ROLE_OR_WAVE_MISMATCH: {sid}")
            if str(rrow.get("allow_train_input", "false")).lower() != "true":
                raise AdmissionDeniedError(f"ADMIT_DENY_ROSTER_FLAG_FALSE: {sid}")

    def admit_and_read_clip_bytes(
        self,
        *,
        sample_id: str,
        video_path: Path,
        prospective_text_path: Path | None = None,
    ) -> dict[str, Any]:
        if sample_id not in self.allowlist:
            raise AdmissionDeniedError(f"ADMIT_DENY_NOT_IN_VP1_ALLOWLIST: {sample_id!r}")
        cfg_clip = self.cfg["cohort_and_admission"]["clips"][sample_id]

        safe_video_path = ensure_safe_regular_file(video_path, allowed_root=self.staged_root)
        raw_video_bytes = safe_video_path.read_bytes()
        actual_vid_bytes = len(raw_video_bytes)
        actual_vid_sha = sha256_bytes(raw_video_bytes)
        if actual_vid_bytes != int(cfg_clip["source_bytes"]) or actual_vid_sha != cfg_clip["source_video_sha256"]:
            raise AdmissionDeniedError(
                f"ADMIT_DENY_ACTUAL_VIDEO_PAYLOAD_MISMATCH: {sample_id} bytes={actual_vid_bytes} sha={actual_vid_sha}"
            )

        text_authorized_for_clip = False
        actual_text_sha: str | None = None
        actual_text: str | None = None
        actual_text_bytes = 0
        if self.prospective_text_authorized and prospective_text_path is not None:
            safe_text_path = ensure_safe_regular_file(prospective_text_path, allowed_root=self.staged_root)
            raw_text_bytes = safe_text_path.read_bytes()
            actual_text_bytes = len(raw_text_bytes)
            actual_text_sha = sha256_bytes(raw_text_bytes)
            if actual_text_sha != cfg_clip["text_sha256"]:
                raise AdmissionDeniedError(
                    f"ADMIT_DENY_ACTUAL_TEXT_PAYLOAD_MISMATCH: {sample_id} got {actual_text_sha}"
                )
            actual_text = raw_text_bytes.decode("utf-8")
            text_authorized_for_clip = True

        return {
            "admitted": True,
            "sample_id": sample_id,
            "group_id": cfg_clip["group_id"],
            "role": cfg_clip["role"],
            "split": cfg_clip["split"],
            "wave": cfg_clip["wave"],
            "vp0_pre_cached": bool(cfg_clip["vp0_pre_cached"]),
            "safe_video_path": safe_video_path,
            "raw_video_bytes": raw_video_bytes,
            "actual_video_sha256": actual_vid_sha,
            "actual_video_bytes": actual_vid_bytes,
            "pts_sha256": cfg_clip["pts_sha256"],
            "text_authorized": text_authorized_for_clip,
            "actual_text_sha256": actual_text_sha,
            "actual_text": actual_text,
            "actual_text_bytes": actual_text_bytes,
            "l1_receipt_status": self.l1_state["l1_receipt_status"],
        }


class ActualResourceAccountingLedger:
    def __init__(self, cfg: Mapping[str, Any]):
        self.ceilings = dict(cfg["primary_and_repeat_budget"]["cumulative_ceilings"])
        self.reserved: dict[str, int | float] = {k: 0 for k in REQUIRED_TELEMETRY_KEYS}
        self.attempted: dict[str, int] = {k: 0 for k in REQUIRED_TELEMETRY_KEYS}
        self.completed: dict[str, int | float] = {k: 0 for k in REQUIRED_TELEMETRY_KEYS}
        self.failed: dict[str, int] = {k: 0 for k in REQUIRED_TELEMETRY_KEYS}
        self.byte_flows = {
            "cumulative_read_bytes": 0,
            "cumulative_decode_rgb_bytes": 0,
            "cumulative_cache_write_bytes": 0,
            "vp0_reused_cache_bytes": 0,
            "peak_live_rgb_buffer_bytes": 0,
        }
        self.measured_vram = {
            "peak_vram_allocated_bytes": 0,
            "peak_vram_reserved_bytes": 0,
            "peak_process_vram_bytes": 0,
        }
        self._start_mono = time.monotonic()

    def elapsed_wall_seconds(self) -> float:
        wall = max(1e-6, time.monotonic() - self._start_mono)
        cap = float(self.ceilings["max_wall_clock_seconds"])
        if wall > cap:
            raise BudgetExceededError(f"WALL_CLOCK_CAP_EXCEEDED: {wall:.3f}s > {cap}s")
        self.reserved["wall_clock_seconds"] = round(wall, 4)
        self.completed["wall_clock_seconds"] = round(wall, 4)
        return wall

    def _cap_check(self, key: str, candidate: int | float) -> None:
        cap_key = USAGE_TO_CAP_KEY[key]
        cap_val = float(self.ceilings[cap_key])
        if float(candidate) > cap_val:
            raise BudgetExceededError(f"CUMULATIVE_CAP_EXCEEDED: {key}={candidate} > {cap_key}={cap_val}")

    def reserve(self, deltas: Mapping[str, int]) -> None:
        if not isinstance(deltas, Mapping):
            raise BudgetExceededError("reserve deltas must be a mapping")
        for key, delta in deltas.items():
            if key not in self.reserved or not _is_strict_int(delta) or delta < 0:
                raise BudgetExceededError(f"invalid reserve delta for {key!r}: {delta!r}")
            nxt = delta if key in ("vram_bytes", "wall_clock_seconds") else int(self.reserved[key]) + delta
            self._cap_check(key, nxt)
        for key, delta in deltas.items():
            if key in ("vram_bytes", "wall_clock_seconds"):
                self.reserved[key] = max(int(self.reserved[key]), delta)
            else:
                self.reserved[key] = int(self.reserved[key]) + delta

    def record_attempt(self, key: str, delta: int = 1) -> None:
        if key not in self.attempted or not _is_strict_int(delta) or delta < 0:
            raise BudgetExceededError(f"invalid attempt key/delta: {key!r}, {delta!r}")
        nxt = self.attempted[key] + delta
        self._cap_check(key, nxt)
        self.attempted[key] = nxt

    def record_complete(self, deltas: Mapping[str, int]) -> None:
        for key, delta in deltas.items():
            if key not in self.completed or not _is_strict_int(delta) or delta < 0:
                raise BudgetExceededError(f"invalid complete delta for {key!r}: {delta!r}")
            nxt = delta if key in ("vram_bytes", "wall_clock_seconds") else int(self.completed[key]) + delta
            self._cap_check(key, nxt)
        for key, delta in deltas.items():
            if key in ("vram_bytes", "wall_clock_seconds"):
                self.completed[key] = max(int(self.completed[key]), delta)
            else:
                self.completed[key] = int(self.completed[key]) + delta

    def record_failure(self, key: str, delta: int = 1) -> None:
        if key not in self.failed or not _is_strict_int(delta) or delta < 0:
            raise BudgetExceededError(f"invalid failure key/delta: {key!r}, {delta!r}")
        self.failed[key] += delta

    def record_byte_flow(
        self,
        *,
        read_bytes: int = 0,
        decode_rgb_bytes: int = 0,
        cache_write_bytes: int = 0,
        reused_cache_bytes: int = 0,
        live_rgb_bytes: int = 0,
    ) -> None:
        self.byte_flows["cumulative_read_bytes"] += int(read_bytes)
        self.byte_flows["cumulative_decode_rgb_bytes"] += int(decode_rgb_bytes)
        self.byte_flows["cumulative_cache_write_bytes"] += int(cache_write_bytes)
        self.byte_flows["vp0_reused_cache_bytes"] += int(reused_cache_bytes)
        self.byte_flows["peak_live_rgb_buffer_bytes"] = max(self.byte_flows["peak_live_rgb_buffer_bytes"], int(live_rgb_bytes))

    def record_vram_measurement(self, *, allocated_bytes: int, reserved_bytes: int, process_vram_bytes: int = 0) -> None:
        self.measured_vram["peak_vram_allocated_bytes"] = max(self.measured_vram["peak_vram_allocated_bytes"], int(allocated_bytes))
        self.measured_vram["peak_vram_reserved_bytes"] = max(self.measured_vram["peak_vram_reserved_bytes"], int(reserved_bytes))
        self.measured_vram["peak_process_vram_bytes"] = max(self.measured_vram["peak_process_vram_bytes"], int(process_vram_bytes))
        eff_vram = max(
            self.measured_vram["peak_vram_allocated_bytes"],
            self.measured_vram["peak_vram_reserved_bytes"],
            self.measured_vram["peak_process_vram_bytes"],
        )
        if eff_vram <= 0:
            raise BudgetExceededError("measured VRAM cannot be zero in active execution")
        self._cap_check("vram_bytes", eff_vram)
        self.completed["vram_bytes"] = eff_vram
        self.reserved["vram_bytes"] = eff_vram

    def reconcile_with_hooks(self, observed_hooks: Mapping[str, int]) -> dict[str, Any]:
        self.elapsed_wall_seconds()
        checks = {
            "vision_forward_calls": observed_hooks.get("vision_forward_calls", -1),
            "prior_internal_zero_image_encoder_calls": observed_hooks.get("prior_internal_zero_image_encoder_calls", -1),
            "caption_text_encoder_calls": observed_hooks.get("caption_text_encoder_samples", -1),
            "prior_internal_text_encoder_calls": observed_hooks.get("prior_internal_text_encoder_samples", -1),
            "prior_scheduler_steps": observed_hooks.get("prior_scheduler_steps", -1),
            "prior_transformer_calls": observed_hooks.get("prior_transformer_calls", -1),
            "prior_single_sample_denoiser_evals": observed_hooks.get("prior_single_sample_denoiser_evals", -1),
        }
        mismatches: list[str] = []
        for k, hook_val in checks.items():
            comp_val = int(self.completed[k])
            self._cap_check(k, hook_val)
            if comp_val != int(hook_val):
                mismatches.append(f"{k}: ledger={comp_val} != hook={hook_val}")
        if int(self.completed["total_text_encoder_calls"]) != (
            int(self.completed["caption_text_encoder_calls"]) + int(self.completed["prior_internal_text_encoder_calls"])
        ):
            mismatches.append("total_text_encoder_calls sum invariant mismatch")
        if int(self.completed["vram_bytes"]) <= 0:
            mismatches.append("vram_bytes must be > 0")
        if float(self.completed["wall_clock_seconds"]) <= 0.0:
            mismatches.append("wall_clock_seconds must be > 0")
        if mismatches:
            raise BudgetExceededError(f"HOOK_RECONCILIATION_FAILED: {'; '.join(mismatches)}")
        return {"reconciled": True, "hook_snapshot": dict(observed_hooks)}

    def snapshot(self) -> dict[str, Any]:
        self.elapsed_wall_seconds()
        return {
            "counters": dict(self.completed),
            "reserved": dict(self.reserved),
            "attempted": dict(self.attempted),
            "completed": dict(self.completed),
            "failed": dict(self.failed),
            "byte_flows": dict(self.byte_flows),
            "measured_vram": dict(self.measured_vram),
        }


def validate_complete_telemetry_v1(cfg: Mapping[str, Any], telemetry: Any) -> dict[str, Any]:
    if not isinstance(telemetry, Mapping):
        raise BudgetExceededError("telemetry must be a mapping")
    missing = [k for k in REQUIRED_TELEMETRY_KEYS if k not in telemetry]
    if missing:
        raise BudgetExceededError(f"MISSING_REQUIRED_TELEMETRY_KEYS: {missing}")
    ceilings = cfg["primary_and_repeat_budget"]["cumulative_ceilings"]
    errors: list[str] = []
    for key in REQUIRED_TELEMETRY_KEYS:
        val = telemetry[key]
        cap = float(ceilings[USAGE_TO_CAP_KEY[key]])
        ok_type = _is_strict_num(val) if key == "wall_clock_seconds" else _is_strict_int(val)
        if not ok_type or float(val) < 0 or float(val) > cap:
            errors.append(f"{key}={val!r} violates ceiling {cap}")
    if int(telemetry["vram_bytes"]) <= 0:
        errors.append("vram_bytes must be > 0")
    if float(telemetry["wall_clock_seconds"]) <= 0.0:
        errors.append("wall_clock_seconds must be > 0")
    if int(telemetry["caption_text_encoder_calls"]) + int(telemetry["prior_internal_text_encoder_calls"]) != int(telemetry["total_text_encoder_calls"]):
        errors.append("text_encoder call sum invariant violated")
    if errors:
        raise BudgetExceededError("; ".join(errors))
    return {"ok": True, "counters": dict(telemetry)}


class ThermalHeartbeatReader:
    def __init__(self, heartbeat_path: Path, cfg: Mapping[str, Any]):
        self.heartbeat_path = heartbeat_path
        self.policy = cfg["thermal_and_vram_policy"]
        self.last_seq = -1

    def read_fresh(self, *, phase: str, require_advance: bool = True, now_ns: int | None = None) -> dict[str, Any]:
        if not self.heartbeat_path.exists():
            raise ThermalGateError(f"missing external supervisor heartbeat: {self.heartbeat_path}")
        hb = json.loads(self.heartbeat_path.read_text(encoding="utf-8"))
        for req in ("sample_seq", "timestamp_ns", "gpu_temp_c", "hbm_temp_c", "free_vram_mib"):
            if req not in hb:
                raise ThermalGateError(f"heartbeat missing {req!r}")
        seq = hb["sample_seq"]
        if not _is_strict_int(seq):
            raise ThermalGateError(f"non-integer heartbeat sample_seq: {seq!r}")
        if require_advance and seq <= self.last_seq:
            raise ThermalGateError(f"STALE_OR_REUSED_THERMAL_SAMPLE: seq={seq} <= last_seq={self.last_seq}")
        if not require_advance and seq < self.last_seq:
            raise ThermalGateError(f"REGRESSED_THERMAL_SAMPLE: seq={seq} < last_seq={self.last_seq}")
        ts_ns = hb["timestamp_ns"]
        if not _is_strict_int(ts_ns):
            raise ThermalGateError("invalid heartbeat timestamp_ns")
        ref_ns = time.time_ns() if now_ns is None else now_ns
        gap_sec = (ref_ns - ts_ns) / 1e9
        if gap_sec < -2.0 or gap_sec > float(self.policy["max_observation_gap_sec"]):
            raise ThermalGateError(f"THERMAL_OBSERVATION_GAP_EXCEEDED: {gap_sec:.3f}s")

        gpu_t = float(hb["gpu_temp_c"])
        hbm_t = float(hb["hbm_temp_c"])
        free_mib = int(hb["free_vram_mib"])
        own_vram_mib = int(hb.get("own_process_vram_mib", 0))
        if not (math.isfinite(gpu_t) and math.isfinite(hbm_t)):
            raise ThermalGateError("non-finite temperature in heartbeat")

        if phase == "start" and not (gpu_t < float(self.policy["gpu_temp_start_max_c"])):
            raise ThermalGateError(f"START_TEMP_GATE_FAILED: gpu={gpu_t}C >= {self.policy['gpu_temp_start_max_c']}C")
        if gpu_t >= float(self.policy["gpu_temp_abort_c"]) or hbm_t >= float(self.policy["hbm_temp_abort_c"]):
            raise ThermalGateError(f"THERMAL_ABORT_THRESHOLD_REACHED: gpu={gpu_t}C hbm={hbm_t}C")
        if free_mib < int(self.policy["shared_gpu_owner_headroom_mib"]):
            raise ThermalGateError(f"INSUFFICIENT_FREE_VRAM_HEADROOM: {free_mib} MiB")
        if own_vram_mib > int(self.policy["task_vram_ceiling_mib"]):
            raise ThermalGateError(f"OWN_PROCESS_VRAM_CEILING_EXCEEDED: {own_vram_mib} MiB")

        self.last_seq = seq
        return {
            "sample_seq": seq,
            "gpu_temp_c": gpu_t,
            "hbm_temp_c": hbm_t,
            "free_vram_mib": free_mib,
            "own_process_vram_mib": own_vram_mib,
            "gap_sec": round(gap_sec, 4),
        }


def build_composite_key(parts: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(parts))


def _asset_pins_digest(asset_att: Mapping[str, Any], relpaths: tuple[str, ...]) -> dict[str, str]:
    vf = asset_att["verified_files"]
    return {rel: str(vf[rel]["sha256"]) for rel in relpaths}


def build_visual_cache_key_v2(
    *,
    cfg: Mapping[str, Any],
    sample_id: str,
    video_sha256: str,
    pts_sha256: str,
    asset_attestation: Mapping[str, Any],
    runtime_versions: Mapping[str, str],
) -> str:
    return build_composite_key(
        {
            "lane": "visual",
            "profile": COMPAT_PROFILE_ID,
            "sample_id": sample_id,
            "video_sha256": video_sha256,
            "pts_sha256": pts_sha256,
            "time_base": str(cfg["cohort_and_admission"]["clips"][sample_id]["time_base"]),
            "preprocessing_profile": str(cfg["tokenizer_and_prior_contract"]["preprocessing_profile"]),
            "vision_batch_size": int(cfg["primary_and_repeat_budget"]["primary"]["vision_batch_size"]),
            "visual_assets": _asset_pins_digest(
                asset_attestation,
                ("image_processor/preprocessor_config.json", "image_encoder/config.json", "image_encoder/model.safetensors"),
            ),
            "runtime_versions": {k: str(runtime_versions.get(k, "unknown")) for k in ("torch", "transformers", "pillow")},
        }
    )


def build_text_cache_key_v2(
    *,
    cfg: Mapping[str, Any],
    sample_id: str,
    text_sha256: str,
    asset_attestation: Mapping[str, Any],
    runtime_versions: Mapping[str, str],
) -> str:
    return build_composite_key(
        {
            "lane": "text",
            "profile": COMPAT_PROFILE_ID,
            "sample_id": sample_id,
            "text_sha256": text_sha256,
            "effective_eos_pooling_behavior": EFFECTIVE_EOS_BEHAVIOR,
            "persist_text_artifacts": cfg["tokenizer_and_prior_contract"]["persist_text_artifacts"],
            "text_assets": _asset_pins_digest(
                asset_attestation,
                (
                    "tokenizer/tokenizer_config.json",
                    "tokenizer/special_tokens_map.json",
                    "tokenizer/vocab.json",
                    "tokenizer/merges.txt",
                    "text_encoder/config.json",
                    "text_encoder/model.safetensors",
                ),
            ),
            "runtime_versions": {k: str(runtime_versions.get(k, "unknown")) for k in ("torch", "transformers", "tokenizers")},
        }
    )


def build_prior_cache_key_v2(
    *,
    cfg: Mapping[str, Any],
    sample_id: str,
    text_sha256: str,
    asset_attestation: Mapping[str, Any],
    runtime_versions: Mapping[str, str],
) -> str:
    tok = cfg["tokenizer_and_prior_contract"]
    return build_composite_key(
        {
            "lane": "prior",
            "profile": COMPAT_PROFILE_ID,
            "sample_id": sample_id,
            "text_sha256": text_sha256,
            "effective_eos_pooling_behavior": EFFECTIVE_EOS_BEHAVIOR,
            "guidance_scale": float(tok["guidance_scale"]),
            "negative_prompt": tok["negative_prompt"],
            "num_inference_steps": int(tok["num_inference_steps"]),
            "prior_seed": int(tok["prior_seed"]),
            "generator_device": str(tok["generator_device"]),
            "generator_dtype": str(tok["generator_dtype"]),
            "prior_assets": _asset_pins_digest(
                asset_attestation,
                (
                    "tokenizer/tokenizer_config.json",
                    "tokenizer/special_tokens_map.json",
                    "tokenizer/vocab.json",
                    "tokenizer/merges.txt",
                    "text_encoder/config.json",
                    "text_encoder/model.safetensors",
                    "prior/config.json",
                    "prior/diffusion_pytorch_model.safetensors",
                    "scheduler/scheduler_config.json",
                ),
            ),
            "runtime_versions": {
                k: str(runtime_versions.get(k, "unknown")) for k in ("torch", "diffusers", "transformers", "tokenizers")
            },
        }
    )


class DisjointCacheStoreV1:
    """Immutable sha256-indexed store reusing verified VP0 namespace and enforcing fail-closed readback."""

    def __init__(self, cache_root: Path):
        self.cache_root = cache_root
        self.namespace_dir = cache_root / CACHE_NAMESPACE
        self.quarantine_dir = self.namespace_dir / "quarantine"
        self.lock_path = self.namespace_dir / ".cache_writer.lock"
        self._lock_fh: Any = None

    def acquire_exclusive_lock(self) -> None:
        self.namespace_dir.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            if exc.errno in (errno.EAGAIN, errno.EACCES):
                raise CacheCustodyError(f"CONCURRENT_CACHE_WRITER_LOCK_HELD: {self.lock_path}") from exc
            raise
        self._lock_fh = fh

    def release_exclusive_lock(self) -> None:
        if self._lock_fh is not None:
            try:
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock_fh.close()
                self._lock_fh = None

    def quarantine_orphan_tmps(self) -> list[str]:
        moved: list[str] = []
        if not self.namespace_dir.exists():
            return moved
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        for p in self.namespace_dir.rglob("*.tmp*"):
            if p.is_file() and self.quarantine_dir not in p.parents:
                dst = self.quarantine_dir / f"{p.name}.{int(time.time())}"
                shutil.move(str(p), str(dst))
                moved.append(str(dst))
        return moved

    def _flat_paths(self, lane: str, key: str) -> tuple[Path, Path]:
        lane_dir = self.namespace_dir / "lanes" / lane
        return lane_dir / f"{key}.npy", lane_dir / f"{key}.meta.json"

    def _text_dir(self, key: str) -> Path:
        return self.namespace_dir / "lanes" / "text" / key

    def verify_existing_flat(
        self,
        lane: str,
        key: str,
        *,
        expected_shape: tuple[int, ...],
        expected_dtype: str,
        quarantine_partial: bool = True,
    ) -> dict[str, Any] | None:
        npy_path, meta_path = self._flat_paths(lane, key)
        if not npy_path.exists() and not meta_path.exists():
            return None
        if npy_path.exists() != meta_path.exists():
            if not quarantine_partial:
                raise CacheCustodyError(f"MISSING_PARTIAL_CACHE_FILE for {lane}/{key}")
            self.quarantine_dir.mkdir(parents=True, exist_ok=True)
            for p in (npy_path, meta_path):
                if p.exists():
                    shutil.move(str(p), str(self.quarantine_dir / f"{p.name}.partial.{int(time.time())}"))
            return None
        meta_bytes = meta_path.read_bytes()
        meta = json.loads(meta_bytes.decode("utf-8"))
        npy_bytes = npy_path.read_bytes()
        dec = decode_and_verify_npy_bytes(npy_bytes, expected_shape=expected_shape, expected_dtype=expected_dtype)
        if meta.get("payload_sha256") != dec["sha256"] or int(meta.get("payload_byte_size", -1)) != dec["byte_size"]:
            raise CacheCustodyError(f"CACHE_META_PAYLOAD_MISMATCH for {lane}/{key}")
        dec["meta"] = meta
        dec["npy_path"] = str(npy_path)
        dec["meta_path"] = str(meta_path)
        dec["disk_bytes"] = len(npy_bytes) + len(meta_bytes)
        return dec

    def publish_flat_immutable(
        self,
        lane: str,
        key: str,
        *,
        npy_blob: bytes,
        meta: Mapping[str, Any],
        expected_shape: tuple[int, ...],
        expected_dtype: str,
    ) -> dict[str, Any]:
        dec = decode_and_verify_npy_bytes(npy_blob, expected_shape=expected_shape, expected_dtype=expected_dtype)
        npy_path, meta_path = self._flat_paths(lane, key)
        if npy_path.exists() or meta_path.exists():
            raise CacheCustodyError(f"silent overwrite refused for existing cache key {lane}/{key}")
        meta_out = dict(meta)
        meta_out.update(
            {
                "lane": lane,
                "key": key,
                "shape": list(dec["shape"]),
                "dtype": dec["dtype"],
                "payload_sha256": dec["sha256"],
                "payload_byte_size": dec["byte_size"],
                "written_at_epoch": time.time(),
            }
        )
        meta_bytes = (json.dumps(meta_out, indent=2, sort_keys=True) + "\n").encode("utf-8")
        atomic_write_bytes(npy_path, npy_blob)
        atomic_write_bytes(meta_path, meta_bytes)
        meta_out["total_written_bytes"] = len(npy_blob) + len(meta_bytes)
        return meta_out

    def verify_existing_text_bundle(self, key: str, *, quarantine_partial: bool = True) -> dict[str, Any] | None:
        tdir = self._text_dir(key)
        req_names = ("pooled.npy", "hidden.npy", "attention_mask.npy", "input_ids.npy", "meta.json")
        exists = {n: (tdir / n).exists() for n in req_names}
        if not any(exists.values()):
            return None
        if not all(exists.values()):
            if not quarantine_partial:
                raise CacheCustodyError(f"INCOMPLETE_TEXT_BUNDLE for {key}")
            if tdir.exists():
                self.quarantine_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(tdir), str(self.quarantine_dir / f"text.{key}.partial.{int(time.time())}"))
            return None
        meta_bytes = (tdir / "meta.json").read_bytes()
        meta = json.loads(meta_bytes.decode("utf-8"))
        specs = {
            "pooled.npy": ((1, 1280), "<f2"),
            "hidden.npy": ((77, 1280), "<f2"),
            "attention_mask.npy": ((1, 77), "<i8"),
            "input_ids.npy": ((1, 77), "<i8"),
        }
        decoded: dict[str, Any] = {}
        disk_bytes = len(meta_bytes)
        for fname, (shp, dt) in specs.items():
            fbytes = (tdir / fname).read_bytes()
            disk_bytes += len(fbytes)
            dec = decode_and_verify_npy_bytes(fbytes, expected_shape=shp, expected_dtype=dt)
            pin = meta.get("files", {}).get(fname, {})
            if pin.get("sha256") != dec["sha256"] or int(pin.get("byte_size", -1)) != dec["byte_size"]:
                raise CacheCustodyError(f"CACHE_TEXT_BUNDLE_MISMATCH for {key}/{fname}")
            decoded[fname] = dec
        mask_vals = decoded["attention_mask.npy"]["values"]
        ids_vals = decoded["input_ids.npy"]["values"]
        raw_len = int(meta["raw_token_count"])
        if mask_vals != ([1] * raw_len + [0] * (CLIP_MAX_TOKENS - raw_len)):
            raise CacheCustodyError(f"cached attention_mask invalid for EOS invariance in {key}")
        if ids_vals[raw_len - 1] != CLIP_EOS_TOKEN_ID:
            raise CacheCustodyError(f"cached input_ids EOS misaligned in {key}")
        return {"meta": meta, "files": decoded, "dir": str(tdir), "disk_bytes": disk_bytes}

    def publish_text_bundle_immutable(
        self,
        key: str,
        *,
        pooled_blob: bytes,
        hidden_blob: bytes,
        mask_blob: bytes,
        ids_blob: bytes,
        meta: Mapping[str, Any],
    ) -> dict[str, Any]:
        tdir = self._text_dir(key)
        if tdir.exists():
            raise CacheCustodyError(f"silent overwrite refused for existing text bundle {key}")
        blobs = {
            "pooled.npy": (pooled_blob, (1, 1280), "<f2"),
            "hidden.npy": (hidden_blob, (77, 1280), "<f2"),
            "attention_mask.npy": (mask_blob, (1, 77), "<i8"),
            "input_ids.npy": (ids_blob, (1, 77), "<i8"),
        }
        file_pins: dict[str, Any] = {}
        total_bytes = 0
        for fname, (blob, shp, dt) in blobs.items():
            dec = decode_and_verify_npy_bytes(blob, expected_shape=shp, expected_dtype=dt)
            file_pins[fname] = {"shape": list(shp), "dtype": dt, "sha256": dec["sha256"], "byte_size": dec["byte_size"]}
            atomic_write_bytes(tdir / fname, blob)
            total_bytes += len(blob)

        meta_out = dict(meta)
        meta_out.update({"lane": "text", "key": key, "files": file_pins, "written_at_epoch": time.time()})
        meta_bytes = (json.dumps(meta_out, indent=2, sort_keys=True) + "\n").encode("utf-8")
        atomic_write_bytes(tdir / "meta.json", meta_bytes)
        meta_out["total_written_bytes"] = total_bytes + len(meta_bytes)
        return meta_out


def probe_and_stream_decode_rgb24_v1(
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
    """Decode video stream with canonical VSC PTS check and deterministic pipe closure (0 ResourceWarnings)."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,time_base,avg_frame_rate:packet=pts",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=ffprobe_timeout_sec,
        check=True,
    )
    info = json.loads(probe.stdout)
    streams = info.get("streams", [])
    packets = info.get("packets", [])
    if not streams:
        raise VP1RuntimeError("ffprobe returned no video stream")
    st = streams[0]
    if (int(st["width"]), int(st["height"]), str(st["time_base"]), str(st["avg_frame_rate"])) != (
        expected_width,
        expected_height,
        expected_time_base,
        expected_avg_frame_rate,
    ):
        raise VP1RuntimeError(f"stream contract mismatch: {st}")
    packet_pts = [int(p["pts"]) for p in packets]
    if sorted(packet_pts) != expected_pts_list:
        raise VP1RuntimeError(f"sorted packet PTS mismatch: len={len(packet_pts)}")

    frame_bytes = expected_width * expected_height * 3
    batch_bytes_target = batch_size * frame_bytes
    if batch_bytes_target > max_live_rgb_buffer_bytes:
        raise BudgetExceededError(
            f"single batch RGB buffer {batch_bytes_target} > max_live_rgb_buffer_bytes {max_live_rgb_buffer_bytes}"
        )

    proc = subprocess.Popen(
        [
            "ffmpeg",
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
            "-vsync",
            "0",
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
        raise VP1RuntimeError(f"ffmpeg failed rc={rc}: {stderr_text[-400:]}")

    ordered = re.findall(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:", stderr_text)
    parsed = [(int(n), int(p)) for n, p in ordered]
    if parsed != list(enumerate(expected_pts_list)):
        raise VP1RuntimeError(f"decoded showinfo presentation order/PTS mismatch: count={len(parsed)}")
    decoded_pts_sha = sha256_bytes(canonical_json_bytes([p for _, p in parsed]))
    if decoded_pts_sha != expected_pts_sha256:
        raise VP1RuntimeError(f"decoded pts_sha256 mismatch: {decoded_pts_sha} != {expected_pts_sha256}")

    return {
        "frame_count": expected_frames,
        "width": expected_width,
        "height": expected_height,
        "time_base": expected_time_base,
        "packet_reordered": packet_pts != expected_pts_list,
        "pts_sha256": decoded_pts_sha,
        "rgb24_bytes_len": total_rgb_bytes,
    }


def _resolve_cuda_uuid(torch_mod: Any, device: str) -> str:
    idx = 0
    if ":" in str(device):
        idx = int(str(device).split(":", 1)[1])
    props = torch_mod.cuda.get_device_properties(idx)
    raw_uuid = getattr(props, "uuid", None)
    if raw_uuid is None:
        return ""
    s = str(raw_uuid)
    return s if s.lower().startswith("gpu-") else f"GPU-{s}"


def build_real_k22_runtime_adapters_v1(
    *,
    assets_dir: Path,
    cfg: Mapping[str, Any],
    device: str = "cuda:0",
    ledger: ActualResourceAccountingLedger | None = None,
) -> dict[str, Any]:
    asset_att = verify_local_model_assets_v1(assets_dir, cfg)

    import diffusers
    from diffusers import KandinskyV22PriorPipeline, PriorTransformer, UnCLIPScheduler
    import huggingface_hub
    import PIL
    from PIL import Image
    import safetensors
    import tokenizers
    import torch
    import transformers
    from transformers import CLIPImageProcessorPil, CLIPTextModelWithProjection, CLIPTokenizer, CLIPVisionModelWithProjection

    tok_cfg = cfg["tokenizer_and_prior_contract"]
    if str(device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise VP1RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        dev_uuid = _resolve_cuda_uuid(torch, device)
        exp_uuid = str(cfg["execution_policy"]["target_gpu_uuid"])
        if dev_uuid and normalize_gpu_uuid(dev_uuid) != normalize_gpu_uuid(exp_uuid):
            raise VP1RuntimeError(f"CUDA device UUID mismatch: {dev_uuid} != {exp_uuid}")
        torch.cuda.reset_peak_memory_stats()

    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    tokenizer = CLIPTokenizer.from_pretrained(str(assets_dir / "tokenizer"), local_files_only=True)
    image_processor = CLIPImageProcessorPil.from_pretrained(str(assets_dir / "image_processor"), local_files_only=True)
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        str(assets_dir / "image_encoder"), local_files_only=True, low_cpu_mem_usage=False, torch_dtype=dtype
    ).to(device).eval()
    text_encoder = CLIPTextModelWithProjection.from_pretrained(
        str(assets_dir / "text_encoder"), local_files_only=True, low_cpu_mem_usage=False, torch_dtype=dtype
    ).to(device).eval()
    prior = PriorTransformer.from_pretrained(
        str(assets_dir / "prior"), local_files_only=True, low_cpu_mem_usage=False, torch_dtype=dtype
    ).to(device).eval()
    scheduler = UnCLIPScheduler.from_pretrained(str(assets_dir / "scheduler"), local_files_only=True)

    if type(prior).__name__ != "PriorTransformer" or "UNet" in type(prior).__name__:
        raise VP1RuntimeError(f"forbidden Prior class: {type(prior).__name__}")
    if type(scheduler).__name__ != "UnCLIPScheduler":
        raise VP1RuntimeError(f"unexpected scheduler class: {type(scheduler).__name__}")

    for mod in (image_encoder, text_encoder, prior):
        for p in mod.parameters():
            p.requires_grad_(False)

    prior_pipe = KandinskyV22PriorPipeline(
        prior=prior,
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        scheduler=scheduler,
        image_processor=image_processor,
    )
    prior_pipe.set_progress_bar_config(disable=True)

    observed_hooks = {
        "vision_forward_calls": 0,
        "vision_frames_encoded": 0,
        "prior_internal_zero_image_encoder_calls": 0,
        "prior_internal_zero_image_frames": 0,
        "caption_text_encoder_forwards": 0,
        "caption_text_encoder_samples": 0,
        "prior_internal_text_encoder_forwards": 0,
        "prior_internal_text_encoder_samples": 0,
        "prior_scheduler_steps": 0,
        "prior_transformer_calls": 0,
        "prior_single_sample_denoiser_evals": 0,
    }
    active_lane: dict[str, str | None] = {"text_lane": None, "vision_lane": None}

    orig_ie_fwd = image_encoder.forward
    orig_te_fwd = text_encoder.forward
    orig_pr_fwd = prior.forward
    orig_sch_step = scheduler.step

    def _wrapped_ie_forward(*args: Any, **kwargs: Any) -> Any:
        px = kwargs.get("pixel_values", args[0] if args else None)
        bsz = int(px.shape[0]) if px is not None and hasattr(px, "shape") else 0
        vlane = active_lane["vision_lane"]
        if vlane == "vision":
            observed_hooks["vision_forward_calls"] += 1
            observed_hooks["vision_frames_encoded"] += bsz
        elif vlane == "prior":
            observed_hooks["prior_internal_zero_image_encoder_calls"] += 1
            observed_hooks["prior_internal_zero_image_frames"] += bsz
        else:
            raise VP1RuntimeError(f"UNEXPECTED_OUT_OF_LANE_IMAGE_ENCODER_CALL: vision_lane={vlane!r}")
        out = orig_ie_fwd(*args, **kwargs)
        if tuple(out.image_embeds.shape[-1:]) != (1280,):
            raise VP1RuntimeError(f"unexpected image_embeds shape: {out.image_embeds.shape}")
        return out

    def _wrapped_te_forward(*args: Any, **kwargs: Any) -> Any:
        inp = kwargs.get("input_ids", args[0] if args else None)
        bsz = int(inp.shape[0]) if inp is not None and hasattr(inp, "shape") else 1
        lane = active_lane["text_lane"]
        if lane == "caption":
            observed_hooks["caption_text_encoder_forwards"] += 1
            observed_hooks["caption_text_encoder_samples"] += bsz
        elif lane == "prior":
            observed_hooks["prior_internal_text_encoder_forwards"] += 1
            observed_hooks["prior_internal_text_encoder_samples"] += bsz
        out = orig_te_fwd(*args, **kwargs)
        if tuple(out.text_embeds.shape[-1:]) != (1280,) or tuple(out.last_hidden_state.shape[-2:]) != (77, 1280):
            raise TokenizerGateError(f"unexpected text_encoder shapes: {out.text_embeds.shape} / {out.last_hidden_state.shape}")
        return out

    def _wrapped_pr_forward(*args: Any, **kwargs: Any) -> Any:
        hs = kwargs.get("hidden_states", args[0] if args else None)
        bsz = int(hs.shape[0]) if hs is not None and hasattr(hs, "shape") else 1
        observed_hooks["prior_transformer_calls"] += 1
        observed_hooks["prior_single_sample_denoiser_evals"] += bsz
        return orig_pr_fwd(*args, **kwargs)

    def _wrapped_sch_step(*args: Any, **kwargs: Any) -> Any:
        observed_hooks["prior_scheduler_steps"] += 1
        return orig_sch_step(*args, **kwargs)

    image_encoder.forward = _wrapped_ie_forward  # type: ignore[method-assign]
    text_encoder.forward = _wrapped_te_forward  # type: ignore[method-assign]
    prior.forward = _wrapped_pr_forward  # type: ignore[method-assign]
    scheduler.step = _wrapped_sch_step  # type: ignore[method-assign]

    def _sample_cuda_vram() -> tuple[int, int]:
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
            return int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())
        return 0, 0

    def _vision_encode_rgb_batch(raw_rgb24: bytes, batch_size: int, w: int, h: int) -> list[float]:
        stride = w * h * 3
        frames = [Image.frombytes("RGB", (w, h), raw_rgb24[i * stride : (i + 1) * stride]) for i in range(batch_size)]
        inputs = image_processor(images=frames, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
        active_lane["vision_lane"] = "vision"
        try:
            with torch.inference_mode():
                out = image_encoder(pixel_values=pixel_values)
        finally:
            active_lane["vision_lane"] = None
        return [float(x) for x in out.image_embeds.detach().float().cpu().reshape(-1).tolist()]

    def _text_encode_caption(tok_res: Mapping[str, Any]) -> dict[str, Any]:
        input_ids = torch.tensor([tok_res["padded_input_ids"]], dtype=torch.long, device=device)
        attn_mask = torch.tensor([tok_res["attention_mask"]], dtype=torch.long, device=device)
        active_lane["text_lane"] = "caption"
        try:
            with torch.inference_mode():
                out = text_encoder(input_ids=input_ids, attention_mask=attn_mask)
        finally:
            active_lane["text_lane"] = None
        return {
            "pooled": [float(x) for x in out.text_embeds.detach().float().cpu().reshape(-1).tolist()],
            "hidden": [float(x) for x in out.last_hidden_state.detach().float().cpu().reshape(-1).tolist()],
            "attention_mask": [int(x) for x in tok_res["attention_mask"]],
            "input_ids": [int(x) for x in tok_res["padded_input_ids"]],
        }

    def _prior_generate(_sid: str, caption: str) -> list[float]:
        gen = torch.Generator(device=str(tok_cfg["generator_device"])).manual_seed(int(tok_cfg["prior_seed"]))
        active_lane["text_lane"] = "prior"
        active_lane["vision_lane"] = "prior"
        try:
            with torch.inference_mode():
                out = prior_pipe(
                    prompt=caption,
                    negative_prompt=tok_cfg["negative_prompt"],
                    num_inference_steps=int(tok_cfg["num_inference_steps"]),
                    guidance_scale=float(tok_cfg["guidance_scale"]),
                    generator=gen,
                    output_type="pt",
                )
        finally:
            active_lane["text_lane"] = None
            active_lane["vision_lane"] = None
        return [float(x) for x in out.image_embeds.detach().float().cpu().reshape(-1).tolist()]

    return {
        "assets_attestation": asset_att,
        "tokenizer": tokenizer,
        "image_processor": image_processor,
        "runtime_versions": {
            "torch": str(torch.__version__),
            "diffusers": str(diffusers.__version__),
            "transformers": str(transformers.__version__),
            "tokenizers": str(tokenizers.__version__),
            "huggingface_hub": str(huggingface_hub.__version__),
            "safetensors": str(safetensors.__version__),
            "pillow": str(PIL.__version__),
        },
        "cuda_device_uuid": _resolve_cuda_uuid(torch, device) if str(device).startswith("cuda") else "cpu",
        "prior_metadata": {
            "architecture_class": type(prior).__name__,
            "scheduler_class": type(scheduler).__name__,
            "decoder_enabled": False,
        },
        "observed_hooks": observed_hooks,
        "vision_encode_rgb_batch": _vision_encode_rgb_batch,
        "text_encode_caption": _text_encode_caption,
        "prior_generate": _prior_generate,
        "sample_cuda_vram": _sample_cuda_vram,
        "ledger_ref": ledger,
    }


def run_vp1_guarded_v1(
    *,
    cfg: Mapping[str, Any],
    manifest: Mapping[str, Any],
    expected_file_paths: Mapping[str, Path],
    assets_dir: Path,
    stage1_receipt_path: Path,
    stage2_receipt_path: Path,
    vp0_stage3_receipt_path: Path,
    roster_csv_path: Path,
    allowlist_json_path: Path,
    video_paths: Mapping[str, Path],
    prospective_text_paths: Mapping[str, Path] | None,
    cache_root: Path,
    ledger_path: Path,
    heartbeat_path: Path,
    staged_root: Path | None = None,
    l1_receipt: Mapping[str, Any] | None = None,
    l1_signature_verified: bool = False,
    device: str = "cuda:0",
    execution_mode: str = "REAL_LOCAL_PINNED_ASSETS",
    runtime_adapters: Mapping[str, Any] | None = None,
    _test_token: object | None = None,
) -> dict[str, Any]:
    """Execute bounded VP1 (5 verified VP0 reuse + 35 new TRAIN wave=1 clips + s3p_0050 repeat)."""
    cfg_check = validate_vp1_runtime_config_v1(cfg)
    if not cfg_check["ok"]:
        raise ConfigValidationError(f"invalid VP1 config: {cfg_check['errors']}")

    if execution_mode == "REAL_LOCAL_PINNED_ASSETS":
        if runtime_adapters is not None or _test_token is not None:
            raise VP1RuntimeError("REAL_LOCAL_PINNED_ASSETS forbids synthetic adapters or _test_token")
    elif execution_mode == "SYNTHETIC_INTEGRATION_TEST":
        if _test_token is not _SYNTHETIC_TEST_TOKEN or not runtime_adapters:
            raise VP1RuntimeError("SYNTHETIC_INTEGRATION_TEST requires internal _test_token and runtime_adapters")
    else:
        raise VP1RuntimeError(f"unknown execution_mode: {execution_mode!r}")

    asset_att = verify_local_model_assets_v1(assets_dir, cfg)
    man_ver = verify_stage_execution_manifest_v1(
        manifest,
        cfg=cfg,
        expected_stage="stage3_vp1",
        expected_file_paths=expected_file_paths,
        asset_attestation=asset_att,
        stage1_receipt_path=stage1_receipt_path,
        stage2_receipt_path=stage2_receipt_path,
        vp0_stage3_receipt_path=vp0_stage3_receipt_path,
    )

    broker = SignedAdmissionBrokerV1(
        cfg=cfg,
        roster_csv_path=roster_csv_path,
        allowlist_json_path=allowlist_json_path,
        manifest_verification=man_ver,
        staged_root=staged_root,
        l1_receipt=l1_receipt,
        l1_signature_verified=l1_signature_verified,
    )

    hb_reader = ThermalHeartbeatReader(heartbeat_path, cfg)
    hb_start = hb_reader.read_fresh(phase="start")

    nonce_ledger = OneShotNonceLedger(ledger_path, stage="stage3_vp1")
    nonce_ledger.reserve(man_ver["nonce"], manifest_sha256=man_ver["manifest_sha256"])

    cache = DisjointCacheStoreV1(cache_root)
    cache.acquire_exclusive_lock()
    ledger = ActualResourceAccountingLedger(cfg)
    quarantined = cache.quarantine_orphan_tmps()

    dec_bounds = cfg["decode_and_cache_bounds"]
    max_live_rgb = int(dec_bounds["max_live_rgb_buffer_bytes"])
    ffprobe_to = float(dec_bounds["ffprobe_timeout_sec"])
    ffmpeg_to = float(dec_bounds["ffmpeg_timeout_sec"])
    allow_redecode_hit = bool(dec_bounds["allow_repeat_redecode_on_cache_hit"])

    adapters = (
        build_real_k22_runtime_adapters_v1(assets_dir=assets_dir, cfg=cfg, device=device, ledger=ledger)
        if execution_mode == "REAL_LOCAL_PINNED_ASSETS"
        else dict(runtime_adapters)  # type: ignore[arg-type]
    )

    clip_results: dict[str, dict[str, Any]] = {}
    retained_repeat_batch_rgb: dict[str, tuple[bytes, int, int]] = {}
    retained_repeat_tok: dict[str, dict[str, Any]] = {}
    text_prior_stopped_reason: str | None = None
    repeat_report: dict[str, Any] = {}
    sample_clip_meta: dict[str, dict[str, Any]] = {}
    vp0_reused_sids: list[str] = []
    new_processed_sids: list[str] = []

    try:
        tok_gate = VerifiedLocalTokenizerGate(
            tokenizer=adapters["tokenizer"],
            asset_attestation=asset_att,
            execution_mode=execution_mode,
            _test_token=_test_token,
        )
        prior_meta = adapters.get("prior_metadata", {})
        if prior_meta.get("architecture_class") != "PriorTransformer" or prior_meta.get("scheduler_class") != "UnCLIPScheduler":
            raise VP1RuntimeError("Prior pipeline must use PriorTransformer and UnCLIPScheduler")
        if prior_meta.get("decoder_enabled", False) is not False:
            raise VP1RuntimeError("image decoder must be disabled in VP1")

        rt_versions = adapters["runtime_versions"]
        vision_fn = adapters["vision_encode_rgb_batch"]
        text_fn = adapters["text_encode_caption"]
        prior_fn = adapters["prior_generate"]
        stream_decode_fn = adapters.get("stream_decode_clip")
        batch_size = int(cfg["primary_and_repeat_budget"]["primary"]["vision_batch_size"])
        rep_sid = str(cfg["primary_and_repeat_budget"]["fixed_repeat"]["repeat_sample_id"])
        rep_batch_idx = int(cfg["primary_and_repeat_budget"]["fixed_repeat"]["repeat_vision_batch_index"])
        expected_pts = list(range(0, 65536, 512))
        vp0_receipt_clips = man_ver["vp0_stage3_receipt"].get("clip_artifacts", {})

        for sid in cfg["cohort_and_admission"]["sample_ids"]:
            hb_cur = hb_reader.read_fresh(phase="step", require_advance=False)
            admitted = broker.admit_and_read_clip_bytes(
                sample_id=sid,
                video_path=video_paths[sid],
                prospective_text_path=prospective_text_paths.get(sid) if prospective_text_paths else None,
            )
            ledger.record_byte_flow(read_bytes=admitted["actual_video_bytes"] + admitted["actual_text_bytes"])
            cfg_clip = cfg["cohort_and_admission"]["clips"][sid]

            vis_key = build_visual_cache_key_v2(
                cfg=cfg,
                sample_id=sid,
                video_sha256=admitted["actual_video_sha256"],
                pts_sha256=admitted["pts_sha256"],
                asset_attestation=asset_att,
                runtime_versions=rt_versions,
            )

            if admitted["vp0_pre_cached"]:
                if not admitted["text_authorized"] or not admitted["actual_text_sha256"]:
                    raise CacheCustodyError(f"VP0_REUSE_REQUIRES_AUTHORIZED_TEXT_HASH for {sid}")
                text_key = build_text_cache_key_v2(
                    cfg=cfg,
                    sample_id=sid,
                    text_sha256=str(admitted["actual_text_sha256"]),
                    asset_attestation=asset_att,
                    runtime_versions=rt_versions,
                )
                prior_key = build_prior_cache_key_v2(
                    cfg=cfg,
                    sample_id=sid,
                    text_sha256=str(admitted["actual_text_sha256"]),
                    asset_attestation=asset_att,
                    runtime_versions=rt_versions,
                )
                vp0_pin = vp0_receipt_clips.get(sid)
                if not isinstance(vp0_pin, Mapping):
                    raise CacheCustodyError(f"VP0_RECEIPT_MISSING_CLIP: {sid}")
                if (
                    vp0_pin.get("visual_key") != vis_key
                    or vp0_pin.get("text_key") != text_key
                    or vp0_pin.get("prior_key") != prior_key
                ):
                    raise CacheCustodyError(f"VP0_REUSE_KEY_DRIFT for {sid}")

                existing_vis = cache.verify_existing_flat(
                    "visual", vis_key, expected_shape=(128, 1280), expected_dtype="<f2", quarantine_partial=False
                )
                existing_txt = cache.verify_existing_text_bundle(text_key, quarantine_partial=False)
                existing_pr = cache.verify_existing_flat(
                    "prior", prior_key, expected_shape=(1, 1280), expected_dtype="<f2", quarantine_partial=False
                )
                if existing_vis is None or existing_txt is None or existing_pr is None:
                    raise CacheCustodyError(f"VP0_REUSE_CACHE_MISSING_OR_INVALID for {sid}")
                if (
                    existing_vis["meta"].get("sample_id") != sid
                    or existing_txt["meta"].get("sample_id") != sid
                    or existing_pr["meta"].get("sample_id") != sid
                ):
                    raise CacheCustodyError(f"VP0_REUSE_SAMPLE_ID_META_MISMATCH for {sid}")

                reused_bytes = int(existing_vis["disk_bytes"]) + int(existing_txt["disk_bytes"]) + int(existing_pr["disk_bytes"])
                ledger.reserve({"total_cache_bytes": reused_bytes})
                ledger.record_complete({"total_cache_bytes": reused_bytes})
                ledger.record_byte_flow(reused_cache_bytes=reused_bytes)

                vp0_reused_sids.append(sid)
                sample_clip_meta[sid] = {
                    "sample_id": sid,
                    "group_id": admitted["group_id"],
                    "role": admitted["role"],
                    "vp0_reused": True,
                    "visual_key": vis_key,
                    "visual_npy_path": existing_vis["npy_path"],
                    "text_key": text_key,
                    "text_bundle_dir": existing_txt["dir"],
                    "prior_key": prior_key,
                    "prior_npy_path": existing_pr["npy_path"],
                    "raw_token_count": int(existing_txt["meta"]["raw_token_count"]),
                    "true_eos_index": int(existing_txt["meta"]["true_eos_index"]),
                    "pts_sha256": admitted["pts_sha256"],
                    "cache_disk_bytes": reused_bytes,
                }
                clip_results[sid] = {
                    "group_id": admitted["group_id"],
                    "role": admitted["role"],
                    "vp0_reused": True,
                    "visual_cache_hit": True,
                    "text_prior_status": "REUSED_VERIFIED_VP0",
                    "visual_key": vis_key,
                    "text_key": text_key,
                    "prior_key": prior_key,
                }
                continue

            # New uncached VP1 clip (35 clips across grp_010..grp_070).
            existing_vis = cache.verify_existing_flat("visual", vis_key, expected_shape=(128, 1280), expected_dtype="<f2")
            if existing_vis is not None:
                vis_cache_hit = True
                vis_npy_path = existing_vis["npy_path"]
                vis_disk_b = 0
            else:
                ledger.reserve(
                    {
                        "video_file_decodes": 1,
                        "unique_frames": 128,
                        "decoded_source_member_bytes": int(admitted["actual_video_bytes"]),
                    }
                )
                ledger.record_attempt("video_file_decodes", 1)
                vis_vals: list[float] = []
                live_retained_b = sum(len(v[0]) for v in retained_repeat_batch_rgb.values())

                def _on_batch(b_idx: int, batch_rgb: bytes, w: int, h: int) -> None:
                    nonlocal live_retained_b
                    cur_live = live_retained_b + len(batch_rgb)
                    if cur_live > max_live_rgb:
                        raise BudgetExceededError(f"live RGB buffer {cur_live} > limit {max_live_rgb}")
                    ledger.record_byte_flow(decode_rgb_bytes=len(batch_rgb), live_rgb_bytes=cur_live)
                    if sid == rep_sid and b_idx == rep_batch_idx:
                        retained_repeat_batch_rgb[sid] = (batch_rgb, w, h)
                        live_retained_b = len(batch_rgb)
                    ledger.reserve({"vision_forward_calls": 1})
                    ledger.record_attempt("vision_forward_calls", 1)
                    b_out = [float(x) for x in vision_fn(batch_rgb, batch_size, w, h)]
                    ledger.record_complete({"vision_forward_calls": 1})
                    vis_vals.extend(b_out)

                try:
                    if stream_decode_fn is not None:
                        dec_info = stream_decode_fn(admitted, cfg_clip, batch_size, _on_batch)
                    else:
                        dec_info = probe_and_stream_decode_rgb24_v1(
                            video_path=admitted["safe_video_path"],
                            expected_frames=128,
                            expected_width=1024,
                            expected_height=1024,
                            expected_time_base=str(cfg_clip["time_base"]),
                            expected_avg_frame_rate="24/1",
                            expected_pts_list=expected_pts,
                            expected_pts_sha256=str(cfg_clip["pts_sha256"]),
                            batch_size=batch_size,
                            max_live_rgb_buffer_bytes=max_live_rgb,
                            ffprobe_timeout_sec=ffprobe_to,
                            ffmpeg_timeout_sec=ffmpeg_to,
                            on_batch=_on_batch,
                        )
                except Exception:
                    ledger.record_failure("video_file_decodes", 1)
                    raise

                ledger.record_complete(
                    {
                        "video_file_decodes": 1,
                        "unique_frames": 128,
                        "decoded_source_member_bytes": int(admitted["actual_video_bytes"]),
                    }
                )
                npy_blob = encode_npy_array(vis_vals, shape=(128, 1280), dtype="<f2")
                ledger.reserve({"total_cache_bytes": len(npy_blob)})
                pub_v = cache.publish_flat_immutable(
                    "visual",
                    vis_key,
                    npy_blob=npy_blob,
                    meta={
                        "sample_id": sid,
                        "group_id": admitted["group_id"],
                        "role": admitted["role"],
                        "time_base": cfg_clip["time_base"],
                        "pts_sha256": dec_info["pts_sha256"],
                        "preprocessing_profile": cfg["tokenizer_and_prior_contract"]["preprocessing_profile"],
                        "derived_historical_sampling_indices": [0, 4, 8, 12],
                    },
                    expected_shape=(128, 1280),
                    expected_dtype="<f2",
                )
                ledger.record_complete({"total_cache_bytes": pub_v["total_written_bytes"]})
                ledger.record_byte_flow(cache_write_bytes=pub_v["total_written_bytes"])
                verified_vis = cache.verify_existing_flat("visual", vis_key, expected_shape=(128, 1280), expected_dtype="<f2")
                if verified_vis is None:
                    raise CacheCustodyError(f"post-write disk verification failed for visual/{vis_key}")
                vis_npy_path = verified_vis["npy_path"]
                vis_disk_b = int(verified_vis["disk_bytes"])
                vis_cache_hit = False

            alloc_b, res_b = adapters["sample_cuda_vram"]()
            ledger.record_vram_measurement(
                allocated_bytes=alloc_b,
                reserved_bytes=res_b,
                process_vram_bytes=int(hb_cur["own_process_vram_mib"]) * 1024 * 1024,
            )

            text_prior_status = "SKIPPED_TEXT_NOT_AUTHORIZED"
            text_key: str | None = None
            prior_key: str | None = None
            text_bundle_dir: str | None = None
            prior_npy_path: str | None = None
            raw_tok_count: int | None = None
            eos_idx: int | None = None
            txt_disk_b = 0
            pr_disk_b = 0

            if admitted["text_authorized"] and text_prior_stopped_reason is None:
                try:
                    tok_res = tok_gate.validate_for_both_lanes(admitted["actual_text"])
                    raw_tok_count = int(tok_res["raw_token_count"])
                    eos_idx = int(tok_res["true_eos_index"])
                    if sid == rep_sid:
                        retained_repeat_tok[sid] = tok_res

                    text_key = build_text_cache_key_v2(
                        cfg=cfg,
                        sample_id=sid,
                        text_sha256=str(admitted["actual_text_sha256"]),
                        asset_attestation=asset_att,
                        runtime_versions=rt_versions,
                    )
                    existing_txt = cache.verify_existing_text_bundle(text_key)
                    if existing_txt is None:
                        ledger.reserve({"caption_text_encoder_calls": 1, "total_text_encoder_calls": 1})
                        ledger.record_attempt("caption_text_encoder_calls", 1)
                        t_out = text_fn(tok_res)
                        pooled = [float(x) for x in t_out["pooled"]]
                        hidden = [float(x) for x in t_out["hidden"]]
                        mask = [int(x) for x in t_out["attention_mask"]]
                        ids = [int(x) for x in t_out["input_ids"]]
                        if len(pooled) != 1280 or len(hidden) != 77 * 1280:
                            raise TokenizerGateError(f"unexpected text output sizes: {len(pooled)} / {len(hidden)}")
                        if mask != tok_res["attention_mask"] or ids != tok_res["padded_input_ids"]:
                            raise TokenizerGateError("encoded mask/input_ids diverge from validated tokenizer gate")

                        p_blob = encode_npy_array(pooled, shape=(1, 1280), dtype="<f2")
                        h_blob = encode_npy_array(hidden, shape=(77, 1280), dtype="<f2")
                        m_blob = encode_npy_array(mask, shape=(1, 77), dtype="<i8")
                        i_blob = encode_npy_array(ids, shape=(1, 77), dtype="<i8")
                        sum_b = len(p_blob) + len(h_blob) + len(m_blob) + len(i_blob)
                        ledger.reserve({"total_cache_bytes": sum_b})
                        pub_t = cache.publish_text_bundle_immutable(
                            text_key,
                            pooled_blob=p_blob,
                            hidden_blob=h_blob,
                            mask_blob=m_blob,
                            ids_blob=i_blob,
                            meta={
                                "sample_id": sid,
                                "group_id": admitted["group_id"],
                                "role": admitted["role"],
                                "raw_token_count": raw_tok_count,
                                "true_eos_index": eos_idx,
                                "argmax_eos_index": tok_res["argmax_eos_index"],
                                "effective_eos_pooling_behavior": EFFECTIVE_EOS_BEHAVIOR,
                                "tokenizer_execution_status": tok_res["tokenizer_execution_status"],
                            },
                        )
                        ledger.record_complete(
                            {
                                "caption_text_encoder_calls": 1,
                                "total_text_encoder_calls": 1,
                                "total_cache_bytes": pub_t["total_written_bytes"],
                            }
                        )
                        ledger.record_byte_flow(cache_write_bytes=pub_t["total_written_bytes"])
                        existing_txt = cache.verify_existing_text_bundle(text_key)
                        if existing_txt is None:
                            raise CacheCustodyError(f"post-write verification failed for text/{text_key}")
                        txt_disk_b = int(existing_txt["disk_bytes"])
                    text_bundle_dir = existing_txt["dir"]

                    prior_key = build_prior_cache_key_v2(
                        cfg=cfg,
                        sample_id=sid,
                        text_sha256=str(admitted["actual_text_sha256"]),
                        asset_attestation=asset_att,
                        runtime_versions=rt_versions,
                    )
                    existing_pr = cache.verify_existing_flat("prior", prior_key, expected_shape=(1, 1280), expected_dtype="<f2")
                    if existing_pr is None:
                        ledger.reserve(
                            {
                                "prior_internal_zero_image_encoder_calls": 1,
                                "prior_internal_text_encoder_calls": 2,
                                "total_text_encoder_calls": 2,
                                "prior_scheduler_steps": 30,
                                "prior_transformer_calls": 30,
                                "prior_single_sample_denoiser_evals": 60,
                            }
                        )
                        ledger.record_attempt("prior_internal_zero_image_encoder_calls", 1)
                        ledger.record_attempt("prior_internal_text_encoder_calls", 2)
                        ledger.record_attempt("prior_transformer_calls", 30)
                        pr_emb = [float(x) for x in prior_fn(sid, admitted["actual_text"])]
                        if len(pr_emb) != 1280:
                            raise VP1RuntimeError(f"prior output dim {len(pr_emb)} != 1280")
                        pr_blob = encode_npy_array(pr_emb, shape=(1, 1280), dtype="<f2")
                        ledger.reserve({"total_cache_bytes": len(pr_blob)})
                        pub_p = cache.publish_flat_immutable(
                            "prior",
                            prior_key,
                            npy_blob=pr_blob,
                            meta={
                                "sample_id": sid,
                                "group_id": admitted["group_id"],
                                "role": admitted["role"],
                                "prior_class": "PriorTransformer",
                                "guidance_scale": 4.0,
                                "steps": 30,
                                "prior_seed": int(cfg["tokenizer_and_prior_contract"]["prior_seed"]),
                                "generator_device": str(cfg["tokenizer_and_prior_contract"]["generator_device"]),
                            },
                            expected_shape=(1, 1280),
                            expected_dtype="<f2",
                        )
                        ledger.record_complete(
                            {
                                "prior_internal_zero_image_encoder_calls": 1,
                                "prior_internal_text_encoder_calls": 2,
                                "total_text_encoder_calls": 2,
                                "prior_scheduler_steps": 30,
                                "prior_transformer_calls": 30,
                                "prior_single_sample_denoiser_evals": 60,
                                "total_cache_bytes": pub_p["total_written_bytes"],
                            }
                        )
                        ledger.record_byte_flow(cache_write_bytes=pub_p["total_written_bytes"])
                        existing_pr = cache.verify_existing_flat("prior", prior_key, expected_shape=(1, 1280), expected_dtype="<f2")
                        if existing_pr is None:
                            raise CacheCustodyError(f"post-write verification failed for prior/{prior_key}")
                        pr_disk_b = int(existing_pr["disk_bytes"])
                    prior_npy_path = existing_pr["npy_path"]
                    text_prior_status = "COMPLETED"
                except (TokenizerGateError, AdmissionDeniedError) as exc:
                    text_prior_stopped_reason = str(exc)
                    text_prior_status = f"STOPPED_VISUAL_ONLY_PARTIAL: {exc}"
            elif text_prior_stopped_reason is not None:
                text_prior_status = f"STOPPED_PROPAGATED: {text_prior_stopped_reason}"

            if not vis_cache_hit or text_prior_status == "COMPLETED":
                hb_reader.read_fresh(phase="step", require_advance=False)

            new_processed_sids.append(sid)
            sample_clip_meta[sid] = {
                "sample_id": sid,
                "group_id": admitted["group_id"],
                "role": admitted["role"],
                "vp0_reused": False,
                "visual_key": vis_key,
                "visual_npy_path": vis_npy_path,
                "text_key": text_key,
                "text_bundle_dir": text_bundle_dir,
                "prior_key": prior_key,
                "prior_npy_path": prior_npy_path,
                "raw_token_count": raw_tok_count,
                "true_eos_index": eos_idx,
                "pts_sha256": admitted["pts_sha256"],
                "cache_disk_bytes": vis_disk_b + txt_disk_b + pr_disk_b,
            }
            clip_results[sid] = {
                "group_id": admitted["group_id"],
                "role": admitted["role"],
                "vp0_reused": False,
                "visual_cache_hit": vis_cache_hit,
                "text_prior_status": text_prior_status,
                "visual_key": vis_key,
                "text_key": text_key,
                "prior_key": prior_key,
            }

        # Binding Fixed Repeat Verification on `s3p_0050` batch 0 (0 extra decodes).
        if rep_sid not in retained_repeat_batch_rgb:
            if not allow_redecode_hit:
                raise VP1RuntimeError("REPEAT_BASELINE_PIXELS_UNAVAILABLE_ON_CACHE_HIT")

        hb_reader.read_fresh(phase="step", require_advance=False)
        rep_rgb, rep_w, rep_h = retained_repeat_batch_rgb[rep_sid]
        ledger.reserve({"vision_forward_calls": 1})
        ledger.record_attempt("vision_forward_calls", 1)
        rep_vis_fp32 = [float(x) for x in vision_fn(rep_rgb, batch_size, rep_w, rep_h)]
        ledger.record_complete({"vision_forward_calls": 1})
        retained_repeat_batch_rgb.clear()

        rep_vis_key = sample_clip_meta[rep_sid]["visual_key"]
        disk_vis = cache.verify_existing_flat("visual", rep_vis_key, expected_shape=(128, 1280), expected_dtype="<f2")
        if disk_vis is None:
            raise CacheCustodyError("repeat visual disk readback failed")
        baseline_vis_b0 = disk_vis["values"][: batch_size * 1280]
        tol = cfg["primary_and_repeat_budget"]["repeat_tolerances"]
        min_den = float(tol["min_norm_denominator"])

        repeat_report["visual_fp16_serialized_vs_fp16_repeat"] = compute_per_row_repeat_metrics(
            baseline_vis_b0,
            cast_float16_values(rep_vis_fp32),
            rows=batch_size,
            cols=1280,
            min_norm_denominator=min_den,
            max_abs_limit=float(tol["fp16_serialized_vs_fp16_repeat"]["max_abs"]),
            min_cosine_limit=float(tol["fp16_serialized_vs_fp16_repeat"]["min_cosine"]),
        )
        repeat_report["visual_fp16_serialized_vs_fp32_compute"] = compute_per_row_repeat_metrics(
            baseline_vis_b0,
            rep_vis_fp32,
            rows=batch_size,
            cols=1280,
            min_norm_denominator=min_den,
            max_abs_limit=float(tol["fp16_serialized_vs_fp32_compute"]["max_abs"]),
            min_cosine_limit=float(tol["fp16_serialized_vs_fp32_compute"]["min_cosine"]),
        )

        if text_prior_stopped_reason is None and sample_clip_meta[rep_sid]["text_key"] is not None:
            rep_tok = retained_repeat_tok[rep_sid]
            rep_adm = broker.admit_and_read_clip_bytes(
                sample_id=rep_sid,
                video_path=video_paths[rep_sid],
                prospective_text_path=prospective_text_paths[rep_sid] if prospective_text_paths else None,
            )
            ledger.reserve(
                {
                    "prior_internal_zero_image_encoder_calls": 1,
                    "caption_text_encoder_calls": 1,
                    "prior_internal_text_encoder_calls": 2,
                    "total_text_encoder_calls": 3,
                    "prior_scheduler_steps": 30,
                    "prior_transformer_calls": 30,
                    "prior_single_sample_denoiser_evals": 60,
                }
            )
            ledger.record_attempt("prior_internal_zero_image_encoder_calls", 1)
            ledger.record_attempt("caption_text_encoder_calls", 1)
            ledger.record_attempt("prior_internal_text_encoder_calls", 2)
            ledger.record_attempt("prior_transformer_calls", 30)
            rep_t_out = text_fn(rep_tok)
            rep_txt_pooled_fp32 = [float(x) for x in rep_t_out["pooled"]]
            rep_txt_hidden_fp32 = [float(x) for x in rep_t_out["hidden"]]
            rep_pr_fp32 = [float(x) for x in prior_fn(rep_sid, str(rep_adm["actual_text"]))]
            ledger.record_complete(
                {
                    "prior_internal_zero_image_encoder_calls": 1,
                    "caption_text_encoder_calls": 1,
                    "prior_internal_text_encoder_calls": 2,
                    "total_text_encoder_calls": 3,
                    "prior_scheduler_steps": 30,
                    "prior_transformer_calls": 30,
                    "prior_single_sample_denoiser_evals": 60,
                }
            )
            disk_txt = cache.verify_existing_text_bundle(sample_clip_meta[rep_sid]["text_key"])
            disk_pr = cache.verify_existing_flat(
                "prior", sample_clip_meta[rep_sid]["prior_key"], expected_shape=(1, 1280), expected_dtype="<f2"
            )
            if disk_txt is None or disk_pr is None:
                raise CacheCustodyError("repeat text/prior disk readback failed")

            base_pooled = disk_txt["files"]["pooled.npy"]["values"]
            base_hidden = disk_txt["files"]["hidden.npy"]["values"]
            base_prior = disk_pr["values"]

            repeat_report["text_pooled_fp16_serialized_vs_fp16_repeat"] = compute_repeat_metrics(
                base_pooled,
                cast_float16_values(rep_txt_pooled_fp32),
                min_norm_denominator=min_den,
                max_abs_limit=float(tol["fp16_serialized_vs_fp16_repeat"]["max_abs"]),
                min_cosine_limit=float(tol["fp16_serialized_vs_fp16_repeat"]["min_cosine"]),
            )
            repeat_report["text_pooled_fp16_serialized_vs_fp32_compute"] = compute_repeat_metrics(
                base_pooled,
                rep_txt_pooled_fp32,
                min_norm_denominator=min_den,
                max_abs_limit=float(tol["fp16_serialized_vs_fp32_compute"]["max_abs"]),
                min_cosine_limit=float(tol["fp16_serialized_vs_fp32_compute"]["min_cosine"]),
            )
            raw_len = int(rep_tok["raw_token_count"])
            repeat_report["text_hidden_active_fp16_vs_fp16_repeat"] = compute_per_row_repeat_metrics(
                base_hidden[: raw_len * 1280],
                cast_float16_values(rep_txt_hidden_fp32[: raw_len * 1280]),
                rows=raw_len,
                cols=1280,
                min_norm_denominator=min_den,
                max_abs_limit=float(tol["fp16_serialized_vs_fp16_repeat"]["max_abs"]),
                min_cosine_limit=float(tol["fp16_serialized_vs_fp16_repeat"]["min_cosine"]),
            )
            repeat_report["prior_fp16_same_seed_repeat"] = compute_repeat_metrics(
                base_prior,
                cast_float16_values(rep_pr_fp32),
                min_norm_denominator=min_den,
                max_abs_limit=float(tol["prior_fp16_same_seed_repeat"]["max_abs"]),
                min_cosine_limit=float(tol["prior_fp16_same_seed_repeat"]["min_cosine"]),
            )

        hb_end = hb_reader.read_fresh(phase="step", require_advance=False)
        alloc_b, res_b = adapters["sample_cuda_vram"]()
        ledger.record_vram_measurement(
            allocated_bytes=alloc_b,
            reserved_bytes=res_b,
            process_vram_bytes=int(hb_end["own_process_vram_mib"]) * 1024 * 1024,
        )

        reconcile = ledger.reconcile_with_hooks(adapters["observed_hooks"])
        snap = ledger.snapshot()
        validate_complete_telemetry_v1(cfg, snap["counters"])

        repeat_all_passed = all(bool(v.get("passed", False)) for v in repeat_report.values()) if repeat_report else False
        all_complete_text = all(
            v["text_prior_status"] in ("COMPLETED", "REUSED_VERIFIED_VP0") for v in clip_results.values()
        )

        vp0_reuse_summary = {
            "vp0_reused_clips": len(vp0_reused_sids),
            "vp0_reused_sample_ids": vp0_reused_sids,
            "vp0_reused_cache_bytes": snap["byte_flows"]["vp0_reused_cache_bytes"],
            "new_clips_processed": len(new_processed_sids),
            "new_cache_written_bytes": snap["byte_flows"]["cumulative_cache_write_bytes"],
            "total_cache_bytes_40": snap["counters"]["total_cache_bytes"],
            "vp0_stage3_receipt_sha256": man_ver["vp0_stage3_receipt_sha256"],
        }

        if not repeat_all_passed:
            final_status = "FAILED_REPEAT_VERIFICATION"
            nonce_ledger.finalize(man_ver["nonce"], status="ABORTED", reason=final_status)
            return {
                "ok": False,
                "vp1_run_status": final_status,
                "execution_mode": execution_mode,
                "tokenizer_execution_status": tok_gate.status_label,
                "l1_receipt_status": broker.l1_state["l1_receipt_status"],
                "quarantined_orphan_tmps": quarantined,
                "vp0_reuse_summary": vp0_reuse_summary,
                "clips": clip_results,
                "clip_artifacts": sample_clip_meta,
                "telemetry": snap,
                "reconciliation": reconcile,
                "repeat_all_passed": False,
                "repeat_sample_id": rep_sid,
                "repeat_verification": repeat_report,
            }

        final_status = "COMPLETE_VP1" if all_complete_text else "PARTIAL_VISUAL_ONLY_TEXT_LANE_STOPPED"
        nonce_ledger.finalize(man_ver["nonce"], status="COMPLETED", reason=final_status)
        return {
            "ok": True,
            "vp1_run_status": final_status,
            "stage": "stage3_vp1",
            "execution_mode": execution_mode,
            "manifest_sha256": man_ver["manifest_sha256"],
            "assets_manifest_sha256": asset_att["assets_manifest_sha256"],
            "tokenizer_execution_status": tok_gate.status_label,
            "effective_eos_pooling_behavior": EFFECTIVE_EOS_BEHAVIOR,
            "preprocessing_profile": cfg["tokenizer_and_prior_contract"]["preprocessing_profile"],
            "modern_profile_variations_recorded": cfg["tokenizer_and_prior_contract"]["modern_profile_variations_recorded"],
            "l1_receipt_status": broker.l1_state["l1_receipt_status"],
            "runtime_versions": rt_versions,
            "quarantined_orphan_tmps": quarantined,
            "vp0_reuse_summary": vp0_reuse_summary,
            "clips": clip_results,
            "clip_artifacts": sample_clip_meta,
            "telemetry": snap,
            "reconciliation": reconcile,
            "repeat_all_passed": True,
            "repeat_sample_id": rep_sid,
            "repeat_verification": repeat_report,
            "thermal_start": hb_start,
            "thermal_end": hb_end,
            "vp2_locked": True,
        }
    except Exception as exc:
        try:
            nonce_ledger.finalize(man_ver["nonce"], status="ABORTED", reason=f"{type(exc).__name__}: {exc}")
        except Exception:
            pass
        raise
    finally:
        cache.release_exclusive_lock()


def _default_cfg_path() -> Path:
    return Path(__file__).resolve().parent / "s3p_track_b_vp1_runtime_v1.template.json"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_pinned_paths(
    *,
    config_path: Path,
    supervisor_path: Path,
    roster_path: Path,
    allowlist_path: Path,
) -> dict[str, Path]:
    return {
        "config_json": config_path,
        "runtime_py": Path(__file__).resolve(),
        "supervisor_py": supervisor_path,
        "roster_csv": roster_path,
        "allowlist_json": allowlist_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S3P Track B VP1 Runtime v1 (T043)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("check-config", "describe-plan", "verify-manifest", "verify-cache-resume", "run-vp1", "run-vp2"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, default=_default_cfg_path())
        if name in ("verify-manifest", "run-vp1"):
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument(
                "--supervisor",
                type=Path,
                default=Path(__file__).resolve().parent / "stc_track_b_s3p_vp1_external_thermal_supervisor_v1.py",
            )
            p.add_argument("--roster", type=Path, required=True)
            p.add_argument("--allowlist", type=Path, required=True)
        if name == "verify-manifest":
            p.add_argument("--stage1-receipt", type=Path, default=None)
            p.add_argument("--stage2-receipt", type=Path, default=None)
            p.add_argument("--vp0-stage3-receipt", type=Path, default=None)
        if name == "run-vp1":
            p.add_argument("--assets-dir", type=Path, required=True)
            p.add_argument("--stage1-receipt", type=Path, required=True)
            p.add_argument("--stage2-receipt", type=Path, required=True)
            p.add_argument("--vp0-stage3-receipt", type=Path, required=True)
            p.add_argument("--staged-dir", type=Path, required=True)
            p.add_argument("--cache-root", type=Path, required=True)
            p.add_argument("--heartbeat", type=Path, required=True)
            p.add_argument("--ledger", type=Path, required=True)
            p.add_argument("--receipt-out", type=Path, required=True)
            p.add_argument("--device", type=str, default="cuda:0")
            p.add_argument("--with-prospective-text", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "run-vp2":
        print(json.dumps({"ok": False, "code": "VP2_HARD_LOCKED", "exit_code": 3}))
        return 3

    cfg = _load_json(args.config)
    chk = validate_vp1_runtime_config_v1(cfg)
    if args.cmd == "check-config":
        print(json.dumps({"ok": chk["ok"], "errors": chk["errors"], "schema_version": cfg.get("schema_version")}))
        return 0 if chk["ok"] else 2

    if not chk["ok"]:
        print(json.dumps({"ok": False, "code": "INVALID_CONFIG", "errors": chk["errors"], "exit_code": 2}))
        return 2

    if args.cmd == "describe-plan":
        print(
            json.dumps(
                {
                    "ok": True,
                    "gate_name": cfg["gate_name"],
                    "gate_status": cfg["gate_status"],
                    "policy_id": cfg["execution_policy"]["policy_id"],
                    "primary_host": cfg["execution_target"]["primary_host_alias"],
                    "cohort_id": cfg["cohort_and_admission"]["cohort_id"],
                    "groups": cfg["cohort_and_admission"]["groups"],
                    "vp0_reused_clips": len(cfg["cohort_and_admission"]["vp0_reused_sample_ids"]),
                    "new_clips": len(cfg["cohort_and_admission"]["new_sample_ids"]),
                    "primary_and_repeat_budget": cfg["primary_and_repeat_budget"],
                    "vp2_locked": cfg["cohort_and_admission"]["vp2_locked"],
                }
            )
        )
        return 0

    if args.cmd == "verify-cache-resume":
        sample_blob = encode_npy_array([[1, 1, 1] + [0] * 74], shape=(1, 77), dtype="<i8")
        dec = decode_and_verify_npy_bytes(sample_blob, expected_shape=(1, 77), expected_dtype="<i8")
        print(json.dumps({"ok": dec["count"] == 77, "sha256": dec["sha256"], "cache_namespace": CACHE_NAMESPACE}))
        return 0

    if args.cmd == "verify-manifest":
        try:
            man = _load_json(args.manifest)
            paths = _build_pinned_paths(
                config_path=args.config, supervisor_path=args.supervisor, roster_path=args.roster, allowlist_path=args.allowlist
            )
            res = verify_stage_execution_manifest_v1(
                man,
                cfg=cfg,
                expected_stage=str(man.get("stage", "")),
                expected_file_paths=paths,
                stage1_receipt_path=args.stage1_receipt,
                stage2_receipt_path=args.stage2_receipt,
                vp0_stage3_receipt_path=args.vp0_stage3_receipt,
            )
            print(json.dumps({"ok": True, "stage": res["stage"], "nonce": res["nonce"], "manifest_sha256": res["manifest_sha256"]}))
            return 0
        except Exception as exc:
            print(json.dumps({"ok": False, "code": "INVALID_MANIFEST", "error": str(exc), "exit_code": 2}))
            return 2

    if args.cmd == "run-vp1":
        try:
            man = _load_json(args.manifest)
            paths = _build_pinned_paths(
                config_path=args.config, supervisor_path=args.supervisor, roster_path=args.roster, allowlist_path=args.allowlist
            )
            sids = cfg["cohort_and_admission"]["sample_ids"]
            video_paths = {sid: args.staged_dir / "media" / f"{sid}.mp4" for sid in sids}
            text_paths = (
                {sid: args.staged_dir / "text" / f"{sid}.txt" for sid in sids}
                if args.with_prospective_text or bool(man.get("prospective_text_authorized"))
                else None
            )
            receipt = run_vp1_guarded_v1(
                cfg=cfg,
                manifest=man,
                expected_file_paths=paths,
                assets_dir=args.assets_dir,
                stage1_receipt_path=args.stage1_receipt,
                stage2_receipt_path=args.stage2_receipt,
                vp0_stage3_receipt_path=args.vp0_stage3_receipt,
                roster_csv_path=args.roster,
                allowlist_json_path=args.allowlist,
                video_paths=video_paths,
                prospective_text_paths=text_paths,
                cache_root=args.cache_root,
                ledger_path=args.ledger,
                heartbeat_path=args.heartbeat,
                staged_root=args.staged_dir,
                device=args.device,
                execution_mode="REAL_LOCAL_PINNED_ASSETS",
            )
            atomic_write_json(args.receipt_out, receipt)
            print(
                json.dumps(
                    {
                        "ok": bool(receipt.get("ok")),
                        "vp1_run_status": receipt.get("vp1_run_status"),
                        "repeat_all_passed": receipt.get("repeat_all_passed"),
                        "vp0_reuse_summary": receipt.get("vp0_reuse_summary"),
                        "receipt": str(args.receipt_out),
                    }
                )
            )
            return 0 if receipt.get("ok") else 4
        except Exception as exc:
            print(json.dumps({"ok": False, "stage": "stage3_vp1", "error": f"{type(exc).__name__}: {exc}", "exit_code": 2}))
            return 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
