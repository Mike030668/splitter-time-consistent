#!/usr/bin/env python3
"""STC-T053 V2 Final Exact Execution Core for Full Historical SplitterV3.

Pure-stdlib-importable at module load (no top-level torch/numpy/clearml import)
so offline `check-config` and `audit-metadata` execute cleanly under `python3 -S`.

Design & Binding DS Amendments (STC_T053_FINAL_EXACT_EXECUTION_RELEASE):
1. Freeze ONLY the primary matched two-arm V3c experiment:
   - Shared Stage 1 (`512` updates, `stage1_tf`) -> AdamW reset -> Branched Stage 2 (`3584` updates, `stage2_tf`)
   - Seeds: `(17, 42, 101)`, `d_model=256`, `batch_size=32`, `history_cap=16`, `FP32_STRICT_NO_AMP_NO_TF32`
   - `arm_a_sl1_local`: SmoothL1(`beta=0.05`)
   - `arm_b_sl1_dir_mag`: SmoothL1(`beta=0.05`) + Direction(`weight=0.25`) + Squared Log-Ratio Magnitude(`weight=0.10`)
   - Secondary compatibility profile (`secondary_compatibility_profile_00_41_01`), GeoFeedback training,
     and optional Stage 3 remain INACTIVE (`stage3_updates=0`).
2. Five-partition split custody on `500_1` (excluding `Reserve23` from training):
   - Legal training partition: `TRAIN364` (364 videos, `adb6ed55...`), `Reserve23` SEALED (23 videos),
     `DEV50` prospective eval (50 videos), `HELDOUT50` SEALED (50 videos), `EXCLUDED13` SEALED (13 videos).
3. Zero-perturbation component gradient telemetry (`autograd.grad` with `retain_graph=True`) +
   pre-clip norm & clipping frequency tracking (`clip_grad_norm=1.0`).
4. Preserves approved `T044 v2.2` hardware & thermal limits (`SERVER_GPU_THERMAL_PROFILE_V1`)
   with zero relaxation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, Literal, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_unified_trainer_core_v2_2 as t044  # noqa: E402

T053_V2_CORE_SCHEMA = "stage-a-t053-full-trainer-core-v2"
T053_V2_CONFIG_SCHEMA = "stage-a-t053-full-trainer-config-v2"
T053_V2_EXECUTION_MANIFEST_SCHEMA = "stage-a-t053-execution-manifest-v2"

PRECISION_POLICY = "FP32_STRICT_NO_AMP_NO_TF32"
APPROVED_THERMAL_PROFILE_ID = "SERVER_GPU_THERMAL_PROFILE_V1"
APPROVED_GPU_ADMISSION_PROFILE_ID = "SHARED_SERVER_GPU_MLOPS_V1"

# Canonical pinned artifact digests (immutable upstream & 500_1 contracts)
EXPECTED_T032_CORE_SHA256 = "85a5b45426ab2cd573d6d72ab1c46709f7b66d23a2add6d36b89b19efcbc2653"
EXPECTED_T044_CORE_SHA256 = "57f34e8c8ee527eb6852eff849fc66ff39666ae83aeff1438df60ac145cb78ba"
EXPECTED_SHARD_SHA256 = "6ee8f828e2d8fc0515baae788855a89d1f4950b324c541ec0f1f1bf66a47db0a"
EXPECTED_SAFETENSORS_HEADER_SHA256 = "df19ad7593d1de13ea02273c24738f19efb770f7b33b66161b1c042b282c4584"
EXPECTED_RAW_TRAIN400_IDS_SHA256 = "5ac9b4de284a9869ce8ca70255682580f7819270cd57d015c07d7d07dee9b551"
EXPECTED_TRAIN387_IDS_SHA256 = "3d7f4bb67c0a274f023ae71f682e422aad875e20d8f391645135affc8265f45f"
EXPECTED_TRAIN364_IDS_SHA256 = "adb6ed5508eb14ace8a5be40e929ddb1917103826d35686896e5129731860207"
EXPECTED_RESERVE23_IDS_SHA256 = "f1e0a971a2d35287d203b579b0b197befe3bbc5f462693782b7fa3c24f3d3d6e"
EXPECTED_RESERVE23_SORTED_IDS_SHA256 = "95c7d92808832e5249863eb1deca2fb6dad6fa99488bed7ab47b2555d78498e0"
EXPECTED_DEV50_IDS_SHA256 = "4d8469b048e01bbcbbddc92cd52dd973a95b11e17533996338408c6bed974d6e"
EXPECTED_HELDOUT50_IDS_SHA256 = "1cc1a759fc809e01532e9a023a80ac623b920b33b70d17236e7dba4e7ac3e33e"
EXPECTED_TRAIN_EXCLUSION_SHA256 = "1105b57e03bf345489cef7723e0e214496414ce6e535a55b8ed7c53897e71683"
EXPECTED_EXCLUDED13_IDS_SHA256 = "90a96049db5941607624bb3e98698c72275136ca07447fb60fb18165e848b811"
EXPECTED_REM215_MANIFEST_SHA256 = "76d5e751d78ff34f3c3b1e1c505de46d2c04010d482939dd9280f10e15be4e85"

# Approved T044 v2.2 thermal & hardware caps (MUST NOT be relaxed)
APPROVED_HARDWARE_THERMAL_LIMITS: dict[str, Any] = {
    "thermal_profile_id": APPROVED_THERMAL_PROFILE_ID,
    "gpu_admission_profile_id": APPROVED_GPU_ADMISSION_PROFILE_ID,
    "gpu_temp_start_max_c": 80,
    "gpu_temp_warning_c": 82,
    "gpu_temp_watchdog_max_c": 83,
    "gpu_mem_temp_watchdog_max_c": 85,
    "gpu_temp_policy_abort_c": 85,
    "min_free_vram_mib": 4096,
    "shared_gpu_vram_headroom_mib": 2560,
    "task_peak_vram_budget_mib": 1536,
    "checkpoint_storage_budget_mib": 1024,
    "wall_timeout_sec": 14400,
    "thermal_poll_interval_sec": 0.8,
    "max_observation_gap_sec": 3.0,
    "max_attempts": 2,
}

DEFAULT_EPS = 1e-6
DEFAULT_TARGET_ZERO_THRESHOLD = 1e-6
CANONICAL_SEEDS = (17, 42, 101)
CANONICAL_ARM_KEYS = ("arm_a_sl1_local", "arm_b_sl1_dir_mag")

_T032_CORE_CACHE: Any | None = None
_PLACEHOLDER_STRINGS = frozenset(
    {
        "",
        "TBD",
        "TODO",
        "NONE",
        "NULL",
        "REPLACE_WITH_OWNER_ONE_SHOT_NONCE",
        "PENDING_OWNER_SIGNOFF",
    }
)


class T053ConfigError(ValueError):
    """Raised when configuration, custody, hardware cap, or numerical invariants fail."""


class T053ExecutionAuthError(PermissionError):
    """Raised when execution manifest gate fails closed."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_t032_core() -> Any:
    """Dynamically load immutable T032 ladder core with exact SHA-256 check."""
    global _T032_CORE_CACHE
    if _T032_CORE_CACHE is not None:
        return _T032_CORE_CACHE
    path = SCRIPT_DIR / "stc_stage_a_t032_v3_ladder_core_v1.py"
    if not path.is_file():
        raise T053ConfigError(f"Missing pinned dependency: {path.name}")
    digest = sha256_file(path)
    if digest != EXPECTED_T032_CORE_SHA256:
        raise T053ConfigError(f"T032 core SHA mismatch: {digest} != {EXPECTED_T032_CORE_SHA256}")
    spec = importlib.util.spec_from_file_location("stc_stage_a_t032_v3_ladder_core_v1", str(path))
    if spec is None or spec.loader is None:
        raise T053ConfigError("Unable to create module spec for T032 core")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _T032_CORE_CACHE = mod
    return mod


def schedule_coords_5tuple_safe(n_frames: int, start_ord: int, target_ord: int) -> list[float]:
    """Compute finite 5-tuple transition coordinate with zero division guard."""
    if n_frames <= 1:
        return [0.0, 0.0, 0.0, 0.0, 1.0]
    denom = float(n_frames - 1)
    p0 = float(start_ord) / denom
    p1 = float(target_ord) / denom
    dp = p1 - p0
    k_val = float(target_ord - start_ord)
    k_norm = k_val / denom
    return [p0, p1, dp, k_val, k_norm]


def _sha256_sorted_ids_compact(ids: Sequence[str]) -> str:
    payload = json.dumps(sorted(str(x) for x in ids), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_raw_ids_compact(ids: Sequence[str]) -> str:
    payload = json.dumps([str(x) for x in ids], separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_safetensors_header_only(st_path: Path) -> tuple[int, str, dict[str, Any], int]:
    """Read ONLY the 8-byte header size + JSON header from a .safetensors shard (0 tensor payload bytes)."""
    with Path(st_path).open("rb") as fh:
        len_bytes = fh.read(8)
        if len(len_bytes) != 8:
            raise T053ConfigError(f"Truncated safetensors header length in {st_path.name}")
        header_len = int(struct.unpack("<Q", len_bytes)[0])
        if header_len <= 0 or header_len > 64 * 1024 * 1024:
            raise T053ConfigError(f"Unreasonable safetensors header length: {header_len}")
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise T053ConfigError(f"Truncated safetensors header JSON in {st_path.name}")
    header_sha = hashlib.sha256(header_bytes).hexdigest()
    header_obj = json.loads(header_bytes.decode("utf-8"))
    return header_len, header_sha, header_obj, 8 + header_len


def _read_lines_ids(path: Path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def _compute_canonical_shape_stats(header_obj: Mapping[str, Any], manifest_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    shapes_by_suffix: dict[str, set[tuple[int, ...]]] = {}
    dtypes_by_suffix: dict[str, set[str]] = {}
    for k, meta in header_obj.items():
        if k == "__metadata__":
            continue
        suffix = k.split(".", 1)[1] if "." in k else k
        shapes_by_suffix.setdefault(suffix, set()).add(tuple(int(x) for x in meta["shape"]))
        dtypes_by_suffix.setdefault(suffix, set()).add(str(meta["dtype"]))
    text_shapes = sorted(list(shapes_by_suffix.get("last_hidden_state", set())))
    unclip_shapes = sorted(list(shapes_by_suffix.get("unclip_embed", set())))
    text_emb_shapes = sorted(list(shapes_by_suffix.get("text_embed", set())))
    img_shapes = sorted(list(shapes_by_suffix.get("img", set())))
    n_seq_vals = sorted({int(s[1]) for s in text_shapes}) if text_shapes else []
    latent_dim_vals = sorted({int(s[-1]) for s in img_shapes}) if img_shapes else []
    text_dim_vals = sorted({int(s[-1]) for s in text_shapes}) if text_shapes else []
    n_frame_counts = [len(rec["ids_frames"]) for rec in manifest_records]
    return {
        "img_shape_samples": img_shapes[:4],
        "unclip_embed_shapes": unclip_shapes,
        "text_embed_shapes": text_emb_shapes,
        "last_hidden_state_shapes": text_shapes,
        "dtypes": {k: sorted(v) for k, v in sorted(dtypes_by_suffix.items())},
        "text_token_len_set": n_seq_vals,
        "latent_dim_set": latent_dim_vals,
        "text_dim_set": text_dim_vals,
        "video_frame_count_min": min(n_frame_counts) if n_frame_counts else 0,
        "video_frame_count_max": max(n_frame_counts) if n_frame_counts else 0,
    }


def _length_stats(ids: Sequence[str], frames_by_id: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    counts = [len(frames_by_id[str(vid)]) for vid in ids]
    if not counts:
        return {"count": 0, "frame_count_min": None, "frame_count_max": None, "frame_count_total": 0}
    return {
        "count": len(counts),
        "frame_count_min": min(counts),
        "frame_count_max": max(counts),
        "frame_count_total": int(sum(counts)),
    }


def audit_500_1_metadata_only_v2(
    *,
    adapter_dir: Path,
    splits_dir: Path,
    exclusion_manifest_path: Path,
    rem215_manifest_path: Path,
    verify_canonical_shas: bool = True,
) -> dict[str, Any]:
    """Read ONLY metadata/splits/safetensors-header for 500_1 and enforce 5-partition TRAIN364 custody.

    Reserve23 (23 videos), HELDOUT50 (50 videos), and EXCLUDED13 (13 videos) are verified sealed.
    Zero tensor payload bytes are read (`payload_bytes_read = 0`).
    """
    adapter_dir = Path(adapter_dir)
    splits_dir = Path(splits_dir)
    manifest_path = adapter_dir / "manifest.json"
    st_path = adapter_dir / "records.safetensors"
    train_txt = splits_dir / "train_ids.txt"
    dev_txt = splits_dir / "dev_ids.txt"
    heldout_txt = splits_dir / "final_heldout_ids.txt"
    for req in (manifest_path, st_path, train_txt, dev_txt, heldout_txt, exclusion_manifest_path, rem215_manifest_path):
        if not Path(req).is_file():
            raise T053ConfigError(f"Missing required metadata artifact: {req}")

    manifest_obj = t044.strict_json_loads(manifest_path.read_bytes())
    manifest_records = list(manifest_obj["records"])
    frames_by_id = {str(rec["id_movi"]): [int(x) for x in rec["ids_frames"]] for rec in manifest_records}
    id_to_record_key = {str(rec["id_movi"]): str(rec["key"]) for rec in manifest_records}

    header_len, header_sha, header_obj, header_bytes_total = _read_safetensors_header_only(st_path)
    shape_stats = _compute_canonical_shape_stats(header_obj, manifest_records)

    raw_train400 = _read_lines_ids(train_txt)
    dev50 = _read_lines_ids(dev_txt)
    heldout50 = _read_lines_ids(heldout_txt)
    excl_sha_file = sha256_file(Path(exclusion_manifest_path))
    excl_doc = t044.strict_json_loads(Path(exclusion_manifest_path).read_bytes())
    rem_manifest_sha = sha256_file(Path(rem215_manifest_path))
    rem_doc = t044.strict_json_loads(Path(rem215_manifest_path).read_bytes())

    excluded13 = sorted(str(x) for x in excl_doc["excluded_train_ids"])
    reserve23_raw = [str(x) for x in rem_doc.get("reserve_23_ids", [])]
    reserve23 = sorted(reserve23_raw)

    raw_train400_sha = _sha256_sorted_ids_compact(raw_train400)
    dev50_sha = _sha256_sorted_ids_compact(dev50)
    heldout50_sha = _sha256_sorted_ids_compact(heldout50)
    excl13_ids_sha = _sha256_sorted_ids_compact(excluded13)
    reserve23_raw_sha = _sha256_raw_ids_compact(reserve23_raw)
    reserve23_sorted_sha = _sha256_sorted_ids_compact(reserve23)

    train387 = sorted(v for v in raw_train400 if v not in set(excluded13))
    train387_sha = _sha256_sorted_ids_compact(train387)
    train364 = sorted(v for v in train387 if v not in set(reserve23))
    train364_sha = _sha256_sorted_ids_compact(train364)

    # Strict custody assertions on 5 disjoint partitions totaling 500 videos (when verify_canonical_shas)
    partitions = {
        "TRAIN364": set(train364),
        "RESERVE23": set(reserve23),
        "DEV50": set(dev50),
        "HELDOUT50": set(heldout50),
        "EXCLUDED13": set(excluded13),
    }
    if verify_canonical_shas:
        expected_counts = {
            "TRAIN364": 364,
            "RESERVE23": 23,
            "DEV50": 50,
            "HELDOUT50": 50,
            "EXCLUDED13": 13,
        }
        for name, sset in partitions.items():
            if len(sset) != expected_counts[name]:
                raise T053ConfigError(f"Partition {name} count mismatch: {len(sset)} != {expected_counts[name]}")
        union_500 = set().union(*partitions.values())
        if len(union_500) != 500 or union_500 != set(frames_by_id.keys()):
            raise T053ConfigError("Five partitions do not form an exact 500-video partition of 500_1 manifest")

    p_names = list(partitions.keys())
    for i in range(len(p_names)):
        for j in range(i + 1, len(p_names)):
            inter = partitions[p_names[i]] & partitions[p_names[j]]
            if inter:
                raise T053ConfigError(f"Partition overlap {p_names[i]} & {p_names[j]}: {sorted(inter)[:5]}")

    if verify_canonical_shas:
        if raw_train400_sha != EXPECTED_RAW_TRAIN400_IDS_SHA256:
            raise T053ConfigError(f"RAW_TRAIN400 SHA mismatch: {raw_train400_sha}")
        if train387_sha != EXPECTED_TRAIN387_IDS_SHA256:
            raise T053ConfigError(f"TRAIN387 SHA mismatch: {train387_sha}")
        if train364_sha != EXPECTED_TRAIN364_IDS_SHA256:
            raise T053ConfigError(f"TRAIN364 SHA mismatch: {train364_sha}")
        if reserve23_raw_sha != EXPECTED_RESERVE23_IDS_SHA256:
            raise T053ConfigError(f"RESERVE23 raw SHA mismatch: {reserve23_raw_sha}")
        if reserve23_sorted_sha != EXPECTED_RESERVE23_SORTED_IDS_SHA256:
            raise T053ConfigError(f"RESERVE23 sorted SHA mismatch: {reserve23_sorted_sha}")
        if dev50_sha != EXPECTED_DEV50_IDS_SHA256:
            raise T053ConfigError(f"DEV50 SHA mismatch: {dev50_sha}")
        if heldout50_sha != EXPECTED_HELDOUT50_IDS_SHA256:
            raise T053ConfigError(f"HELDOUT50 SHA mismatch: {heldout50_sha}")
        if excl_sha_file != EXPECTED_TRAIN_EXCLUSION_SHA256:
            raise T053ConfigError(f"EXCLUDED13 file SHA mismatch: {excl_sha_file}")
        if excl13_ids_sha != EXPECTED_EXCLUDED13_IDS_SHA256:
            raise T053ConfigError(f"EXCLUDED13 ids SHA mismatch: {excl13_ids_sha}")
        if rem_manifest_sha != EXPECTED_REM215_MANIFEST_SHA256:
            raise T053ConfigError(f"REM215 manifest SHA mismatch: {rem_manifest_sha}")
        if header_sha != EXPECTED_SAFETENSORS_HEADER_SHA256:
            raise T053ConfigError(f"Safetensors header SHA mismatch: {header_sha}")

    if shape_stats["latent_dim_set"] != [1280] or shape_stats["text_dim_set"] != [1280]:
        raise T053ConfigError(f"Unexpected FULL1280 dims in 500_1: {shape_stats}")

    shard_bytes = int(st_path.stat().st_size)
    sealed_ids = sorted(partitions["RESERVE23"] | partitions["HELDOUT50"] | partitions["EXCLUDED13"])

    return {
        "schema": T053_V2_CORE_SCHEMA,
        "audit_mode": "METADATA_AND_SAFETENSORS_HEADER_ONLY",
        "payload_bytes_read": 0,
        "header_bytes_read": int(header_bytes_total),
        "header_json_len": int(header_len),
        "safetensors_header_sha256": header_sha,
        "manifest_declared_shard": manifest_obj.get("shard"),
        "manifest_declared_shard_sha256": manifest_obj.get("shard_sha256"),
        "shard_size_bytes": shard_bytes,
        "shard_size_gib": round(shard_bytes / (1024**3), 4),
        "manifest_video_count": len(manifest_records),
        "raw_train400_count": len(raw_train400),
        "train387_count": len(train387),
        "train364_count": len(train364),
        "reserve23_count": len(reserve23),
        "dev50_count": len(dev50),
        "heldout50_count": len(heldout50),
        "excluded13_count": len(excluded13),
        "sealed_total_count": len(sealed_ids),
        "opened_legal_record_keys_max": len(train364) + len(dev50),
        "reserve23_sealed": True,
        "heldout50_sealed": True,
        "excluded13_sealed": True,
        "raw_train400_ids_sha256": raw_train400_sha,
        "train387_ids_sha256": train387_sha,
        "train364_ids_sha256": train364_sha,
        "reserve23_ids_raw_sha256": reserve23_raw_sha,
        "reserve23_ids_sorted_sha256": reserve23_sorted_sha,
        "dev50_ids_sha256": dev50_sha,
        "heldout50_ids_sha256": heldout50_sha,
        "excluded13_file_sha256": excl_sha_file,
        "excluded13_ids_sha256": excl13_ids_sha,
        "rem215_manifest_sha256": rem_manifest_sha,
        "partition_frame_stats": {
            "TRAIN364": _length_stats(train364, frames_by_id),
            "RESERVE23": _length_stats(reserve23, frames_by_id),
            "DEV50": _length_stats(dev50, frames_by_id),
            "HELDOUT50": _length_stats(heldout50, frames_by_id),
            "EXCLUDED13": _length_stats(excluded13, frames_by_id),
        },
        "shape_stats": shape_stats,
        "train364_ids": train364,
        "reserve23_ids": reserve23,
        "dev50_ids": [str(x) for x in dev50],
        "heldout50_ids": [str(x) for x in heldout50],
        "excluded13_ids": excluded13,
        "sealed_ids": sealed_ids,
        "id_to_record_key": id_to_record_key,
        "frames_by_id": frames_by_id,
    }


def load_500_1_legal_split_tensors_v2(
    *,
    adapter_dir: Path,
    splits_dir: Path,
    exclusion_manifest_path: Path,
    rem215_manifest_path: Path,
    open_dev50: bool = True,
    open_reserve23: bool = False,
    open_heldout50: bool = False,
    open_excluded13: bool = False,
    verify_canonical_shas: bool = True,
) -> dict[str, Any]:
    """Safely open ONLY TRAIN364 (+ optionally DEV50) tensors via safetensors.safe_open.

    Reserve23, HELDOUT50, and EXCLUDED13 remain strictly sealed at read time.
    """
    if open_reserve23 or open_heldout50 or open_excluded13:
        raise T053ConfigError(
            "Custody violation: Reserve23, HELDOUT50, and EXCLUDED13 MUST NEVER be opened in STC-T053 V2"
        )
    audit = audit_500_1_metadata_only_v2(
        adapter_dir=adapter_dir,
        splits_dir=splits_dir,
        exclusion_manifest_path=exclusion_manifest_path,
        rem215_manifest_path=rem215_manifest_path,
        verify_canonical_shas=verify_canonical_shas,
    )
    shard_path = Path(adapter_dir) / "records.safetensors"
    shard_sha = sha256_file(shard_path)
    if verify_canonical_shas and shard_sha != EXPECTED_SHARD_SHA256:
        raise T053ConfigError(f"Shard SHA mismatch: {shard_sha} != {EXPECTED_SHARD_SHA256}")

    import torch  # noqa: WPS433
    from safetensors import safe_open  # noqa: WPS433

    legal_ids = list(audit["train364_ids"]) + (list(audit["dev50_ids"]) if open_dev50 else [])
    sealed_set = set(audit["sealed_ids"])
    id_to_rkey = audit["id_to_record_key"]
    tensors: dict[str, dict[str, Any]] = {}
    with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
        for vid in legal_ids:
            if vid in sealed_set:
                raise T053ConfigError(f"Attempted read of sealed id_movi: {vid}")
            rkey = id_to_rkey[vid]
            img = sf.get_tensor(f"{rkey}.img").float().contiguous()
            if img.ndim == 3 and int(img.size(1)) == 1:
                img = img.squeeze(1).contiguous()
            unclip = sf.get_tensor(f"{rkey}.unclip_embed").float().contiguous()
            if unclip.ndim == 1:
                unclip = unclip.unsqueeze(0).contiguous()
            th = sf.get_tensor(f"{rkey}.last_hidden_state").float().contiguous()
            proxy = (unclip + (img - img[0:1])).contiguous()
            tm = torch.ones((1, int(th.size(-2))), dtype=torch.bool)
            tensors[vid] = {
                "proxy": proxy,
                "text_hidden_states": th,
                "text_valid_mask": tm,
            }
    return {
        "audit": audit,
        "shard_sha256": shard_sha,
        "tensors": tensors,
        "opened_record_keys_count": len(legal_ids),
        "sealed_ids_skipped": len(sealed_set),
        "forbidden_keys_touched": 0,
    }


@dataclass(frozen=True)
class T053V2ArmSpec:
    arm_key: str
    arch_variant: Literal["v3c"] = "v3c"
    head_mode: str = "local_only"
    stage2_policy: Literal["stage2_tf"] = "stage2_tf"
    huber_beta: float = 0.05
    dir_weight: float = 0.0
    mag_weight: float = 0.0
    mag_loss_mode: Literal["none", "log_ratio"] = "none"
    geofeedback_train_frac: float = 0.0
    eps: float = DEFAULT_EPS
    target_zero_threshold: float = DEFAULT_TARGET_ZERO_THRESHOLD


@dataclass(frozen=True)
class T053V2TrainerConfig:
    schema: str
    profile_name: str
    authorization_policy: str
    precision_policy: str
    legal_train_partition: str
    expected_train_video_count: int
    d_model: int
    arch_variant: Literal["v3c"]
    stage1_updates: int
    stage2_updates: int
    stage3_updates: int
    batch_size: int
    history_cap: int
    stage1_lr: float
    stage1_min_lr: float
    stage1_warmup: int
    stage2_lr: float
    stage2_min_lr: float
    stage2_warmup: int
    stage3_lr: float
    stage3_min_lr: float
    stage3_warmup: int
    weight_decay: float
    clip_grad_norm: float
    seeds: tuple[int, ...]
    checkpoint_interval_updates: int
    eval_interval_updates: int
    component_grad_telemetry_interval: int
    arms: dict[str, T053V2ArmSpec]
    execution_mode: str
    hardware_and_thermal_profile: dict[str, Any]
    shared_stage1_per_seed: bool = True
    train364_legal: bool = True
    reserve23_sealed: bool = True
    heldout50_sealed: bool = True
    excluded13_sealed: bool = True
    secondary_compatibility_profile_active: bool = False
    geofeedback_training_active: bool = False
    optional_stage3_active: bool = False
    max_attempts: int = 2
    max_updates_total: int = 0


def _validate_hardware_and_thermal_profile(hw_raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(hw_raw, Mapping):
        raise T053ConfigError("hardware_and_thermal_profile must be a JSON object")
    if str(hw_raw.get("thermal_profile_id", "")) != APPROVED_THERMAL_PROFILE_ID:
        raise T053ConfigError(
            f"thermal_profile_id must be {APPROVED_THERMAL_PROFILE_ID!r}, got {hw_raw.get('thermal_profile_id')!r}"
        )
    if str(hw_raw.get("gpu_admission_profile_id", "")) != APPROVED_GPU_ADMISSION_PROFILE_ID:
        raise T053ConfigError(
            "gpu_admission_profile_id must be "
            f"{APPROVED_GPU_ADMISSION_PROFILE_ID!r}, got {hw_raw.get('gpu_admission_profile_id')!r}"
        )

    upper_int_caps = (
        "gpu_temp_start_max_c",
        "gpu_temp_warning_c",
        "gpu_temp_watchdog_max_c",
        "gpu_mem_temp_watchdog_max_c",
        "gpu_temp_policy_abort_c",
        "task_peak_vram_budget_mib",
        "checkpoint_storage_budget_mib",
        "wall_timeout_sec",
        "max_attempts",
    )
    lower_int_caps = (
        "min_free_vram_mib",
        "shared_gpu_vram_headroom_mib",
    )
    upper_float_caps = (
        "thermal_poll_interval_sec",
        "max_observation_gap_sec",
    )

    out: dict[str, Any] = {
        "thermal_profile_id": APPROVED_THERMAL_PROFILE_ID,
        "gpu_admission_profile_id": APPROVED_GPU_ADMISSION_PROFILE_ID,
    }
    for key in upper_int_caps:
        if key not in hw_raw:
            raise T053ConfigError(f"Missing required hardware/thermal cap: {key}")
        val = int(hw_raw[key])
        cap = int(APPROVED_HARDWARE_THERMAL_LIMITS[key])
        if val <= 0 or val > cap:
            raise T053ConfigError(f"Thermal/hardware cap relaxed or invalid for {key}: {val} > {cap}")
        out[key] = val
    for key in lower_int_caps:
        if key not in hw_raw:
            raise T053ConfigError(f"Missing required VRAM floor: {key}")
        val = int(hw_raw[key])
        floor = int(APPROVED_HARDWARE_THERMAL_LIMITS[key])
        if val < floor:
            raise T053ConfigError(f"VRAM safety floor relaxed for {key}: {val} < {floor}")
        out[key] = val
    for key in upper_float_caps:
        if key not in hw_raw:
            raise T053ConfigError(f"Missing required watchdog timing cap: {key}")
        val_f = float(hw_raw[key])
        cap_f = float(APPROVED_HARDWARE_THERMAL_LIMITS[key])
        if not math.isfinite(val_f) or val_f <= 0.0 or val_f > cap_f:
            raise T053ConfigError(f"Watchdog timing cap relaxed or invalid for {key}: {val_f} > {cap_f}")
        out[key] = val_f

    if out["gpu_temp_start_max_c"] > out["gpu_temp_warning_c"]:
        raise T053ConfigError("gpu_temp_start_max_c cannot exceed gpu_temp_warning_c")
    if out["gpu_temp_warning_c"] > out["gpu_temp_watchdog_max_c"]:
        raise T053ConfigError("gpu_temp_warning_c cannot exceed gpu_temp_watchdog_max_c")
    if out["gpu_temp_watchdog_max_c"] > out["gpu_temp_policy_abort_c"]:
        raise T053ConfigError("gpu_temp_watchdog_max_c cannot exceed gpu_temp_policy_abort_c")
    if out["thermal_poll_interval_sec"] > out["max_observation_gap_sec"]:
        raise T053ConfigError("thermal_poll_interval_sec cannot exceed max_observation_gap_sec")
    return out


def validate_t053_v2_config(raw_cfg: Mapping[str, Any], *, allow_synthetic_dim: bool = False) -> T053V2TrainerConfig:
    """Strictly validate STC-T053 V2 configuration against all binding DS amendments."""
    if str(raw_cfg.get("schema", "")) != T053_V2_CONFIG_SCHEMA:
        raise T053ConfigError(f"Unsupported schema: {raw_cfg.get('schema')!r}")
    if str(raw_cfg.get("authorization_policy", "")) != t044.AUTHORIZATION_POLICY:
        raise T053ConfigError(f"Unsupported authorization_policy: {raw_cfg.get('authorization_policy')!r}")
    if str(raw_cfg.get("precision_policy", "")) != PRECISION_POLICY:
        raise T053ConfigError(f"precision_policy must be {PRECISION_POLICY!r}, got {raw_cfg.get('precision_policy')!r}")

    # 5-partition split custody checks
    if bool(raw_cfg.get("include_reserve23_in_train387", False)):
        raise T053ConfigError("include_reserve23_in_train387 MUST be false/forbidden in T053 V2 (Reserve23 sealed)")
    if not bool(raw_cfg.get("reserve23_sealed", False)):
        raise T053ConfigError("reserve23_sealed MUST be true in T053 V2")
    if not bool(raw_cfg.get("heldout50_sealed", False)) or not bool(raw_cfg.get("excluded13_sealed", False)):
        raise T053ConfigError("HELDOUT50 and EXCLUDED13 MUST remain sealed in T053 V2")
    if str(raw_cfg.get("legal_train_partition", "")) != "TRAIN364":
        raise T053ConfigError(f"legal_train_partition must be 'TRAIN364', got {raw_cfg.get('legal_train_partition')!r}")
    expected_train_video_count = int(raw_cfg.get("expected_train_video_count", 0))
    if expected_train_video_count != 364:
        raise T053ConfigError(f"expected_train_video_count must be 364, got {expected_train_video_count}")

    # Inactive mode freezing checks
    if bool(raw_cfg.get("secondary_compatibility_profile_active", True)):
        raise T053ConfigError("secondary_compatibility_profile_active MUST be false")
    if "secondary_compatibility_profile_00_41_01" in raw_cfg and raw_cfg["secondary_compatibility_profile_00_41_01"] is not None:
        raise T053ConfigError("secondary_compatibility_profile_00_41_01 MUST NOT be present in frozen V2 execution config")
    if bool(raw_cfg.get("geofeedback_training_active", True)):
        raise T053ConfigError("geofeedback_training_active MUST be false")
    if bool(raw_cfg.get("optional_stage3_active", True)):
        raise T053ConfigError("optional_stage3_active MUST be false")

    d_model = int(raw_cfg["d_model"])
    if not allow_synthetic_dim and d_model != 256:
        raise T053ConfigError(f"Canonical d_model must be 256, got {d_model}")

    arch_variant = str(raw_cfg.get("arch_variant", ""))
    if arch_variant != "v3c":
        raise T053ConfigError(f"Frozen primary V2 arch_variant must be 'v3c', got {arch_variant!r}")

    s1 = int(raw_cfg["stage1_updates"])
    s2 = int(raw_cfg["stage2_updates"])
    s3 = int(raw_cfg.get("stage3_updates", 0))
    bs = int(raw_cfg["batch_size"])
    hc = int(raw_cfg.get("history_cap", 16))
    if s3 != 0:
        raise T053ConfigError(f"stage3_updates MUST be 0 (Stage 3 inactive), got {s3}")
    if s1 <= 0 or s2 <= 0 or bs <= 0 or hc < 4:
        raise T053ConfigError("Invalid stage updates, batch_size, or history_cap")

    seeds = tuple(int(s) for s in raw_cfg["seeds"])
    if not seeds:
        raise T053ConfigError("seeds cannot be empty")
    if not allow_synthetic_dim:
        if s1 != 512 or s2 != 3584 or bs != 32 or hc != 16:
            raise T053ConfigError(
                f"Canonical frozen V3c requires s1=512, s2=3584, bs=32, hc=16; got {s1},{s2},{bs},{hc}"
            )
        if seeds != CANONICAL_SEEDS:
            raise T053ConfigError(f"Canonical seeds must be {CANONICAL_SEEDS}, got {seeds}")

    shared_s1 = bool(raw_cfg.get("shared_stage1_per_seed", False))
    if not shared_s1:
        raise T053ConfigError("shared_stage1_per_seed MUST be true for matched V3c Stage 1 sharing")

    raw_arms = raw_cfg.get("arms")
    if not isinstance(raw_arms, dict) or tuple(raw_arms.keys()) != CANONICAL_ARM_KEYS:
        raise T053ConfigError(
            f"Frozen V2 arms must be exactly {CANONICAL_ARM_KEYS}, got {list(raw_arms.keys()) if isinstance(raw_arms, dict) else type(raw_arms)}"
        )

    parsed_arms: dict[str, T053V2ArmSpec] = {}
    for ak, av in raw_arms.items():
        if not isinstance(av, dict):
            raise T053ConfigError(f"Arm {ak} spec must be dict")
        if str(av.get("arch_variant", "v3c")) != "v3c":
            raise T053ConfigError(f"Arm {ak} arch_variant must be 'v3c'")
        if str(av.get("head_mode", "local_only")) != "local_only":
            raise T053ConfigError(f"Arm {ak} head_mode must be 'local_only'")
        if str(av.get("stage2_policy", "stage2_tf")) != "stage2_tf":
            raise T053ConfigError(f"Arm {ak} stage2_policy must be 'stage2_tf'")
        gf = float(av.get("geofeedback_train_frac", 0.0))
        if gf != 0.0:
            raise T053ConfigError(f"Arm {ak} geofeedback_train_frac MUST be 0.0 (GeoFeedback inactive), got {gf}")

        hb = float(av.get("huber_beta", 0.05))
        dw = float(av.get("dir_weight", 0.0))
        mw = float(av.get("mag_weight", 0.0))
        mag_mode = str(av.get("mag_loss_mode", "none"))
        eps_v = float(av.get("eps", DEFAULT_EPS))
        tzt = float(av.get("target_zero_threshold", DEFAULT_TARGET_ZERO_THRESHOLD))
        if not (math.isfinite(hb) and hb > 0.0 and math.isfinite(eps_v) and eps_v > 0.0 and math.isfinite(tzt) and tzt >= 0.0):
            raise T053ConfigError(f"Invalid numerical loss hyperparameters on arm {ak}")

        if ak == "arm_a_sl1_local":
            if abs(hb - 0.05) > 1e-12 or dw != 0.0 or mw != 0.0 or mag_mode != "none":
                raise T053ConfigError(f"arm_a_sl1_local must be pure SmoothL1 beta=0.05; got hb={hb}, dw={dw}, mw={mw}, mode={mag_mode!r}")
        elif ak == "arm_b_sl1_dir_mag":
            if abs(hb - 0.05) > 1e-12 or abs(dw - 0.25) > 1e-12 or abs(mw - 0.10) > 1e-12 or mag_mode != "log_ratio":
                raise T053ConfigError(
                    f"arm_b_sl1_dir_mag must match DS spec (beta=0.05, dir=0.25, mag=0.10 log_ratio); "
                    f"got hb={hb}, dw={dw}, mw={mw}, mode={mag_mode!r}"
                )

        parsed_arms[str(ak)] = T053V2ArmSpec(
            arm_key=str(ak),
            arch_variant="v3c",
            head_mode="local_only",
            stage2_policy="stage2_tf",
            huber_beta=hb,
            dir_weight=dw,
            mag_weight=mw,
            mag_loss_mode=mag_mode,  # type: ignore[arg-type]
            geofeedback_train_frac=0.0,
            eps=eps_v,
            target_zero_threshold=tzt,
        )

    hw_validated = _validate_hardware_and_thermal_profile(raw_cfg.get("hardware_and_thermal_profile", {}))

    n_seeds = len(seeds)
    n_arms = len(parsed_arms)
    per_seed = s1 + n_arms * s2
    max_updates = int(raw_cfg.get("max_updates_total", n_seeds * per_seed))
    if max_updates != n_seeds * per_seed:
        raise T053ConfigError(f"max_updates_total mismatch: {max_updates} != {n_seeds * per_seed}")

    comp_interval = int(raw_cfg.get("component_grad_telemetry_interval", 64))
    if comp_interval <= 0:
        raise T053ConfigError(f"component_grad_telemetry_interval must be >= 1, got {comp_interval}")

    return T053V2TrainerConfig(
        schema=T053_V2_CONFIG_SCHEMA,
        profile_name=str(raw_cfg.get("profile_name", "primary_v3c_train364_v2_20261210")),
        authorization_policy=t044.AUTHORIZATION_POLICY,
        precision_policy=PRECISION_POLICY,
        legal_train_partition="TRAIN364",
        expected_train_video_count=364,
        d_model=d_model,
        arch_variant="v3c",
        stage1_updates=s1,
        stage2_updates=s2,
        stage3_updates=0,
        batch_size=bs,
        history_cap=hc,
        stage1_lr=float(raw_cfg["stage1_lr"]),
        stage1_min_lr=float(raw_cfg["stage1_min_lr"]),
        stage1_warmup=int(raw_cfg["stage1_warmup"]),
        stage2_lr=float(raw_cfg["stage2_lr"]),
        stage2_min_lr=float(raw_cfg["stage2_min_lr"]),
        stage2_warmup=int(raw_cfg["stage2_warmup"]),
        stage3_lr=float(raw_cfg.get("stage3_lr", 1e-4)),
        stage3_min_lr=float(raw_cfg.get("stage3_min_lr", 2e-5)),
        stage3_warmup=int(raw_cfg.get("stage3_warmup", 0)),
        weight_decay=float(raw_cfg["weight_decay"]),
        clip_grad_norm=float(raw_cfg["clip_grad_norm"]),
        seeds=seeds,
        checkpoint_interval_updates=int(raw_cfg["checkpoint_interval_updates"]),
        eval_interval_updates=int(raw_cfg["eval_interval_updates"]),
        component_grad_telemetry_interval=comp_interval,
        arms=parsed_arms,
        execution_mode=str(raw_cfg.get("execution_mode", "SOURCE_STATIC_SYNTHETIC_ONLY")),
        hardware_and_thermal_profile=hw_validated,
        shared_stage1_per_seed=True,
        train364_legal=True,
        reserve23_sealed=True,
        heldout50_sealed=True,
        excluded13_sealed=True,
        secondary_compatibility_profile_active=False,
        geofeedback_training_active=False,
        optional_stage3_active=False,
        max_attempts=int(hw_validated["max_attempts"]),
        max_updates_total=max_updates,
    )


def compute_t053_loss_components(
    pred: Any,
    target: Any,
    step_mask: Any,
    *,
    huber_beta: float = 0.05,
    dir_weight: float = 0.0,
    mag_weight: float = 0.0,
    mag_loss_mode: Literal["none", "log_ratio"] = "none",
    eps: float = DEFAULT_EPS,
    target_zero_threshold: float = DEFAULT_TARGET_ZERO_THRESHOLD,
) -> dict[str, Any]:
    """Compute exact per-step SmoothL1 + Direction + Squared Log-Ratio Magnitude losses (FP32 finite-safe)."""
    import torch
    import torch.nn.functional as F

    if pred.shape != target.shape or pred.ndim != 3:
        raise T053ConfigError(f"Expected matching [B, K, D] tensors, got {tuple(pred.shape)} vs {tuple(target.shape)}")
    bsz, k_len, dim = pred.shape
    mask_f = step_mask.to(dtype=pred.dtype)

    # 1) Elementwise SmoothL1 matching historical V3 beta=0.05
    per_elem_sl1 = F.smooth_l1_loss(pred, target, reduction="none", beta=float(huber_beta))
    sl1_denom = (mask_f.sum() * float(dim)).clamp_min(1.0)
    sl1_mean = (per_elem_sl1 * mask_f.unsqueeze(-1)).sum() / sl1_denom

    # Norms for valid non-zero target steps ONLY (never threshold prediction)
    pred_sq = (pred * pred).sum(dim=-1)
    tgt_sq = (target * target).sum(dim=-1)
    pred_norm_raw = torch.sqrt(pred_sq.clamp_min(0.0) + float(eps) * float(eps))
    tgt_norm_raw = torch.sqrt(tgt_sq.clamp_min(0.0))

    valid_tgt = step_mask.bool() & (tgt_norm_raw > float(target_zero_threshold))
    valid_tgt_f = valid_tgt.to(dtype=pred.dtype)
    valid_count = int(valid_tgt.sum().item())
    active_count = int(step_mask.sum().item())

    pred_norm_stab = torch.sqrt(pred_sq.clamp_min(0.0) + float(eps) * float(eps))
    tgt_norm_stab = torch.sqrt(tgt_sq.clamp_min(0.0) + float(eps) * float(eps))

    # 2) Cosine direction loss (masked to non-zero target displacements)
    dot_ft = (pred * target).sum(dim=-1)
    cos_ft = (dot_ft / (pred_norm_stab * tgt_norm_stab)).clamp(-1.0, 1.0)
    dir_loss_item = 1.0 - cos_ft

    if valid_count > 0:
        dir_mean = (dir_loss_item * valid_tgt_f).sum() / valid_tgt_f.sum()
        mean_cos = (cos_ft * valid_tgt_f).sum() / valid_tgt_f.sum()
    else:
        dir_mean = pred.sum() * 0.0
        mean_cos = pred.sum() * 0.0

    # 3) Magnitude loss: squared log-ratio (Arm B amendment)
    if mag_loss_mode == "log_ratio":
        mag_item = (torch.log(pred_norm_stab) - torch.log(tgt_norm_stab)) ** 2
    else:
        mag_item = pred_sq * 0.0

    if valid_count > 0 and mag_loss_mode != "none":
        mag_mean = (mag_item * valid_tgt_f).sum() / valid_tgt_f.sum()
    else:
        mag_mean = pred.sum() * 0.0

    total = sl1_mean + float(dir_weight) * dir_mean + float(mag_weight) * mag_mean

    with torch.no_grad():
        if active_count > 0:
            active_tgt_norms = tgt_norm_raw[step_mask.bool()]
            active_pred_norms = torch.sqrt(pred_sq[step_mask.bool()].clamp_min(0.0))
            tgt_norm_min = float(active_tgt_norms.min().item())
            tgt_norm_p10 = float(torch.quantile(active_tgt_norms.float(), 0.10).item())
            pred_norm_min = float(active_pred_norms.min().item())
            pred_norm_p10 = float(torch.quantile(active_pred_norms.float(), 0.10).item())
        else:
            tgt_norm_min = 0.0
            tgt_norm_p10 = 0.0
            pred_norm_min = 0.0
            pred_norm_p10 = 0.0

    return {
        "total_loss": total,
        "sl1_loss": sl1_mean,
        "dir_loss": dir_mean,
        "mag_loss": mag_mean,
        "mean_cosine": mean_cos,
        "valid_target_count": valid_count,
        "active_step_count": active_count,
        "target_zero_excluded_count": max(0, active_count - valid_count),
        "tgt_norm_min": tgt_norm_min,
        "tgt_norm_p10": tgt_norm_p10,
        "pred_norm_min": pred_norm_min,
        "pred_norm_p10": pred_norm_p10,
        "batch_size": int(bsz),
        "k_len": int(k_len),
        "dim": int(dim),
    }


def apply_anchored_geometric_text_feedback(
    text_hidden_states: Any,
    text_valid_mask: Any,
    anchor_state: Any,
    current_state: Any,
    *,
    apply_mask: Any | None = None,
    eps: float = 1e-7,
    antipodal_policy: Literal["identity_safe", "raise"] = "identity_safe",
) -> dict[str, Any]:
    """Non-mutating anchored rank-2 Rodrigues rotation H' = H R(z_0, z_i)^T (evaluation diagnostic only)."""
    import torch

    if text_hidden_states.ndim != 3:
        raise T053ConfigError(f"Expected [B, T, D] text_hidden_states, got {tuple(text_hidden_states.shape)}")
    bsz, n_tok, dim = text_hidden_states.shape
    if tuple(text_valid_mask.shape) != (bsz, n_tok):
        raise T053ConfigError("text_valid_mask shape mismatch")
    if tuple(anchor_state.shape) != (bsz, dim) or tuple(current_state.shape) != (bsz, dim):
        raise T053ConfigError("anchor_state/current_state shape mismatch")

    orig_dtype = text_hidden_states.dtype
    h64 = text_hidden_states.detach().clone().to(dtype=torch.float64)
    z0 = anchor_state.detach().to(dtype=torch.float64)
    zi = current_state.detach().to(dtype=torch.float64)
    tmask = text_valid_mask.to(dtype=torch.bool, device=h64.device)
    amask = (
        torch.ones((bsz,), dtype=torch.bool, device=h64.device)
        if apply_mask is None
        else apply_mask.to(dtype=torch.bool, device=h64.device)
    )

    n0 = torch.linalg.vector_norm(z0, dim=-1, keepdim=True)
    ni = torch.linalg.vector_norm(zi, dim=-1, keepdim=True)
    safe_norm = (n0.squeeze(-1) > float(eps)) & (ni.squeeze(-1) > float(eps))
    u0 = z0 / n0.clamp_min(float(eps))
    ui = zi / ni.clamp_min(float(eps))

    c = (u0 * ui).sum(dim=-1).clamp(-1.0, 1.0)
    antipodal = safe_norm & (c <= -1.0 + float(eps))
    if bool(antipodal.any().item()) and antipodal_policy == "raise":
        raise T053ConfigError("Antipodal anchor vs current state encountered with antipodal_policy='raise'")

    ortho_raw = ui - c.unsqueeze(-1) * u0
    ortho_norm = torch.linalg.vector_norm(ortho_raw, dim=-1, keepdim=True)
    coincident_or_degenerate = (~safe_norm) | (ortho_norm.squeeze(-1) <= float(eps)) | antipodal
    active_rot = amask & (~coincident_or_degenerate)

    v = ortho_raw / ortho_norm.clamp_min(float(eps))
    s = (ui * v).sum(dim=-1)

    a0 = (h64 * u0.unsqueeze(1)).sum(dim=-1, keepdim=True)
    av = (h64 * v.unsqueeze(1)).sum(dim=-1, keepdim=True)
    cm1 = (c - 1.0).view(bsz, 1, 1)
    s_3 = s.view(bsz, 1, 1)
    rot_h = h64 + (cm1 * a0 - s_3 * av) * u0.unsqueeze(1) + (s_3 * a0 + cm1 * av) * v.unsqueeze(1)

    out64 = torch.where(active_rot.view(bsz, 1, 1), rot_h, h64)
    out64 = torch.where(tmask.unsqueeze(-1), out64, torch.zeros_like(out64))
    return {
        "text_hidden_states_out": out64.to(dtype=orig_dtype),
        "active_rotation_count": int(active_rot.sum().item()),
        "antipodal_fallback_count": int((amask & antipodal).sum().item()),
        "coincident_identity_count": int((amask & coincident_or_degenerate & (~antipodal)).sum().item()),
        "cos_u0_ui": c.to(dtype=torch.float32),
    }


def _select_eval_text_tensor(
    text_h: Any,
    text_mask: Any,
    *,
    anchor_state: Any,
    current_state: Any,
    apply_geofeedback: bool,
) -> Any:
    if not apply_geofeedback:
        return text_h
    res = apply_anchored_geometric_text_feedback(text_h, text_mask, anchor_state, current_state)
    return res["text_hidden_states_out"]


def build_t053_v2_stage1_stage2_schedule(
    train_ids: Sequence[str],
    frames_by_id: Mapping[str, Sequence[int]],
    *,
    seed: int,
    stage1_updates: int,
    stage2_updates: int,
    batch_size: int,
    history_cap: int = 16,
) -> dict[str, Any]:
    """Build deterministic Stage 1 -> Stage 2 schedule over TRAIN364 with balanced full coverage."""
    core_v1 = load_t032_core()
    vids = sorted(str(v) for v in train_ids)
    n_vids = len(vids)
    if n_vids == 0:
        raise T053ConfigError("Empty train_ids for schedule")

    rng_tag = lambda s: int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "little")
    perm_cache: dict[tuple[int, int], list[str]] = {}

    def _vid_at(stage: int, step_idx: int, item_i: int) -> str:
        global_pos = int(step_idx) * int(batch_size) + item_i
        epoch = global_pos // n_vids
        pos = global_pos % n_vids
        key = (stage, epoch)
        if key not in perm_cache:
            perm_cache[key] = sorted(vids, key=lambda vid: rng_tag(f"t053:s{seed}:st{stage}:ep{epoch}:{vid}"))
        return perm_cache[key][pos]

    stage1_batches: list[list[dict[str, Any]]] = []
    stage2_batches: list[list[dict[str, Any]]] = []
    cov_s1: dict[str, int] = {v: 0 for v in vids}
    cov_s2: dict[str, int] = {v: 0 for v in vids}
    s1_transitions = 0
    s2_transitions = 0
    s2_k_counts: dict[str, int] = {"1": 0, "2": 0, "4": 0}

    for st_idx in range(int(stage1_updates)):
        batch: list[dict[str, Any]] = []
        for item_i in range(int(batch_size)):
            vid = _vid_at(1, st_idx, item_i)
            f_list = list(frames_by_id[vid])
            sp = core_v1._sample_sampler_v3_pair(
                vid,
                f_list,
                stage=1,
                step_idx=st_idx + 1,
                item_idx=item_i,
                seed=int(seed),
            )
            cov_s1[vid] += 1
            s1_transitions += 1
            batch.append(
                {
                    "id_movi": vid,
                    "n_frames": len(f_list),
                    "step_offset": st_idx + 1,
                    "global_step": st_idx + 1,
                    "batch_pos": item_i,
                    "stratum": "stage1_dense_k1",
                    "k_steps": 1,
                    "start_ordinal": int(sp["current_ordinal"]),
                    "prefix_ordinals": [int(x) for x in sp["history_ordinals"]],
                    "target_ordinals": [int(sp["target_ordinal"])],
                    "history_mode": str(sp["history_mode"]),
                    "spacing": str(sp["spacing"]),
                    "transitions_coords": [list(sp["transition_coords"])],
                    "horizons": [str(sp["horizon"])],
                    "apply_geofeedback_scheduled": False,
                }
            )
        stage1_batches.append(batch)

    k_pattern = (1, 1, 2, 4)
    for st_off in range(int(stage2_updates)):
        k_steps = int(k_pattern[st_off % len(k_pattern)])
        s2_k_counts[str(k_steps)] += 1
        batch = []
        for item_i in range(int(batch_size)):
            vid = _vid_at(2, st_off, item_i)
            f_list = list(frames_by_id[vid])
            it = t044._sample_t044_rollout_item(
                vid,
                f_list,
                k_steps=k_steps,
                step_offset=st_off + 1,
                item_idx=item_i,
                seed=int(seed),
                history_cap=history_cap,
            )
            it["global_step"] = int(stage1_updates) + st_off + 1
            it["apply_geofeedback_scheduled"] = False
            cov_s2[vid] += 1
            s2_transitions += int(it["k_steps"])
            batch.append(it)
        stage2_batches.append(batch)

    summary = {
        "schema": T053_V2_CORE_SCHEMA,
        "seed": int(seed),
        "n_train_videos": n_vids,
        "stage1_updates": int(stage1_updates),
        "stage2_updates": int(stage2_updates),
        "stage3_updates": 0,
        "batch_size": int(batch_size),
        "stage1_item_exposures": int(stage1_updates) * int(batch_size),
        "stage2_item_exposures": int(stage2_updates) * int(batch_size),
        "total_arm_item_exposures": (int(stage1_updates) + int(stage2_updates)) * int(batch_size),
        "stage1_supervised_transitions": s1_transitions,
        "stage2_supervised_transitions": s2_transitions,
        "total_arm_supervised_transitions": s1_transitions + s2_transitions,
        "stage2_k_step_update_counts": s2_k_counts,
        "stage1_min_exposures_per_video": min(cov_s1.values()),
        "stage1_max_exposures_per_video": max(cov_s1.values()),
        "stage2_min_exposures_per_video": min(cov_s2.values()),
        "stage2_max_exposures_per_video": max(cov_s2.values()),
        "stage1_videos_covered": sum(1 for c in cov_s1.values() if c > 0),
        "stage2_videos_covered": sum(1 for c in cov_s2.values() if c > 0),
        "geofeedback_training_active": False,
        "schedule_sha256": t044.sha256_json(
            {"stage1": stage1_batches, "stage2": stage2_batches, "stage3": []}
        ),
    }
    return {
        "summary": summary,
        "stage1_batches": stage1_batches,
        "stage2_batches": stage2_batches,
        "stage3_batches": [],
    }


def _collate_rollout_batch_v2(items: Sequence[dict[str, Any]], *, device: Any | None = None) -> dict[str, Any]:
    """Collate materialized rollout items into padded tensors (compatible with arbitrary latent dim, canonical 1280)."""
    import torch

    bsz = len(items)
    if bsz == 0:
        raise ValueError("Empty rollout batch")
    lat_dim = int(items[0]["causal_prefix_inputs"]["anchor_latent"].size(-1))
    max_pref = max(int(it["causal_prefix_inputs"]["prefix_latents"].size(1)) for it in items)
    max_k = max(int(it["causal_prefix_inputs"]["transitions"].size(1)) for it in items)

    pref_lat = torch.zeros((bsz, max_pref, lat_dim), dtype=torch.float32)
    pref_prog = torch.zeros((bsz, max_pref), dtype=torch.float32)
    pref_mask = torch.zeros((bsz, max_pref), dtype=torch.bool)
    transitions = torch.zeros((bsz, max_k, 5), dtype=torch.float32)
    step_prog = torch.zeros((bsz, max_k), dtype=torch.float32)
    step_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
    tgt_proxy = torch.zeros((bsz, max_k, lat_dim), dtype=torch.float32)
    true_cur_seq = torch.zeros((bsz, max_k, lat_dim), dtype=torch.float32)

    anc_l, cur_l, th_l, tm_l = [], [], [], []
    for i, it in enumerate(items):
        inp = it["causal_prefix_inputs"]
        sup = it["supervision"]
        lp = int(inp["prefix_latents"].size(1))
        ks = int(inp["transitions"].size(1))
        pref_lat[i, :lp] = inp["prefix_latents"][0]
        pref_prog[i, :lp] = inp["prefix_progress"][0]
        pref_mask[i, :lp] = True
        transitions[i, :ks] = inp["transitions"][0]
        step_prog[i, :ks] = inp["step_progress"][0]
        step_mask[i, :ks] = True
        tgt_proxy[i, :ks] = sup["target_latents_proxy"][0]
        true_cur_seq[i, :ks] = sup["true_step_current_latents_proxy"][0]
        anc_l.append(inp["anchor_latent"][0])
        cur_l.append(inp["current_latent"][0])
        th_l.append(inp["text_hidden_states"][0])
        tm_l.append(inp["text_valid_mask"][0])

    out: dict[str, Any] = {
        "anchor_latent": torch.stack(anc_l, dim=0),
        "current_latent": torch.stack(cur_l, dim=0),
        "prefix_latents": pref_lat,
        "prefix_progress": pref_prog,
        "prefix_mask": pref_mask,
        "text_hidden_states": torch.stack(th_l, dim=0),
        "text_valid_mask": torch.stack(tm_l, dim=0),
        "transitions": transitions,
        "step_progress": step_prog,
        "step_mask": step_mask,
        "target_latents_proxy": tgt_proxy,
        "true_step_current_latents_proxy": true_cur_seq,
        "max_k": max_k,
    }
    if device is not None and getattr(device, "type", "cpu") != "cpu":
        out = {k: (v.to(device=device) if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
    return out


def run_t053_v2_forward_step(
    model: Any,
    batch_items: Sequence[dict[str, Any]],
    *,
    policy: Literal["stage1_tf", "stage2_tf"],
    arm_spec: T053V2ArmSpec,
    history_cap: int = 16,
    device: Any | None = None,
) -> dict[str, Any]:
    """Execute one forward step across Stage 1 or Stage 2 teacher-forced rollout."""
    import torch

    if policy not in ("stage1_tf", "stage2_tf"):
        raise T053ConfigError(f"Unsupported active training policy in T053 V2: {policy!r}")
    col = _collate_rollout_batch_v2(batch_items, device=device)
    max_k = int(col["max_k"])

    hist_lat = col["prefix_latents"]
    hist_prog = col["prefix_progress"]
    hist_mask = col["prefix_mask"]

    preds_step: list[Any] = []
    tgt_step: list[Any] = []

    for k_idx in range(max_k):
        cur_input = col["true_step_current_latents_proxy"][:, k_idx, :]
        if k_idx > 0:
            prev_gt = col["target_latents_proxy"][:, k_idx - 1, :]
            prev_prog = col["step_progress"][:, k_idx - 1]
            hist_lat, hist_prog, hist_mask = t044._append_capped_history(
                hist_lat, hist_prog, hist_mask, prev_gt, prev_prog, history_cap=history_cap
            )

        if getattr(model, "uses_semantic", False):
            th_in = col["text_hidden_states"]
            tm_in = col["text_valid_mask"]
        else:
            th_in = None
            tm_in = None

        out = model(
            anchor_latent=col["anchor_latent"],
            current_latent=cur_input,
            history_latents=hist_lat if getattr(model, "uses_trajectory", True) else None,
            history_progress=hist_prog if getattr(model, "uses_trajectory", True) else None,
            history_valid_mask=hist_mask if getattr(model, "uses_trajectory", True) else None,
            text_hidden_states=th_in,
            text_valid_mask=tm_in,
            transition=col["transitions"][:, k_idx, :],
            mode="local",
        )
        pred_delta = out["delta_local"]
        preds_step.append(pred_delta)
        tgt_step.append(col["target_latents_proxy"][:, k_idx, :] - cur_input)

    pred_all = torch.stack(preds_step, dim=1)
    tgt_all = torch.stack(tgt_step, dim=1)
    use_dir = policy != "stage1_tf" and arm_spec.dir_weight > 0.0
    use_mag = policy != "stage1_tf" and arm_spec.mag_weight > 0.0 and arm_spec.mag_loss_mode != "none"

    loss_res = compute_t053_loss_components(
        pred_all,
        tgt_all,
        col["step_mask"],
        huber_beta=arm_spec.huber_beta,
        dir_weight=(arm_spec.dir_weight if use_dir else 0.0),
        mag_weight=(arm_spec.mag_weight if use_mag else 0.0),
        mag_loss_mode=(arm_spec.mag_loss_mode if use_mag else "none"),
        eps=arm_spec.eps,
        target_zero_threshold=arm_spec.target_zero_threshold,
    )
    loss_res["dir_weight_effective"] = float(arm_spec.dir_weight if use_dir else 0.0)
    loss_res["mag_weight_effective"] = float(arm_spec.mag_weight if use_mag else 0.0)
    return loss_res


def _grad_l2_norm(grads: Sequence[Any | None], torch_mod: Any, device: Any) -> float:
    sq_sum = torch_mod.zeros((), dtype=torch_mod.float64, device=device)
    has_any = False
    for g in grads:
        if g is not None:
            has_any = True
            sq_sum = sq_sum + g.detach().to(dtype=torch_mod.float64).pow(2).sum()
    return float(torch_mod.sqrt(sq_sum).item()) if has_any else 0.0


def run_t053_v2_training_step(
    model: Any,
    opt: Any,
    active_params: Sequence[Any],
    batch_items: Sequence[dict[str, Any]],
    *,
    policy: Literal["stage1_tf", "stage2_tf"],
    arm_spec: T053V2ArmSpec,
    history_cap: int = 16,
    clip_grad_norm: float = 1.0,
    measure_component_grads: bool = False,
    device: Any | None = None,
) -> dict[str, Any]:
    """One FP32 training step with exact zero-perturbation component grad telemetry and clip monitoring."""
    import torch

    model.train()
    opt.zero_grad(set_to_none=True)
    loss_res = run_t053_v2_forward_step(
        model,
        batch_items,
        policy=policy,
        arm_spec=arm_spec,
        history_cap=history_cap,
        device=device,
    )
    total_loss = loss_res["total_loss"]
    if not bool(torch.isfinite(total_loss).item()):
        raise FloatingPointError(f"Non-finite total_loss in {arm_spec.arm_key} ({policy})")

    comp_telem: dict[str, Any] | None = None
    if measure_component_grads and active_params:
        param_list = list(active_params)
        dev = total_loss.device
        sl1_loss = loss_res["sl1_loss"]
        dir_loss = loss_res["dir_loss"]
        mag_loss = loss_res["mag_loss"]
        dw = float(loss_res["dir_weight_effective"])
        mw = float(loss_res["mag_weight_effective"])

        g_sl1 = (
            _grad_l2_norm(
                torch.autograd.grad(sl1_loss, param_list, retain_graph=True, allow_unused=True),
                torch,
                dev,
            )
            if sl1_loss.requires_grad
            else 0.0
        )
        g_dir_unw = (
            _grad_l2_norm(
                torch.autograd.grad(dir_loss, param_list, retain_graph=True, allow_unused=True),
                torch,
                dev,
            )
            if (dw > 0.0 and dir_loss.requires_grad)
            else 0.0
        )
        g_mag_unw = (
            _grad_l2_norm(
                torch.autograd.grad(mag_loss, param_list, retain_graph=True, allow_unused=True),
                torch,
                dev,
            )
            if (mw > 0.0 and mag_loss.requires_grad)
            else 0.0
        )
        g_dir_w = dw * g_dir_unw
        g_mag_w = mw * g_mag_unw
        weighted_norms = {
            "sl1": g_sl1,
            "dir_weighted": g_dir_w,
            "mag_weighted": g_mag_w,
        }
        dom_comp = max(weighted_norms.keys(), key=lambda k: weighted_norms[k])
        comp_telem = {
            "grad_norm_sl1": g_sl1,
            "grad_norm_dir_unweighted": g_dir_unw,
            "grad_norm_dir_weighted": g_dir_w,
            "grad_norm_mag_unweighted": g_mag_unw,
            "grad_norm_mag_weighted": g_mag_w,
            "mag_weighted_over_sl1_ratio": (g_mag_w / g_sl1) if g_sl1 > 0.0 else None,
            "dir_weighted_over_sl1_ratio": (g_dir_w / g_sl1) if g_sl1 > 0.0 else None,
            "dominant_component": dom_comp,
            "target_norm_min": loss_res["tgt_norm_min"],
            "target_norm_p10": loss_res["tgt_norm_p10"],
            "pred_norm_min": loss_res["pred_norm_min"],
            "pred_norm_p10": loss_res["pred_norm_p10"],
        }

    total_loss.backward()
    pre_clip_grad_norm = float(torch.nn.utils.clip_grad_norm_(active_params, float(clip_grad_norm)).item())
    if not math.isfinite(pre_clip_grad_norm):
        raise FloatingPointError(f"Non-finite gradient norm in {arm_spec.arm_key} ({policy})")

    clip_threshold = float(clip_grad_norm)
    grad_clipped = bool(pre_clip_grad_norm > clip_threshold)
    clip_scale = (clip_threshold / pre_clip_grad_norm) if (grad_clipped and pre_clip_grad_norm > 0.0) else 1.0
    opt.step()

    out = {
        "total_loss": float(total_loss.item()),
        "sl1_loss": float(loss_res["sl1_loss"].item()),
        "dir_loss": float(loss_res["dir_loss"].item()),
        "mag_loss": float(loss_res["mag_loss"].item()),
        "mean_cosine": float(loss_res["mean_cosine"].item()),
        "pre_clip_grad_norm": pre_clip_grad_norm,
        "grad_clipped": grad_clipped,
        "clip_scale": float(clip_scale),
        "valid_target_count": int(loss_res["valid_target_count"]),
        "active_step_count": int(loss_res["active_step_count"]),
        "target_zero_excluded_count": int(loss_res["target_zero_excluded_count"]),
    }
    if comp_telem is not None:
        out["component_grad_telemetry"] = comp_telem
    return out


def summarize_t053_v2_stage_telemetry(
    step_records: Sequence[Mapping[str, Any]],
    *,
    clip_grad_norm: float = 1.0,
) -> dict[str, Any]:
    """Summarize clipping frequency, pre-clip gradient norms, and component gradient telemetry."""
    n_steps = len(step_records)
    if n_steps == 0:
        return {
            "total_steps": 0,
            "clip_threshold": float(clip_grad_norm),
            "clip_trigger_count": 0,
            "clip_trigger_rate": 0.0,
            "pre_clip_grad_norm_mean": 0.0,
            "pre_clip_grad_norm_max": 0.0,
            "component_telemetry_samples": 0,
        }

    norms = sorted(float(r["pre_clip_grad_norm"]) for r in step_records)
    clip_count = sum(1 for r in step_records if bool(r.get("grad_clipped", False)))
    p95_idx = min(n_steps - 1, int(0.95 * (n_steps - 1)))
    med_idx = n_steps // 2

    comp_samples = [r["component_grad_telemetry"] for r in step_records if "component_grad_telemetry" in r]
    comp_summary: dict[str, Any] | None = None
    if comp_samples:
        sl1_vals = [float(c["grad_norm_sl1"]) for c in comp_samples]
        dir_w_vals = [float(c["grad_norm_dir_weighted"]) for c in comp_samples]
        mag_w_vals = [float(c["grad_norm_mag_weighted"]) for c in comp_samples]
        mag_ratios = [float(c["mag_weighted_over_sl1_ratio"]) for c in comp_samples if c["mag_weighted_over_sl1_ratio"] is not None]
        dom_counts: dict[str, int] = {}
        for c in comp_samples:
            dk = str(c["dominant_component"])
            dom_counts[dk] = dom_counts.get(dk, 0) + 1
        comp_summary = {
            "grad_norm_sl1_mean": sum(sl1_vals) / len(sl1_vals),
            "grad_norm_sl1_max": max(sl1_vals),
            "grad_norm_dir_weighted_mean": sum(dir_w_vals) / len(dir_w_vals),
            "grad_norm_dir_weighted_max": max(dir_w_vals),
            "grad_norm_mag_weighted_mean": sum(mag_w_vals) / len(mag_w_vals),
            "grad_norm_mag_weighted_max": max(mag_w_vals),
            "mag_weighted_over_sl1_mean": (sum(mag_ratios) / len(mag_ratios)) if mag_ratios else None,
            "dominant_component_counts": dom_counts,
        }

    return {
        "total_steps": n_steps,
        "clip_threshold": float(clip_grad_norm),
        "clip_trigger_count": clip_count,
        "clip_trigger_rate": float(clip_count) / float(n_steps),
        "pre_clip_grad_norm_mean": sum(norms) / float(n_steps),
        "pre_clip_grad_norm_median": norms[med_idx],
        "pre_clip_grad_norm_p95": norms[p95_idx],
        "pre_clip_grad_norm_max": norms[-1],
        "component_telemetry_samples": len(comp_samples),
        "component_telemetry_summary": comp_summary,
    }


def evaluate_t053_v2_dev_paired(
    model: Any,
    eval_items: Sequence[dict[str, Any]],
    *,
    tensors_by_id: Mapping[str, Mapping[str, Any]],
    wrong_text_map: Mapping[str, tuple[Any, Any]] | None = None,
    apply_geofeedback: bool = False,
    independent_rise_mode: bool = False,
    fit_mean_delta: Any | None = None,
    device: Any | None = None,
) -> dict[str, Any]:
    """Paired DEV evaluation with closed-loop causal rollout, independent-rise anchor mode, and causal C3."""
    import torch
    import torch.nn.functional as F

    core_v1 = load_t032_core()
    model.eval()
    dev = device if device is not None else torch.device("cpu")
    eps = DEFAULT_EPS

    per_video_cos: dict[str, list[float]] = {}
    per_video_sl1: dict[str, list[float]] = {}
    per_video_mag_ratio_err: dict[str, list[float]] = {}
    by_k_sl1: dict[str, list[float]] = {"1": [], "2": [], "4": []}
    by_k_cos: dict[str, list[float]] = {"1": [], "2": [], "4": []}
    by_regime_sl1: dict[str, list[float]] = {"has_prev": [], "anchor_only": []}
    by_regime_cos: dict[str, list[float]] = {"has_prev": [], "anchor_only": []}
    static_sl1_all: list[float] = []
    static_pred_norm_all: list[float] = []
    hold_sl1_all: list[float] = []
    c3_sl1_all: list[float] = []
    fit_mean_sl1_all: list[float] = []
    fit_mean_cos_all: list[float] = []
    wrong_cos_all: list[float] = []
    gf_cos_all: list[float] = []
    zero_step_max_abs_err = 0.0

    with torch.no_grad():
        for it in eval_items:
            vid = str(it["id_movi"])
            rec = tensors_by_id[vid]
            proxy = rec["proxy"].to(dev)
            text_h = rec["text_hidden_states"].to(dev)
            text_m = rec["text_valid_mask"].to(dev)
            if text_h.ndim == 2:
                text_h = text_h.unsqueeze(0)
            if text_m.ndim == 1:
                text_m = text_m.unsqueeze(0)

            n_frames = int(len(rec["proxy"]))
            denom = max(1, n_frames - 1)
            anchor_lat = proxy[0:1]
            prefix_ords = [int(x) for x in it["prefix_ordinals"]]
            k_steps = int(it["k_steps"])
            target_ords = [int(x) for x in it["target_ordinals"]]
            coords_list = list(it["transitions_coords"])
            regime = "anchor_only" if len(prefix_ords) <= 1 and prefix_ords == [0] else "has_prev"

            if independent_rise_mode:
                # Independent rise starts strictly at anchor z_0 with [anchor] history only (no prefix_ordinals leakage)
                cur_lat = anchor_lat
                hist_lat = anchor_lat.unsqueeze(1)
                hist_prog = torch.zeros((1, 1), dtype=torch.float32, device=dev)
                hist_mask = torch.ones((1, 1), dtype=torch.bool, device=dev)
            else:
                start_ord = int(it["start_ordinal"])
                cur_lat = proxy[start_ord : start_ord + 1]
                hist_lat = torch.stack([proxy[o] for o in prefix_ords], dim=0).unsqueeze(0)
                hist_prog = torch.tensor([[float(o) / float(denom) for o in prefix_ords]], dtype=torch.float32, device=dev)
                hist_mask = torch.ones((1, len(prefix_ords)), dtype=torch.bool, device=dev)

            z_zero = model(
                anchor_latent=anchor_lat,
                current_latent=cur_lat,
                history_latents=hist_lat if getattr(model, "uses_trajectory", True) else None,
                history_progress=hist_prog if getattr(model, "uses_trajectory", True) else None,
                history_valid_mask=hist_mask if getattr(model, "uses_trajectory", True) else None,
                text_hidden_states=text_h if getattr(model, "uses_semantic", False) else None,
                text_valid_mask=text_m if getattr(model, "uses_semantic", False) else None,
                transition=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=dev),
                mode="local",
            )["delta_local"]
            zero_step_max_abs_err = max(zero_step_max_abs_err, float(z_zero.abs().max().item()))

            cur_state = cur_lat
            hist_lat_step = hist_lat
            hist_prog_step = hist_prog
            hist_mask_step = hist_mask
            c3_eligible = (not independent_rise_mode) and (len(prefix_ords) >= 2) and (int(it["start_ordinal"]) > 0)
            if c3_eligible:
                c3_cur_ord = int(prefix_ords[-1])
                c3_prev_ord = int(prefix_ords[-2])
                c3_cur_state = proxy[c3_cur_ord : c3_cur_ord + 1]
                c3_prev_state = proxy[c3_prev_ord : c3_prev_ord + 1]
            else:
                c3_cur_ord = 0
                c3_prev_ord = 0
                c3_cur_state = cur_lat
                c3_prev_state = cur_lat

            item_sl1: list[float] = []
            item_cos: list[float] = []
            item_mag_err: list[float] = []

            for k_idx in range(k_steps):
                t_ord = int(target_ords[k_idx])
                tgt_lat = proxy[t_ord : t_ord + 1]
                if independent_rise_mode:
                    step_base_state = anchor_lat
                    step_hist_lat = anchor_lat.unsqueeze(1)
                    step_hist_prog = torch.zeros((1, 1), dtype=torch.float32, device=dev)
                    step_hist_mask = torch.ones((1, 1), dtype=torch.bool, device=dev)
                    coord_t = torch.tensor([schedule_coords_5tuple_safe(n_frames, 0, t_ord)], dtype=torch.float32, device=dev)
                else:
                    step_base_state = cur_state
                    step_hist_lat = hist_lat_step
                    step_hist_prog = hist_prog_step
                    step_hist_mask = hist_mask_step
                    coord_t = torch.tensor([coords_list[k_idx]], dtype=torch.float32, device=dev)

                tgt_delta = tgt_lat - step_base_state
                th_step = _select_eval_text_tensor(
                    text_h,
                    text_m,
                    anchor_state=anchor_lat,
                    current_state=step_base_state,
                    apply_geofeedback=apply_geofeedback,
                )
                pred_d = model(
                    anchor_latent=anchor_lat,
                    current_latent=step_base_state,
                    history_latents=step_hist_lat if getattr(model, "uses_trajectory", True) else None,
                    history_progress=step_hist_prog if getattr(model, "uses_trajectory", True) else None,
                    history_valid_mask=step_hist_mask if getattr(model, "uses_trajectory", True) else None,
                    text_hidden_states=th_step if getattr(model, "uses_semantic", False) else None,
                    text_valid_mask=text_m if getattr(model, "uses_semantic", False) else None,
                    transition=coord_t,
                    mode="local",
                )["delta_local"]

                sl1_v = float(F.smooth_l1_loss(pred_d, tgt_delta, beta=0.05).item())
                p_n = float(torch.sqrt((pred_d * pred_d).sum() + eps * eps).item())
                t_n = float(torch.linalg.vector_norm(tgt_delta).item())
                item_sl1.append(sl1_v)

                hold_sl1_all.append(float(F.smooth_l1_loss(cur_lat, tgt_lat, beta=0.05).item()))
                if c3_eligible:
                    c3_d = core_v1.compute_frozen_c3_delta(
                        c3_cur_state,
                        c3_prev_state,
                        cur_ord=c3_cur_ord,
                        prev_ord=c3_prev_ord,
                        tgt_ord=t_ord,
                    )
                    c3_next = c3_cur_state + c3_d
                    c3_sl1_all.append(float(F.smooth_l1_loss(c3_next, tgt_lat, beta=0.05).item()))
                    c3_prev_state, c3_cur_state = c3_cur_state, c3_next
                    c3_prev_ord, c3_cur_ord = c3_cur_ord, t_ord
                if fit_mean_delta is not None:
                    fmd = fit_mean_delta.to(dev).view_as(tgt_delta)
                    fit_mean_sl1_all.append(float(F.smooth_l1_loss(fmd, tgt_delta, beta=0.05).item()))
                    if t_n > eps:
                        fmd_n = float(torch.sqrt((fmd * fmd).sum() + eps * eps).item())
                        fit_mean_cos_all.append(float(((fmd * tgt_delta).sum() / (fmd_n * t_n)).clamp(-1.0, 1.0).item()))

                if t_n <= 1e-4:
                    static_sl1_all.append(sl1_v)
                    static_pred_norm_all.append(float(torch.linalg.vector_norm(pred_d).item()))
                else:
                    t_stab = float(torch.sqrt((tgt_delta * tgt_delta).sum() + eps * eps).item())
                    cos_v = float(((pred_d * tgt_delta).sum() / (p_n * t_stab)).clamp(-1.0, 1.0).item())
                    mag_err_v = abs(math.log(p_n) - math.log(t_stab))
                    item_cos.append(cos_v)
                    item_mag_err.append(mag_err_v)

                if wrong_text_map is not None and vid in wrong_text_map and t_n > eps and getattr(model, "uses_semantic", False):
                    w_th, w_tm = wrong_text_map[vid]
                    w_pred = model(
                        anchor_latent=anchor_lat,
                        current_latent=step_base_state,
                        history_latents=step_hist_lat if getattr(model, "uses_trajectory", True) else None,
                        history_progress=step_hist_prog if getattr(model, "uses_trajectory", True) else None,
                        history_valid_mask=step_hist_mask if getattr(model, "uses_trajectory", True) else None,
                        text_hidden_states=w_th.to(dev),
                        text_valid_mask=w_tm.to(dev),
                        transition=coord_t,
                        mode="local",
                    )["delta_local"]
                    wp_n = float(torch.sqrt((w_pred * w_pred).sum() + eps * eps).item())
                    t_stab = float(torch.sqrt((tgt_delta * tgt_delta).sum() + eps * eps).item())
                    wrong_cos_all.append(float(((w_pred * tgt_delta).sum() / (wp_n * t_stab)).clamp(-1.0, 1.0).item()))

                if t_n > eps and getattr(model, "uses_semantic", False):
                    gf_th = _select_eval_text_tensor(
                        text_h,
                        text_m,
                        anchor_state=anchor_lat,
                        current_state=step_base_state,
                        apply_geofeedback=True,
                    )
                    gf_pred = model(
                        anchor_latent=anchor_lat,
                        current_latent=step_base_state,
                        history_latents=step_hist_lat if getattr(model, "uses_trajectory", True) else None,
                        history_progress=step_hist_prog if getattr(model, "uses_trajectory", True) else None,
                        history_valid_mask=step_hist_mask if getattr(model, "uses_trajectory", True) else None,
                        text_hidden_states=gf_th,
                        text_valid_mask=text_m,
                        transition=coord_t,
                        mode="local",
                    )["delta_local"]
                    gfp_n = float(torch.sqrt((gf_pred * gf_pred).sum() + eps * eps).item())
                    t_stab = float(torch.sqrt((tgt_delta * tgt_delta).sum() + eps * eps).item())
                    gf_cos_all.append(float(((gf_pred * tgt_delta).sum() / (gfp_n * t_stab)).clamp(-1.0, 1.0).item()))

                if not independent_rise_mode:
                    # Closed-loop causal rollout (never reveal future tgt_lat during causal eval)
                    cur_state = cur_state + pred_d
                    if k_idx + 1 < k_steps:
                        p_next = torch.tensor([float(t_ord) / float(denom)], dtype=torch.float32, device=dev)
                        hist_lat_step, hist_prog_step, hist_mask_step = t044._append_capped_history(
                            hist_lat_step, hist_prog_step, hist_mask_step, cur_state, p_next, history_cap=16
                        )

            mean_sl1_it = sum(item_sl1) / max(1, len(item_sl1))
            per_video_sl1.setdefault(vid, []).append(mean_sl1_it)
            by_k_sl1[str(k_steps)].append(mean_sl1_it)
            by_regime_sl1[regime].append(mean_sl1_it)
            if item_cos:
                mean_cos_it = sum(item_cos) / len(item_cos)
                per_video_cos.setdefault(vid, []).append(mean_cos_it)
                by_k_cos[str(k_steps)].append(mean_cos_it)
                by_regime_cos[regime].append(mean_cos_it)
            if item_mag_err:
                per_video_mag_ratio_err.setdefault(vid, []).append(sum(item_mag_err) / len(item_mag_err))

    vid_sl1 = {v: sum(vals) / len(vals) for v, vals in sorted(per_video_sl1.items())}
    vid_cos = {v: sum(vals) / len(vals) for v, vals in sorted(per_video_cos.items())}
    vid_mag = {v: sum(vals) / len(vals) for v, vals in sorted(per_video_mag_ratio_err.items())}

    return {
        "schema": T053_V2_CORE_SCHEMA,
        "independent_rise_mode": bool(independent_rise_mode),
        "apply_geofeedback_eval": bool(apply_geofeedback),
        "n_videos_evaluated": len(vid_sl1),
        "video_macro_sl1": (sum(vid_sl1.values()) / max(1, len(vid_sl1))),
        "video_macro_cos": (sum(vid_cos.values()) / max(1, len(vid_cos))) if vid_cos else 0.0,
        "video_macro_mag_log_err": (sum(vid_mag.values()) / max(1, len(vid_mag))) if vid_mag else 0.0,
        "per_video_sl1": vid_sl1,
        "per_video_cos": vid_cos,
        "per_video_mag_ratio_err": vid_mag,
        "by_k": {
            k: {
                "count": len(by_k_sl1[k]),
                "sl1_mean": (sum(by_k_sl1[k]) / len(by_k_sl1[k])) if by_k_sl1[k] else None,
                "cos_mean": (sum(by_k_cos[k]) / len(by_k_cos[k])) if by_k_cos[k] else None,
            }
            for k in ("1", "2", "4")
        },
        "by_history_regime": {
            rk: {
                "count": len(by_regime_sl1[rk]),
                "sl1_mean": (sum(by_regime_sl1[rk]) / len(by_regime_sl1[rk])) if by_regime_sl1[rk] else None,
                "cos_mean": (sum(by_regime_cos[rk]) / len(by_regime_cos[rk])) if by_regime_cos[rk] else None,
            }
            for rk in ("has_prev", "anchor_only")
        },
        "static_near_zero_strata": {
            "count": len(static_sl1_all),
            "sl1_mean": (sum(static_sl1_all) / len(static_sl1_all)) if static_sl1_all else None,
            "pred_norm_mean": (sum(static_pred_norm_all) / len(static_pred_norm_all)) if static_pred_norm_all else None,
        },
        "zero_step_exact_identity_max_abs_err": float(zero_step_max_abs_err),
        "hold_persistence_sl1_mean": (sum(hold_sl1_all) / max(1, len(hold_sl1_all))) if hold_sl1_all else None,
        "c3_legal_sl1_mean": (sum(c3_sl1_all) / max(1, len(c3_sl1_all))) if c3_sl1_all else None,
        "fit_mean_sl1_mean": (sum(fit_mean_sl1_all) / max(1, len(fit_mean_sl1_all))) if fit_mean_sl1_all else None,
        "fit_mean_cos_mean": (sum(fit_mean_cos_all) / max(1, len(fit_mean_cos_all))) if fit_mean_cos_all else None,
        "wrong_caption_cos_mean": (sum(wrong_cos_all) / max(1, len(wrong_cos_all))) if wrong_cos_all else None,
        "geofeedback_cos_mean": (sum(gf_cos_all) / max(1, len(gf_cos_all))) if gf_cos_all else None,
    }


def paired_video_bootstrap_b2000_rng17(
    arm_a_by_vid: Mapping[str, float],
    arm_b_by_vid: Mapping[str, float],
    *,
    n_boot: int = 2000,
    seed: int = 17,
) -> dict[str, Any]:
    """Deterministic paired video-level bootstrap matching T032 (np.random.default_rng(17) + linear percentile)."""
    import numpy as np

    common = sorted(set(arm_a_by_vid.keys()) & set(arm_b_by_vid.keys()))
    if not common:
        return {"n_videos": 0, "mean_diff_b_minus_a": None, "ci95_low": None, "ci95_high": None}
    diffs = np.asarray([float(arm_b_by_vid[v]) - float(arm_a_by_vid[v]) for v in common], dtype=np.float64)
    n = int(diffs.shape[0])
    obs = float(diffs.mean())
    rng = np.random.default_rng(int(seed))
    boot_idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diffs[boot_idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5], method="linear")
    return {
        "n_videos": n,
        "n_boot": int(n_boot),
        "rng_seed": int(seed),
        "rng_spec": "numpy.random.default_rng(17)_sorted_str_id_movi_linear_percentile",
        "mean_diff_b_minus_a": obs,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "positive_ci_lower_gt_0": bool(float(lo) > 0.0),
    }


def verify_t053_v2_execution_manifest(
    m_doc: Mapping[str, Any],
    *,
    cfg_raw: Mapping[str, Any],
    config_sha256: str,
    script_dir: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed exact-hash gate for STC-T053 V2 execution under EXISTING_SERVER_ZONE_POLICY_V1."""
    if not isinstance(m_doc, Mapping):
        raise T053ExecutionAuthError("EXECUTION_MANIFEST_MUST_BE_JSON_OBJECT")
    if str(m_doc.get("schema", "")) != T053_V2_EXECUTION_MANIFEST_SCHEMA:
        raise T053ExecutionAuthError(f"INVALID_EXECUTION_MANIFEST_SCHEMA:{m_doc.get('schema')!r}")
    if str(m_doc.get("authorization_policy", "")) != t044.AUTHORIZATION_POLICY:
        raise T053ExecutionAuthError("INVALID_AUTHORIZATION_POLICY")
    if str(m_doc.get("config_sha256", "")) != str(config_sha256):
        raise T053ExecutionAuthError("EXECUTION_MANIFEST_CONFIG_SHA_MISMATCH")

    # 5-partition split custody checks in manifest
    if not bool(m_doc.get("train364_dev50_released", False)):
        raise T053ExecutionAuthError("TRAIN364_DEV50_NOT_RELEASED")
    if bool(m_doc.get("reserve23_released", True)) or not bool(m_doc.get("reserve23_sealed", False)):
        raise T053ExecutionAuthError("RESERVE23_MUST_REMAIN_SEALED")
    if bool(m_doc.get("heldout50_released", False)):
        raise T053ExecutionAuthError("HELDOUT50_MUST_REMAIN_SEALED")
    if not bool(m_doc.get("excluded13_sealed", False)):
        raise T053ExecutionAuthError("EXCLUDED13_MUST_REMAIN_SEALED")

    # Inactive features must stay disabled in manifest
    if bool(m_doc.get("secondary_compatibility_profile_active", True)):
        raise T053ExecutionAuthError("SECONDARY_COMPATIBILITY_PROFILE_MUST_BE_INACTIVE")
    if bool(m_doc.get("geofeedback_training_active", True)):
        raise T053ExecutionAuthError("GEOFEEDBACK_TRAINING_MUST_BE_INACTIVE")
    if bool(m_doc.get("optional_stage3_active", True)):
        raise T053ExecutionAuthError("OPTIONAL_STAGE3_MUST_BE_INACTIVE")

    nonce = str(m_doc.get("nonce", "")).strip()
    if len(nonce) < 8 or nonce.upper() in _PLACEHOLDER_STRINGS or nonce.startswith("REPLACE_WITH_"):
        raise T053ExecutionAuthError("EXECUTION_MANIFEST_NONCE_INVALID")
    signoff_id = str(m_doc.get("owner_signoff_id", "")).strip()
    if len(signoff_id) < 4 or signoff_id.upper() in _PLACEHOLDER_STRINGS or signoff_id.startswith("PENDING_"):
        raise T053ExecutionAuthError("EXECUTION_MANIFEST_OWNER_SIGNOFF_INVALID")

    sdir = Path(script_dir) if script_dir is not None else SCRIPT_DIR
    live_shas = {
        "t032_core": sha256_file(sdir / "stc_stage_a_t032_v3_ladder_core_v1.py"),
        "t044_core": sha256_file(sdir / "stc_stage_a_t044_unified_trainer_core_v2_2.py"),
        "t053_core_v2": sha256_file(sdir / "stc_stage_a_t053_full_trainer_core_v2.py"),
        "t053_runner_v2": sha256_file(sdir / "stc_stage_a_t053_full_trainer_runner_v2.py"),
    }
    cfg_pins = cfg_raw.get("pinned_script_sha256s", {})
    man_pins = m_doc.get("pinned_script_sha256s", {})
    if not isinstance(man_pins, Mapping):
        raise T053ExecutionAuthError("MANIFEST_PINNED_SCRIPT_SHA256S_MISSING")
    for key, live_digest in live_shas.items():
        if str(cfg_pins.get(key, "")) != live_digest:
            raise T053ExecutionAuthError(f"CONFIG_PINNED_SHA_MISMATCH:{key}")
        if str(man_pins.get(key, "")) != live_digest:
            raise T053ExecutionAuthError(f"MANIFEST_PINNED_SHA_MISMATCH:{key}")

    cfg_sched_pins = cfg_raw.get("pinned_schedule_sha256s", {})
    man_sched_pins = m_doc.get("pinned_schedule_sha256s", {})
    if not isinstance(cfg_sched_pins, Mapping) or not isinstance(man_sched_pins, Mapping):
        raise T053ExecutionAuthError("PINNED_SCHEDULE_SHA256S_MISSING")
    if dict(man_sched_pins) != dict(cfg_sched_pins):
        raise T053ExecutionAuthError("MANIFEST_SCHEDULE_SHA_MISMATCH")

    return {
        "authorized": True,
        "schema": T053_V2_EXECUTION_MANIFEST_SCHEMA,
        "config_sha256": str(config_sha256),
        "nonce_sha256": hashlib.sha256(nonce.encode("utf-8")).hexdigest(),
        "owner_signoff_id": signoff_id,
        "live_script_sha256s": live_shas,
        "reserve23_sealed": True,
        "heldout50_sealed": True,
        "excluded13_sealed": True,
    }


def compute_t053_v2_resource_and_thermal_budget(
    cfg: T053V2TrainerConfig,
    *,
    schedule_summaries: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build matched TRAIN364 accounting, magnitude-loss amendment spec, and T044 v2.2 thermal limits."""
    per_arm_updates = int(cfg.stage1_updates) + int(cfg.stage2_updates)
    per_seed_total_updates = int(cfg.stage1_updates) + len(cfg.arms) * int(cfg.stage2_updates)
    total_logical_updates = len(cfg.seeds) * per_seed_total_updates
    total_item_exposures = total_logical_updates * int(cfg.batch_size)
    per_arm_item_exposures = per_arm_updates * int(cfg.batch_size)
    s2_k_sum = sum((1, 1, 2, 4)[i % 4] for i in range(int(cfg.stage2_updates)))
    per_arm_transitions = (int(cfg.stage1_updates) + s2_k_sum) * int(cfg.batch_size)

    return {
        "schema": T053_V2_CORE_SCHEMA,
        "legal_train_partition": "TRAIN364",
        "legal_train_video_count": 364,
        "reserve23_sealed": True,
        "heldout50_sealed": True,
        "excluded13_sealed": True,
        "precision_policy": cfg.precision_policy,
        "frozen_primary_experiment": {
            "arch_variant": cfg.arch_variant,
            "arms": list(cfg.arms.keys()),
            "seeds": list(cfg.seeds),
            "shared_stage1_per_seed": cfg.shared_stage1_per_seed,
            "secondary_compatibility_profile_active": False,
            "geofeedback_training_active": False,
            "optional_stage3_active": False,
            "stage1_updates_per_seed_shared": cfg.stage1_updates,
            "stage2_updates_per_arm_seed": cfg.stage2_updates,
            "stage3_updates": 0,
            "total_logical_updates_per_arm_seed": per_arm_updates,
            "total_logical_updates_per_seed_across_2_arms": per_seed_total_updates,
            "total_logical_updates_3seeds_2arms_shared_s1": total_logical_updates,
            "batch_item_exposures_per_arm_seed": per_arm_item_exposures,
            "total_batch_item_exposures_3seeds_shared_s1": total_item_exposures,
            "supervised_transitions_per_arm_seed": per_arm_transitions,
            "eval_interval_updates": cfg.eval_interval_updates,
            "checkpoint_interval_updates": cfg.checkpoint_interval_updates,
            "component_grad_telemetry_interval": cfg.component_grad_telemetry_interval,
        },
        "matched_exposure_accounting": {
            "schedule_source": schedule_summaries or {},
            "physical_accounting_caveat": (
                "Stage 1 (512 updates x 32 batch = 16,384 item exposures / 16,384 supervised k=1 transitions) "
                "runs once per seed and checkpoints identically into both Arm A and Arm B before AdamW state reset. "
                "Stage 2 (3,584 updates x 32 batch = 114,688 item exposures / 229,376 supervised transitions under "
                "exact deterministic k-pattern (1,1,2,4)) draws identical video-ordinal schedules for Arm A and Arm B "
                "per seed; only loss objective differs. Across 3 seeds x 2 arms with shared Stage 1, total executed "
                "updates equal 3 x (512 + 2 x 3,584) = 23,040 logical updates (737,280 batch-item exposures)."
            ),
        },
        "magnitude_loss_amendment_spec": {
            "arm_b_formula": "L_mag = ((log(||d_hat||_eps) - log(||d||_eps))**2), eps=1e-6, weight=0.10",
            "mask_policy": "target_norm > 1e-6 ONLY (prediction norm is never thresholded)",
            "analytical_behavior": (
                "Gradient wrt log-norm ratio is 2*(log(||d_hat||_eps) - log(||d||_eps)) / ||d_hat||_eps along u_hat. "
                "Vanishes smoothly quadratically as ||d_hat|| -> ||d|| while retaining inverse-norm scaling when "
                "predicted delta collapses below target scale; bounded in practice by target > 1e-6 masking, "
                "eps=1e-6 floor, component gradient telemetry every 64 updates, and AdamW global clip_grad_norm=1.0."
            ),
            "component_grad_telemetry_interval": cfg.component_grad_telemetry_interval,
            "clip_grad_norm": cfg.clip_grad_norm,
        },
        "hardware_and_thermal_profile": dict(cfg.hardware_and_thermal_profile),
        "dev_evaluation_cadence": {
            "periodic_interval_updates": cfg.eval_interval_updates,
            "endpoint_update": per_arm_updates,
            "stage2_checkpoints_u": [512 + k * cfg.eval_interval_updates for k in range(1, (cfg.stage2_updates // cfg.eval_interval_updates) + 1)],
            "controls": [
                "HOLD_persistence",
                "C3_legal_observed_proxy",
                "Fit_mean_delta",
                "wrong_caption_swap",
                "zero_step_exact_identity",
                "independent_rise_diagnostic",
                "geofeedback_eval_diagnostic",
            ],
            "paired_bootstrap": "B=2000, numpy.random.default_rng(17), sorted id_movi, linear percentile",
        },
    }
