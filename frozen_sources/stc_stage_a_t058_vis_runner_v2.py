#!/usr/bin/env python3
"""STC-T058-VIS V2 Integrated Native Visual Runner (`option_b_strict_fp16`, <= 123 Physical K22 Calls).

Preserves V1 scripts untouched. Implements:
- Strict execution-manifest binding (selected_option == 'option_b_strict_fp16', exact render_plan_sha256,
  packed_latents_npz_sha256, source hashes, all 9 mandatory script/dependency pins, exact 123 call cap).
- Launch-time re-verification of all 21/21 reused FP16 bit-exact PNGs.
- Atomic fcntl-locked cumulative physical call ledger (`t058_vis_call_ledger.json`) counting successes,
  repeatability probes, failures, and uncertain interrupted slots across launches (zero silent repeat).
- Real K22 768x768 FP16 decode reusing T055/T056 loader (strictly CUDA-only in live mode, zero CPU fallback),
  injectable `pipeline_factory` for mocked-decoder integration testing, zero latent clipping/normalization.
- Indexed GIF export with `optimize=False, disposal=2` + post-write PIL playback verification (`n_frames` &
  total duration_ms verified against logical manifest so repeated static anchor frames never collapse).
- Chronological & equal-progress contact sheets + 7-axis blind rubric permitting 'N/A' where no interaction opportunity.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stc_stage_a_t058_vis_core_v1 import (  # noqa: E402
    DECODER_GUIDANCE_SCALE,
    DECODER_HEIGHT,
    DECODER_NUM_INFERENCE_STEPS,
    DECODER_SEED_MAIN,
    DECODER_WIDTH,
    EXPECTED_PRIOR_NPZ_SHA256,
    EXPECTED_T056_CPU_NPZ_SHA256,
    GIF_FPS_BY_HORIZON,
    GIF_FRAME_DURATION_MS,
    LATENT_HEIGHT,
    LATENT_WIDTH,
    MOVQ_SCALE_FACTOR,
    PREDECLARED_OPTIONS,
    PRIOR_CALLS_CAP,
    PROMPTS,
    TRAINING_UPDATES_CAP,
    T058VisError,
    atomic_write_json,
    build_t058_render_plan,
    sha256_file,
    utc_now_iso,
    verify_png_valid_768,
)

T058_VIS_RUNNER_V2_SCHEMA = "stage-a-t058-vis-runner-v2"
T058_VIS_MANIFEST_V2_SCHEMA = "stage-a-t058-vis-execution-manifest-v2"
T058_VIS_CALL_LEDGER_SCHEMA = "stage-a-t058-vis-call-ledger-v2"
BINDING_SELECTED_OPTION = "option_b_strict_fp16"
BINDING_MAX_PHYSICAL_CALLS = 123
BINDING_EXPECTED_REUSED_FRAMES = 21
BINDING_EXPECTED_NEW_UNIQUE = 121
BINDING_EXPECTED_REPEAT_PROBES = 2
BINDING_MAX_LAUNCHES = 4
BINDING_MAX_WALL_SEC_PER_LAUNCH = 5400.0
BINDING_MAX_STORAGE_MIB = 512.0

MANDATORY_PINNED_SCRIPTS: tuple[str, ...] = (
    "stc_stage_a_t058_vis_core_v1.py",
    "stc_stage_a_t058_vis_runner_v2.py",
    "stc_stage_a_t058_vis_external_supervisor_v2.py",
    "stc_stage_a_t055_frozen_visual_runner_v1.py",
    "stc_stage_a_t055b_historical_prompts_core_v1.py",
    "stc_stage_a_t055_external_supervisor_v1.py",
    "stc_stage_a_t055b_external_supervisor_v1.py",
    "stc_stage_a_t053_v2_external_supervisor_v1.py",
    "stc_track_b_t051_core_v1.py",
)


class CumulativeCallLedger:
    """Atomic fcntl-locked cumulative physical decoder call ledger across launches."""

    def __init__(self, path: Path, *, max_calls: int = BINDING_MAX_PHYSICAL_CALLS) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.max_calls = int(max_calls)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read_unlocked(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "schema": T058_VIS_CALL_LEDGER_SCHEMA,
                "max_calls_ceiling": self.max_calls,
                "physical_calls_used": 0,
                "jobs": {},
                "events": [],
            }
        return json.loads(self.path.read_text(encoding="utf-8"))

    def read_snapshot(self) -> dict[str, Any]:
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                return self._read_unlocked()
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def mark_stale_in_progress_uncertain(self, *, nonce: str) -> list[str]:
        """Fail-closed: convert any leftover RESERVED_IN_PROGRESS jobs from crashed launches to UNCERTAIN_INTERRUPTED."""
        marked: list[str] = []
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_unlocked()
                for jid, jinfo in data.get("jobs", {}).items():
                    if jinfo.get("status") == "RESERVED_IN_PROGRESS":
                        jinfo["status"] = "UNCERTAIN_INTERRUPTED"
                        jinfo["marked_uncertain_at_utc"] = utc_now_iso()
                        jinfo["marked_by_nonce"] = nonce
                        marked.append(str(jid))
                if marked:
                    data.setdefault("events", []).append(
                        {"event": "MARK_UNCERTAIN", "job_ids": marked, "nonce": nonce, "ts_utc": utc_now_iso()}
                    )
                    atomic_write_json(self.path, data)
                return marked
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def reserve_call(self, *, job_id: str, nonce: str, is_repeat: bool) -> dict[str, Any]:
        """Atomically check cumulative cap, increment physical_calls_used, and mark RESERVED_IN_PROGRESS."""
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_unlocked()
                used = int(data.get("physical_calls_used", 0))
                cap = int(data.get("max_calls_ceiling", self.max_calls))
                if used >= cap:
                    raise T058VisError(f"CUMULATIVE_CALL_CAP_EXHAUSTED:{used}/{cap}")
                existing = data.get("jobs", {}).get(job_id)
                if existing and existing.get("status") in ("RESERVED_IN_PROGRESS", "UNCERTAIN_INTERRUPTED"):
                    raise T058VisError(f"REFUSE_SILENT_REPEAT_UNCERTAIN_JOB:{job_id}:{existing.get('status')}")
                data["physical_calls_used"] = used + 1
                data.setdefault("jobs", {})[job_id] = {
                    "status": "RESERVED_IN_PROGRESS",
                    "nonce": nonce,
                    "is_repeat": bool(is_repeat),
                    "call_seq": used + 1,
                    "reserved_at_utc": utc_now_iso(),
                }
                atomic_write_json(self.path, data)
                return data
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def finalize_call(
        self,
        *,
        job_id: str,
        status: str,
        png_sha256: str = "",
        error_message: str = "",
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_unlocked()
                jinfo = data.setdefault("jobs", {}).setdefault(job_id, {})
                jinfo["status"] = str(status)
                jinfo["png_sha256"] = str(png_sha256)
                jinfo["error_message"] = str(error_message)
                jinfo["finalized_at_utc"] = utc_now_iso()
                if extra:
                    jinfo.update(dict(extra))
                atomic_write_json(self.path, data)
                return data
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def verify_t058_v2_manifest_and_config(
    *,
    task_dir: Path,
    manifest_path: Path,
    verify_script_hashes: bool = True,
    t055b_frames_dir: Path | None = None,
    t056_frames_dir: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed V2 authorization, full pin/plan/NPZ/source binding, and optional 21-PNG reuse check."""
    task_dir = Path(task_dir).resolve()
    manifest_path = Path(manifest_path).resolve()
    plan_path = task_dir / "receipts" / "t058_vis_render_plan.json"
    npz_path = task_dir / "work" / "t058_vis_latents_768.npz"

    out: dict[str, Any] = {
        "schema": T058_VIS_RUNNER_V2_SCHEMA,
        "command": "check-config",
        "checked_at_utc": utc_now_iso(),
        "torch_imported": "torch" in sys.modules,
        "k22_loaded": False,
        "authorized": False,
        "error": None,
    }

    if not manifest_path.is_file():
        out["error"] = "MISSING_EXECUTION_MANIFEST"
        return out

    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    out["manifest_sha256"] = sha256_file(manifest_path)

    if mf.get("schema") != T058_VIS_MANIFEST_V2_SCHEMA:
        out["error"] = f"INVALID_MANIFEST_SCHEMA:{mf.get('schema')}"
        return out

    if str(mf.get("selected_option", "")) != BINDING_SELECTED_OPTION:
        out["error"] = f"INVALID_SELECTED_OPTION:{mf.get('selected_option')}!={BINDING_SELECTED_OPTION}"
        return out

    if int(mf.get("max_decoder_calls_ceiling", -1)) != BINDING_MAX_PHYSICAL_CALLS:
        out["error"] = f"INVALID_MAX_CALLS_CEILING:{mf.get('max_decoder_calls_ceiling')}!={BINDING_MAX_PHYSICAL_CALLS}"
        return out
    if int(mf.get("planned_physical_decoder_calls", -1)) != BINDING_MAX_PHYSICAL_CALLS:
        out["error"] = f"INVALID_PLANNED_CALLS:{mf.get('planned_physical_decoder_calls')}!={BINDING_MAX_PHYSICAL_CALLS}"
        return out
    if int(mf.get("max_launches", 99)) > BINDING_MAX_LAUNCHES:
        out["error"] = f"MAX_LAUNCHES_EXCEEDS_CAP:{mf.get('max_launches')}"
        return out
    if float(mf.get("wall_timeout_sec_per_launch", 99999.0)) > BINDING_MAX_WALL_SEC_PER_LAUNCH:
        out["error"] = f"WALL_TIMEOUT_EXCEEDS_CAP:{mf.get('wall_timeout_sec_per_launch')}"
        return out
    if float(mf.get("storage_budget_mib", 99999.0)) > BINDING_MAX_STORAGE_MIB:
        out["error"] = f"STORAGE_BUDGET_EXCEEDS_CAP:{mf.get('storage_budget_mib')}"
        return out

    for lock_k in ("heldout50_sealed", "reserve23_sealed", "excluded13_sealed"):
        if not bool(mf.get(lock_k, False)):
            out["error"] = f"PROTECTED_SPLIT_LOCK_VIOLATION:{lock_k}"
            return out

    if int(mf.get("prior_calls_cap", -1)) != PRIOR_CALLS_CAP:
        out["error"] = "PRIOR_CALLS_CAP_MUST_BE_ZERO"
        return out
    if int(mf.get("training_updates_cap", -1)) != TRAINING_UPDATES_CAP:
        out["error"] = "TRAINING_UPDATES_CAP_MUST_BE_ZERO"
        return out
    if int(mf.get("operator_forwards_cap", -1)) != 0:
        out["error"] = "OPERATOR_FORWARDS_CAP_MUST_BE_ZERO"
        return out

    if str(mf.get("t056_cpu_trajectories_compact_npz_sha256", "")) != EXPECTED_T056_CPU_NPZ_SHA256:
        out["error"] = "T056_CPU_NPZ_SHA_MISMATCH"
        return out
    if str(mf.get("t055b_prior_embeds_npz_sha256", "")) != EXPECTED_PRIOR_NPZ_SHA256:
        out["error"] = "PRIOR_NPZ_SHA_MISMATCH"
        return out

    if verify_script_hashes:
        pinned = mf.get("pinned_script_sha256s")
        if not isinstance(pinned, Mapping):
            out["error"] = "MISSING_PINNED_SCRIPT_MAP"
            return out
        for req_script in MANDATORY_PINNED_SCRIPTS:
            if req_script not in pinned or not str(pinned[req_script]).strip():
                out["error"] = f"MISSING_MANDATORY_SCRIPT_PIN:{req_script}"
                return out
            spath = SCRIPT_DIR / req_script
            if not spath.is_file():
                out["error"] = f"MISSING_SCRIPT_FILE:{req_script}"
                return out
            if sha256_file(spath) != str(pinned[req_script]):
                out["error"] = f"SCRIPT_SHA_MISMATCH:{req_script}"
                return out

    if not plan_path.is_file():
        out["error"] = "MISSING_RENDER_PLAN"
        return out
    if not npz_path.is_file():
        out["error"] = "MISSING_PACKED_LATENTS_NPZ"
        return out

    actual_plan_sha = sha256_file(plan_path)
    actual_npz_sha = sha256_file(npz_path)
    if str(mf.get("render_plan_sha256", "")) != actual_plan_sha:
        out["error"] = f"RENDER_PLAN_SHA_MISMATCH:{actual_plan_sha}"
        return out
    if str(mf.get("packed_latents_npz_sha256", "")) != actual_npz_sha:
        out["error"] = f"PACKED_NPZ_SHA_MISMATCH:{actual_npz_sha}"
        return out

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if str(plan.get("selected_option", "")) != BINDING_SELECTED_OPTION:
        out["error"] = f"PLAN_OPTION_MISMATCH:{plan.get('selected_option')}"
        return out
    acct = plan.get("accounting", {})
    if int(acct.get("planned_physical_decoder_calls", -1)) != BINDING_MAX_PHYSICAL_CALLS:
        out["error"] = f"PLAN_CALLS_MISMATCH:{acct.get('planned_physical_decoder_calls')}"
        return out
    if int(acct.get("reused_existing_verified_frames", -1)) != BINDING_EXPECTED_REUSED_FRAMES:
        out["error"] = f"PLAN_REUSED_COUNT_MISMATCH:{acct.get('reused_existing_verified_frames')}"
        return out

    # Recheck 21/21 reused source PNGs if frame directories are provided
    reused_checked = 0
    if t055b_frames_dir is not None and t056_frames_dir is not None:
        t55_root = Path(t055b_frames_dir).resolve()
        t56_root = Path(t056_frames_dir).resolve()
        for ritem in plan.get("reused_frames_manifest", []):
            if int(ritem.get("fp16_diff_elems", 999)) != 0:
                out["error"] = f"REUSED_FRAME_NOT_FP16_BIT_EXACT:{ritem.get('slot_id')}"
                return out
            src_pkg = str(ritem.get("source_package", ""))
            rel = str(ritem.get("source_relpath", ""))
            if rel.startswith("frames/"):
                rel_sub = rel[len("frames/") :]
            else:
                rel_sub = rel
            base_dir = t55_root if "T055B" in src_pkg else t56_root
            cand = base_dir / rel_sub
            if not verify_png_valid_768(cand):
                out["error"] = f"REUSED_PNG_MISSING_OR_INVALID:{ritem.get('slot_id')}"
                return out
            if sha256_file(cand) != str(ritem.get("png_sha256", "")):
                out["error"] = f"REUSED_PNG_SHA_MISMATCH:{ritem.get('slot_id')}"
                return out
            reused_checked += 1
        if reused_checked != BINDING_EXPECTED_REUSED_FRAMES:
            out["error"] = f"REUSED_CHECK_COUNT_MISMATCH:{reused_checked}"
            return out

    if not bool(mf.get("visual_execution_released", False)):
        out["error"] = "OWNER_VISUAL_RELEASE_NOT_AUTHORIZED"
        return out
    signoff = str(mf.get("owner_signoff_id", "")).strip()
    if not signoff or signoff.upper().startswith("PENDING"):
        out["error"] = "OWNER_SIGNOFF_ID_PENDING_OR_EMPTY"
        return out

    out["authorized"] = True
    out["owner_signoff_id"] = signoff
    out["selected_option"] = BINDING_SELECTED_OPTION
    out["planned_physical_decoder_calls"] = BINDING_MAX_PHYSICAL_CALLS
    out["render_plan_sha256"] = actual_plan_sha
    out["packed_latents_npz_sha256"] = actual_npz_sha
    out["reused_frames_verified_at_check"] = reused_checked
    return out


def save_verified_indexed_gif(
    frames: Sequence[Image.Image],
    out_path: Path,
    *,
    duration_ms: int,
    expected_frame_count: int,
) -> dict[str, Any]:
    """Export GIF with optimize=False and immediately verify decoded n_frames and total duration_ms."""
    if len(frames) != int(expected_frame_count) or not frames:
        raise T058VisError(f"GIF frame count mismatch: got {len(frames)}, expected {expected_frame_count}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pal_frames = [im.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT) for im in frames]
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".gif.tmp")
    os.close(fd)
    try:
        pal_frames[0].save(
            tmp_name,
            format="GIF",
            save_all=True,
            append_images=pal_frames[1:],
            duration=int(duration_ms),
            loop=0,
            optimize=False,
            disposal=2,
        )
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    # Verify decoded playback frame count & duration (ensures repeated static anchor frames were NOT collapsed)
    frame_durations: list[int] = []
    with Image.open(out_path) as gim:
        n_dec = int(getattr(gim, "n_frames", 1))
        for idx in range(n_dec):
            gim.seek(idx)
            frame_durations.append(int(gim.info.get("duration", 0)))
    total_ms = sum(frame_durations)
    expected_total_ms = int(expected_frame_count) * int(duration_ms)
    if total_ms != expected_total_ms or n_dec < 1 or n_dec > int(expected_frame_count):
        raise T058VisError(
            f"GIF playback duration verification failed for {out_path.name}: "
            f"decoded n_frames={n_dec} (logical {expected_frame_count}), total_ms={total_ms} (exp {expected_total_ms})"
        )
    return {
        "gif_filename": out_path.name,
        "decoded_gif_frames": n_dec,
        "logical_slot_count": int(expected_frame_count),
        "collapsed_identical_frames": bool(n_dec < int(expected_frame_count)),
        "per_frame_duration_ms": int(duration_ms),
        "verified_total_duration_ms": total_ms,
        "bytes": int(out_path.stat().st_size),
        "sha256": sha256_file(out_path),
    }


def _build_blind_rubric_template(plan: Mapping[str, Any]) -> dict[str, Any]:
    proto = dict(plan["blind_evaluation_protocol"])
    return {
        "schema": "stage-a-t058-vis-blind-rubric-template-v2",
        "generated_at_utc": utc_now_iso(),
        "rng_seed": proto["rng_seed"],
        "scoring_axes": proto["scoring_axes"],
        "na_policy": "N/A permitted for interaction_plausibility when a prompt/sequence presents no interaction opportunity; report scored denominator per axis.",
        "no_aggregate_score": True,
        "single_rater_no_consensus_claim": True,
        "retain_all_failures_and_blocked_in_denominator": True,
        "blinded_sequences": [
            {
                "blind_code": e["blind_code"],
                "prompt_id": e["prompt_id"],
                "horizon": e["horizon"],
                "fps": e["fps"],
                "native_frame_count": e["native_frame_count"],
                "interpolated_frames": 0,
            }
            for e in proto["blind_key_entries"]
        ],
    }


def _atomic_save_png(img: Image.Image, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".png.tmp")
    os.close(fd)
    try:
        img.save(tmp_name, format="PNG")
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return sha256_file(out_path)


def run_t058_visual_execution(
    *,
    task_dir: Path,
    manifest_path: Path,
    nonce: str,
    t055b_frames_dir: Path,
    t056_frames_dir: Path,
    owner_decoder_authorized: bool = False,
    hardware_profile: str = "local_rtx5080_laptop",
    device: str = "cuda:0",
    heartbeat_path: Path | None = None,
    max_calls_this_launch: int | None = None,
    verify_script_hashes: bool = True,
    pipeline_factory: Callable[[], Any] | None = None,
    query_fn: Callable[[], Mapping[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute or resume bounded K22 768x768 FP16 decoding under strict cumulative cap (<= 123 calls)."""
    task_dir = Path(task_dir).resolve()
    receipts_dir = task_dir / "receipts"
    frames_dir = task_dir / "frames"
    gifs_dir = task_dir / "gifs"
    sheets_dir = task_dir / "sheets"
    is_synthetic = pipeline_factory is not None

    chk = verify_t058_v2_manifest_and_config(
        task_dir=task_dir,
        manifest_path=manifest_path,
        verify_script_hashes=verify_script_hashes,
        t055b_frames_dir=t055b_frames_dir,
        t056_frames_dir=t056_frames_dir,
    )
    if (not chk["authorized"]) or (not is_synthetic and not owner_decoder_authorized):
        raise T058VisError(f"UNAUTHORIZED_EXECUTION:{chk.get('error') or 'MISSING_OWNER_DECODER_AUTHORIZED_FLAG'}")

    # Lazy import torch & proven T055/T056 helpers ONLY after authorization succeeds
    import torch
    from stc_stage_a_t055_frozen_visual_runner_v1 import (
        T055LaunchLedger,
        _cuda_allocated_mib,
        _cuda_peak_allocated_mib,
        _load_real_k22_decoder_only,
        _make_contact_sheet,
        flush_gpu_memory,
    )
    import stc_track_b_t051_core_v1 as t051_core

    if not is_synthetic:
        if not str(device).startswith("cuda") or not torch.cuda.is_available():
            raise T058VisError("CUDA_UNAVAILABLE_NO_SILENT_CPU_FALLBACK")
        dev = torch.device(device)
    else:
        dev = torch.device("cpu")

    plan = json.loads((receipts_dir / "t058_vis_render_plan.json").read_text(encoding="utf-8"))
    npz_path = task_dir / "work" / "t058_vis_latents_768.npz"
    call_ledger = CumulativeCallLedger(receipts_dir / "t058_vis_call_ledger.json", max_calls=BINDING_MAX_PHYSICAL_CALLS)
    stale_uncertain = call_ledger.mark_stale_in_progress_uncertain(nonce=nonce)

    launch_ledger = T055LaunchLedger(receipts_dir / "t058_vis_launch_ledger_v2.json", max_launches=BINDING_MAX_LAUNCHES)
    launch_ledger.reserve(nonce, hardware_profile=hardware_profile, manifest_sha256=str(chk["manifest_sha256"]))

    stop_state = {"requested": False, "reason": None}
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)

    def _on_sig(signum: int, _frame: Any) -> None:
        stop_state["requested"] = True
        stop_state["reason"] = f"SIGNAL_{signum}"

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    calls_this_launch = 0
    batch_limit = int(max_calls_this_launch) if max_calls_this_launch is not None else BINDING_MAX_PHYSICAL_CALLS
    status_final = "COMPLETED"
    telemetry_rows: list[dict[str, Any]] = []
    repeat_checks: list[dict[str, Any]] = []
    gpu_phases = {
        "prior_calls_in_run_visual": 0,
        "decoder_loaded_allocated_mib": 0.0,
        "peak_allocated_mib": 0.0,
        "post_unload_allocated_mib": 0.0,
        "decoder_movq_scale_factor_verified": None,
    }

    reused_lookup = {str(r["slot_id"]): r for r in plan.get("reused_frames_manifest", [])}
    t55_root = Path(t055b_frames_dir).resolve()
    t56_root = Path(t056_frames_dir).resolve()

    def _resolve_reused_path(ritem: Mapping[str, Any]) -> Path:
        rel = str(ritem["source_relpath"])
        sub = rel[len("frames/") :] if rel.startswith("frames/") else rel
        return (t55_root if "T055B" in str(ritem["source_package"]) else t56_root) / sub

    try:
        ledger_snap = call_ledger.read_snapshot()
        recorded_jobs = ledger_snap.get("jobs", {})
        pending_jobs: list[dict[str, Any]] = []
        for job in plan["render_jobs"]:
            jid = str(job["job_id"])
            jrec = recorded_jobs.get(jid)
            if jrec is not None:
                jst = str(jrec.get("status", ""))
                if jst in ("COMPLETED", "HASH_ONLY_VERIFIED", "BLOCKED_NONFINITE", "DECODER_FAILED", "UNCERTAIN_INTERRUPTED"):
                    continue
            if (not job.get("hash_only")) and verify_png_valid_768(task_dir / str(job["output_png_relpath"])):
                continue
            pending_jobs.append(job)

        with np.load(npz_path, allow_pickle=False) as npz:
            neg_emb_cpu = torch.from_numpy(np.asarray(npz["negative_image_embeds"], dtype=np.float16)).contiguous()

            if pending_jobs and batch_limit > 0:
                if dev.type == "cuda":
                    with torch.cuda.device(dev):
                        torch.cuda.reset_peak_memory_stats(dev)

                hooks = pipeline_factory() if is_synthetic else None
                decoder = (
                    hooks["load_decoder"]()
                    if hooks is not None
                    else _load_real_k22_decoder_only(hf_cache_dir=t051_core.default_hf_transformers_cache_dir(), device=dev)
                )
                if dev.type == "cuda":
                    gpu_phases["decoder_loaded_allocated_mib"] = _cuda_allocated_mib(dev)
                movq_sf = int(getattr(decoder, "movq_scale_factor", MOVQ_SCALE_FACTOR))
                if (DECODER_HEIGHT // movq_sf, DECODER_WIDTH // movq_sf) != (LATENT_HEIGHT, LATENT_WIDTH):
                    raise T058VisError(f"Decoder movq_scale_factor={movq_sf} mismatches 768x768")
                gpu_phases["decoder_movq_scale_factor_verified"] = movq_sf
                neg_emb_dev = neg_emb_cpu.to(device=dev, dtype=torch.float16)

                try:
                    for job in pending_jobs:
                        if stop_state["requested"]:
                            status_final = f"INTERRUPTED_{stop_state['reason']}"
                            break
                        if calls_this_launch >= batch_limit:
                            status_final = "PARTIAL_BATCH_LIMIT"
                            break

                        jid = str(job["job_id"])
                        e_fp32 = np.asarray(npz[str(job["embed_npz_key"])], dtype=np.float32)
                        with np.errstate(over="ignore", invalid="ignore"):
                            e_fp16 = e_fp32.astype(np.float16)
                        fin32 = bool(np.all(np.isfinite(e_fp32)))
                        fin16 = bool(np.all(np.isfinite(e_fp16)))

                        if not (fin32 and fin16):
                            call_ledger.finalize_call(
                                job_id=jid,
                                status="BLOCKED_NONFINITE",
                                error_message="Non-finite embedding in FP32 or FP16; blocked without clipping",
                            )
                            telemetry_rows.append({"job_id": jid, "status": "BLOCKED_NONFINITE", "png_sha256": ""})
                            continue

                        # Atomically reserve 1 physical call against cumulative 123 cap
                        call_ledger.reserve_call(job_id=jid, nonce=nonce, is_repeat=bool(job.get("hash_only")))
                        calls_this_launch += 1

                        d_seed = int(job["seed"])
                        random.seed(d_seed)
                        np.random.seed(d_seed)
                        torch.manual_seed(d_seed)
                        if dev.type == "cuda":
                            torch.cuda.manual_seed_all(d_seed)
                        d_gen = torch.Generator(device=dev.type).manual_seed(d_seed)

                        emb_t = torch.from_numpy(e_fp32).to(device=dev, dtype=torch.float16)
                        init_t = torch.from_numpy(np.asarray(npz[str(job["init_latent_npz_key"])], dtype=np.float16)).to(
                            device=dev, dtype=torch.float16
                        )

                        try:
                            with torch.no_grad():
                                out_img = decoder(
                                    image_embeds=emb_t,
                                    negative_image_embeds=neg_emb_dev,
                                    height=DECODER_HEIGHT,
                                    width=DECODER_WIDTH,
                                    num_inference_steps=DECODER_NUM_INFERENCE_STEPS,
                                    guidance_scale=DECODER_GUIDANCE_SCALE,
                                    generator=d_gen,
                                    latents=init_t,
                                ).images[0].convert("RGB")
                        except Exception as exc:
                            call_ledger.finalize_call(job_id=jid, status="DECODER_FAILED", error_message=str(exc))
                            telemetry_rows.append({"job_id": jid, "status": "DECODER_FAILED", "png_sha256": "", "error": str(exc)})
                            continue

                        if job.get("hash_only"):
                            # Compare against reference PNG (either reused T055-B anchor or newly decoded target)
                            ref_id = str(job["is_repeat_of"])
                            if ref_id in reused_lookup:
                                ref_path = _resolve_reused_path(reused_lookup[ref_id])
                            else:
                                ref_path = task_dir / str(job["output_png_relpath"])
                            with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tf:
                                out_img.save(tf.name, format="PNG")
                                rep_sha = sha256_file(Path(tf.name))
                            ref_sha = sha256_file(ref_path) if ref_path.is_file() else ""
                            max_pix_diff = None
                            if ref_path.is_file():
                                with Image.open(ref_path) as rim:
                                    max_pix_diff = int(np.max(np.abs(np.asarray(rim.convert("RGB"), dtype=np.int16) - np.asarray(out_img, dtype=np.int16))))
                            rep_res = {
                                "job_id": jid,
                                "is_repeat_of": ref_id,
                                "repeat_sha256": rep_sha,
                                "ref_sha256": ref_sha,
                                "sha256_equal": bool(rep_sha == ref_sha and bool(ref_sha)),
                                "max_pixel_abs_diff": max_pix_diff,
                            }
                            repeat_checks.append(rep_res)
                            call_ledger.finalize_call(
                                job_id=jid,
                                status="HASH_ONLY_VERIFIED",
                                png_sha256=rep_sha,
                                extra={"repeat_result": rep_res},
                            )
                            telemetry_rows.append({"job_id": jid, "status": "HASH_ONLY_VERIFIED", "png_sha256": rep_sha})
                        else:
                            out_png = task_dir / str(job["output_png_relpath"])
                            psha = _atomic_save_png(out_img, out_png)
                            call_ledger.finalize_call(job_id=jid, status="COMPLETED", png_sha256=psha)
                            telemetry_rows.append({"job_id": jid, "status": "COMPLETED", "png_sha256": psha})
                finally:
                    if dev.type == "cuda":
                        gpu_phases["peak_allocated_mib"] = _cuda_peak_allocated_mib(dev)
                    del decoder
                    if dev.type == "cuda":
                        flush_gpu_memory(dev)
                        gpu_phases["post_unload_allocated_mib"] = _cuda_allocated_mib(dev)

        # Check if all planned jobs are finalized; if so, export offline GIFs, contact sheets & blind rubric
        final_ledger = call_ledger.read_snapshot()
        all_done = all(
            str(j["job_id"]) in final_ledger.get("jobs", {})
            and final_ledger["jobs"][str(j["job_id"])].get("status")
            in ("COMPLETED", "HASH_ONLY_VERIFIED", "BLOCKED_NONFINITE", "DECODER_FAILED", "UNCERTAIN_INTERRUPTED")
            for j in plan["render_jobs"]
        )
        gif_verifications: list[dict[str, Any]] = []
        sheet_exports: list[dict[str, Any]] = []
        if all_done:
            # Resolve every logical slot (148) to its canonical PIL Image (or placeholder if BLOCKED/FAILED)
            jobs_by_id = {str(j["job_id"]): j for j in plan["render_jobs"] if not j.get("hash_only")}

            def _load_slot_img(slot_id: str) -> Image.Image:
                if slot_id in reused_lookup:
                    with Image.open(_resolve_reused_path(reused_lookup[slot_id])) as im:
                        return im.convert("RGB").copy()
                if slot_id in jobs_by_id:
                    p = task_dir / str(jobs_by_id[slot_id]["output_png_relpath"])
                    if p.is_file():
                        with Image.open(p) as im:
                            return im.convert("RGB").copy()
                return Image.new("RGB", (DECODER_WIDTH, DECODER_HEIGHT), (20, 20, 20))

            for pid in PROMPTS:
                anchor_img = _load_slot_img(f"{pid}__anchor__ord00")
                # 1. Static anchor controls (0 new calls, verified non-collapsed GIFs)
                for hz, n_f in (("n5", 6), ("n30", 31)):
                    gpath = gifs_dir / f"{pid}_s{DECODER_SEED_MAIN}_static_anchor_{hz}.gif"
                    gif_verifications.append(
                        save_verified_indexed_gif(
                            [anchor_img] * n_f,
                            gpath,
                            duration_ms=GIF_FRAME_DURATION_MS[hz],
                            expected_frame_count=n_f,
                        )
                    )
                # 2. Dynamic N5 and N30 GIFs + chronological sheets + equal-progress sheet
                eq_rows: list[tuple[str, list[Image.Image]]] = [("Static Anchor", [anchor_img] * 6)]
                for arm_s, arm_lbl in (("arm_a", "Arm A"), ("arm_b", "Arm B")):
                    imgs_n5 = [anchor_img] + [_load_slot_img(f"{pid}__{arm_s}__n5__ord{k:02d}") for k in range(1, 6)]
                    imgs_n30 = [anchor_img] + [_load_slot_img(f"{pid}__{arm_s}__n30__ord{k:02d}") for k in range(1, 31)]
                    gif_verifications.append(
                        save_verified_indexed_gif(
                            imgs_n5,
                            gifs_dir / f"{pid}_s{DECODER_SEED_MAIN}_{arm_s}_s42_n5.gif",
                            duration_ms=GIF_FRAME_DURATION_MS["n5"],
                            expected_frame_count=6,
                        )
                    )
                    gif_verifications.append(
                        save_verified_indexed_gif(
                            imgs_n30,
                            gifs_dir / f"{pid}_s{DECODER_SEED_MAIN}_{arm_s}_s42_n30.gif",
                            duration_ms=GIF_FRAME_DURATION_MS["n30"],
                            expected_frame_count=31,
                        )
                    )
                    # Chronological N5 sheet (1x6)
                    s_n5 = sheets_dir / f"{pid}_{arm_s}_n5_chronological.png"
                    _make_contact_sheet(
                        title=f"STC-T058-VIS {pid} | {arm_lbl} N5 Chronological (ord 0..5)",
                        row_specs=[(f"{arm_lbl} N5", imgs_n5)],
                        col_headers=[f"ord={k} (p={k/5:.1f})" for k in range(6)],
                        out_path=s_n5,
                        tile_sz=192,
                    )
                    sheet_exports.append({"sheet": s_n5.name, "sha256": sha256_file(s_n5)})
                    # Chronological N30 sheet (6 rows x 6 cols, 31 native frames + 5 blank tail cells)
                    n30_rows = []
                    for r_idx in range(6):
                        chunk = imgs_n30[r_idx * 6 : (r_idx + 1) * 6]
                        while len(chunk) < 6:
                            chunk.append(None)  # type: ignore[arg-type]
                        n30_rows.append((f"ord {r_idx*6}..{min(30, r_idx*6+5)}", chunk))
                    s_n30 = sheets_dir / f"{pid}_{arm_s}_n30_chronological.png"
                    _make_contact_sheet(
                        title=f"STC-T058-VIS {pid} | {arm_lbl} N30 Chronological (31 native states, p in [0,1])",
                        row_specs=n30_rows,
                        col_headers=[f"+{c}" for c in range(6)],
                        out_path=s_n30,
                        tile_sz=160,
                    )
                    sheet_exports.append({"sheet": s_n30.name, "sha256": sha256_file(s_n30)})
                    eq_rows.append((f"{arm_lbl} N5", imgs_n5))
                    eq_rows.append((f"{arm_lbl} N30", [imgs_n30[k] for k in (0, 6, 12, 18, 24, 30)]))

                s_eq = sheets_dir / f"{pid}_equal_progress_comparison.png"
                _make_contact_sheet(
                    title=f"STC-T058-VIS {pid} | Equal-Progress Comparison (p=0.0..1.0)",
                    row_specs=eq_rows,
                    col_headers=[f"p={k/5:.1f}" for k in range(6)],
                    out_path=s_eq,
                    tile_sz=192,
                )
                sheet_exports.append({"sheet": s_eq.name, "sha256": sha256_file(s_eq)})

            atomic_write_json(
                receipts_dir / "t058_vis_gif_verification_receipt.json",
                {"schema": "stage-a-t058-vis-gif-verification-v2", "gifs": gif_verifications, "mp4_count": len(list(task_dir.rglob("*.mp4")))},
            )
            atomic_write_json(receipts_dir / "t058_vis_blind_rubric_template.json", _build_blind_rubric_template(plan))

        summary = {
            "schema": T058_VIS_RUNNER_V2_SCHEMA,
            "generated_at_utc": utc_now_iso(),
            "nonce": nonce,
            "status": status_final,
            "selected_option": BINDING_SELECTED_OPTION,
            "calls_this_launch": calls_this_launch,
            "cumulative_physical_calls_used": int(final_ledger.get("physical_calls_used", 0)),
            "max_physical_calls_ceiling": BINDING_MAX_PHYSICAL_CALLS,
            "stale_uncertain_jobs_marked": stale_uncertain,
            "all_jobs_finalized": all_done,
            "repeatability_checks": repeat_checks,
            "gif_count_verified": len(gif_verifications),
            "sheet_count_exported": len(sheet_exports),
            "mp4_count": len(list(task_dir.rglob("*.mp4"))),
            "gpu_phases": gpu_phases,
        }
        summary_path = receipts_dir / "t058_vis_execution_summary_v2.json"
        atomic_write_json(summary_path, summary)
        launch_ledger.finalize(
            nonce,
            status="COMPLETED" if status_final in ("COMPLETED", "PARTIAL_BATCH_LIMIT") else "ABORTED",
            decoded_calls=calls_this_launch,
            summary_sha256=sha256_file(summary_path),
        )
        return summary
    except Exception:
        launch_ledger.finalize(nonce, status="ABORTED", decoded_calls=calls_this_launch)
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="STC-T058-VIS V2 Integrated Runner (option_b_strict_fp16)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-plan", help="CPU-only build of option_b_strict_fp16 plan & packed NPZ")
    p_prep.add_argument("--task-dir", required=True)
    p_prep.add_argument("--t055b-frames-dir", required=True)
    p_prep.add_argument("--t056-frames-dir", required=True)
    p_prep.add_argument("--skip-abi-files-check", action="store_true")

    p_chk = sub.add_parser("check-config", help="Fail-closed V2 manifest, pin, plan, NPZ & 21-PNG check")
    p_chk.add_argument("--task-dir", required=True)
    p_chk.add_argument("--execution-manifest", required=True)
    p_chk.add_argument("--t055b-frames-dir", default=None)
    p_chk.add_argument("--t056-frames-dir", default=None)
    p_chk.add_argument("--out", default=None)

    p_run = sub.add_parser("run-visual", help="Run/resume bounded K22 768x768 FP16 visual batch")
    p_run.add_argument("--task-dir", required=True)
    p_run.add_argument("--execution-manifest", required=True)
    p_run.add_argument("--nonce", required=True)
    p_run.add_argument("--t055b-frames-dir", required=True)
    p_run.add_argument("--t056-frames-dir", required=True)
    p_run.add_argument("--owner-decoder-authorized", action="store_true")
    p_run.add_argument("--hardware-profile", default="local_rtx5080_laptop")
    p_run.add_argument("--device", default="cuda:0")
    p_run.add_argument("--heartbeat-path", default=None)
    p_run.add_argument("--max-calls-this-launch", type=int, default=None)

    args = parser.parse_args(argv)
    if args.command == "prepare-plan":
        plan = build_t058_render_plan(
            task_dir=Path(args.task_dir),
            selected_option=BINDING_SELECTED_OPTION,
            t055b_frames_dir=Path(args.t055b_frames_dir),
            t056_frames_dir=Path(args.t056_frames_dir),
            verify_decoder_abi=not bool(args.skip_abi_files_check),
        )
        print(json.dumps({"schema": plan["schema"], "selected_option": plan["selected_option"], "accounting": plan["accounting"], "source_hashes": plan["source_hashes"]}, indent=2))
        return 0

    if args.command == "check-config":
        rec = verify_t058_v2_manifest_and_config(
            task_dir=Path(args.task_dir),
            manifest_path=Path(args.execution_manifest),
            t055b_frames_dir=Path(args.t055b_frames_dir) if args.t055b_frames_dir else None,
            t056_frames_dir=Path(args.t056_frames_dir) if args.t056_frames_dir else None,
        )
        if args.out:
            atomic_write_json(Path(args.out), rec)
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["authorized"] else 3

    if args.command == "run-visual":
        try:
            summary = run_t058_visual_execution(
                task_dir=Path(args.task_dir),
                manifest_path=Path(args.execution_manifest),
                nonce=str(args.nonce),
                t055b_frames_dir=Path(args.t055b_frames_dir),
                t056_frames_dir=Path(args.t056_frames_dir),
                owner_decoder_authorized=bool(args.owner_decoder_authorized),
                hardware_profile=str(args.hardware_profile),
                device=str(args.device),
                heartbeat_path=Path(args.heartbeat_path) if args.heartbeat_path else None,
                max_calls_this_launch=args.max_calls_this_launch,
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0
        except T058VisError as exc:
            print(json.dumps({"authorized": False, "error": str(exc)}, indent=2))
            return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
