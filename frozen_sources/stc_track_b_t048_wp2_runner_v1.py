#!/usr/bin/env python3
"""T048 WP2 V3c 2x2 Matched Transfer Runner (v1).

Executes the canonical 7,680-update 2x2 experiment (Natural/Typed x Stage2/Stage3 x seeds 17/42/101):
- Strict Fit-only training (16 groups / 80 clips); zero Probe clips in any training batch.
- 256-update K1 common warmup per (text_variant, seed) -> clone u256 weights + reset fresh AdamW -> 512-update continuation.
- Checkpoint every 32 updates with SHA-256 verification and durable completed-unit receipts (<= 32 replay updates).
- Persistent cycle-wide GPU launch ledger across all nonces enforcing max 2 actual GPU launches total.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_unified_trainer_core_v2_2 as core_v22  # noqa: E402
from stc_track_b_s3p_vp1_runtime_v1 import ThermalHeartbeatReader, normalize_gpu_uuid  # noqa: E402
from stc_track_b_t048_wp2_transfer_core_v1 import (  # noqa: E402
    ARMS,
    BATCH_SIZE,
    CAVEAT_3_VERBATIM,
    CHECKPOINT_INTERVAL,
    CONT_LR,
    CONT_LINEAR_STEPS,
    CONT_MIN_LR,
    CONT_UPDATES,
    GRAD_CLIP_NORM,
    HISTORY_CAP,
    HUBER_BETA,
    SEEDS,
    WARMUP_LR,
    WARMUP_LINEAR_STEPS,
    WARMUP_MIN_LR,
    WARMUP_UPDATES,
    WEIGHT_DECAY,
    T048WP2Error,
    atomic_torch_save,
    atomic_write_json,
    build_t048_matched_schedules,
    build_unit_roster,
    build_v3c_model_and_init,
    compute_probe_statistics,
    cosine_warmup_lr,
    evaluate_model_on_probe,
    load_wp2_tensor_store,
    materialize_wp2_batch,
    set_opt_lr,
    sha256_file,
    sha256_json,
    verify_idx32_contract,
    verify_v3c_vs_v3b_sensitivity,
)
from stc_track_b_t048_wp1_supervisor_v1 import (  # noqa: E402
    HARDWARE_PROFILES,
    query_local_rtx5080_snapshot,
)
from stc_track_b_t048_wp1_vectorize_v1 import apply_wp1_hardware_profile  # noqa: E402

WP2_RUNNER_SCHEMA = "stc-t048-wp2-runner-v1"
EXPECTED_GPU_UUID = "GPU-9a1051e8-5733-33f8-064f-31285c06ce5e"
MAX_ACTUAL_GPU_LAUNCHES_CYCLE = 2
_SYNTHETIC_TEST_TOKEN = object()


class CycleLaunchCapError(RuntimeError):
    """Raised when persistent cycle-wide WP2 launch cap is exhausted or malformed."""


class PersistentCycleLaunchLedger:
    """Persistent cycle-wide ledger counting EVERY actual WP2 GPU launch across all nonces."""

    def __init__(self, path: Path, *, max_launches: int = MAX_ACTUAL_GPU_LAUNCHES_CYCLE):
        self.path = path
        self.max_launches = int(max_launches)

    def _read_raw(self) -> dict[str, Any]:
        if not self.path.exists():
            return {
                "schema_version": "stc-t048-wp2-cycle-launch-ledger-v1",
                "max_actual_gpu_launches": self.max_launches,
                "launches_used": 0,
                "active_launch": None,
                "launches": [],
            }
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if int(data.get("max_actual_gpu_launches", -1)) != self.max_launches:
            raise CycleLaunchCapError(f"Ledger max_actual_gpu_launches tampered: {data.get('max_actual_gpu_launches')}")
        return data

    def reserve_launch(self, *, nonce: str, mode: str) -> dict[str, Any]:
        data = self._read_raw()
        if data.get("active_launch") is not None:
            raise CycleLaunchCapError(f"Previous launch still RESERVED (not finalized): {data['active_launch']}")
        used = int(data["launches_used"])
        if used >= self.max_launches:
            raise CycleLaunchCapError(
                f"CYCLE_LAUNCH_CAP_EXCEEDED: launches_used={used} >= max={self.max_launches} (nonce={nonce!r} refused)"
            )
        if any(str(e.get("nonce")) == str(nonce) for e in data.get("launches", [])):
            raise CycleLaunchCapError(f"Duplicate nonce refused in cycle ledger: {nonce!r}")
        launch_idx = used + 1
        entry = {
            "launch_index": launch_idx,
            "nonce": str(nonce),
            "mode": str(mode),
            "status": "RESERVED",
            "reserved_utc": datetime.now(timezone.utc).isoformat(),
            "finished_utc": None,
            "reason": None,
            "logical_updates_before": sum(int(e.get("logical_updates_executed", 0)) for e in data.get("launches", [])),
            "logical_updates_executed": 0,
        }
        data["launches_used"] = launch_idx
        data["active_launch"] = str(nonce)
        data["launches"].append(entry)
        atomic_write_json(self.path, data)
        return entry

    def finalize_launch(self, *, nonce: str, status: str, reason: str, logical_updates_executed: int) -> dict[str, Any]:
        if status not in ("COMPLETED", "ABORTED"):
            raise CycleLaunchCapError(f"Invalid terminal status: {status!r}")
        data = self._read_raw()
        if data.get("active_launch") != str(nonce):
            raise CycleLaunchCapError(f"Cannot finalize launch {nonce!r}; active={data.get('active_launch')!r}")
        for entry in data["launches"]:
            if entry["nonce"] == str(nonce):
                entry["status"] = status
                entry["reason"] = str(reason)
                entry["logical_updates_executed"] = int(logical_updates_executed)
                entry["finished_utc"] = datetime.now(timezone.utc).isoformat()
        data["active_launch"] = None
        atomic_write_json(self.path, data)
        return data

    def summary(self) -> dict[str, Any]:
        return self._read_raw()


def _resolve_device_and_verify(device_str: str, hardware_profile: str = "server_v100s") -> torch.device:
    if hardware_profile not in HARDWARE_PROFILES:
        raise T048WP2Error(f"Unknown hardware_profile={hardware_profile!r}; expected {sorted(HARDWARE_PROFILES)}")
    dev = torch.device(device_str)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise T048WP2Error("CUDA requested but torch.cuda.is_available() is False")
        idx = 0 if dev.index is None else int(dev.index)
        props = torch.cuda.get_device_properties(idx)
        raw_uuid = getattr(props, "uuid", None)
        if raw_uuid is not None:
            actual = normalize_gpu_uuid(str(raw_uuid)).removeprefix("gpu-")
            expected_uuid = EXPECTED_GPU_UUID if hardware_profile == "server_v100s" else str(HARDWARE_PROFILES[hardware_profile]["gpu_uuid"])
            expected = normalize_gpu_uuid(expected_uuid).removeprefix("gpu-")
            if actual != expected:
                raise T048WP2Error(f"CUDA UUID mismatch: {actual} != {expected}")
    return dev


def _capture_rng(dev: torch.device) -> dict[str, Any]:
    py_ver, py_inner, py_gauss = random.getstate()
    np_algo, np_keys, np_pos, np_hg, np_cached = np.random.get_state()
    torch_cpu_hex = bytes(torch.get_rng_state().cpu().tolist()).hex()
    cuda_rng_hex = None
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = int(dev.index if dev.index is not None else torch.cuda.current_device())
        cuda_rng_hex = bytes(torch.cuda.get_rng_state(device=idx).cpu().tolist()).hex()
    return {
        "python_random": {"version": int(py_ver), "state": [int(x) for x in py_inner], "gauss_next": py_gauss},
        "numpy_random": {
            "algorithm": str(np_algo),
            "keys": [int(x) for x in np_keys.tolist()],
            "pos": int(np_pos),
            "has_gauss": int(np_hg),
            "cached_gaussian": float(np_cached),
        },
        "torch_cpu_rng_hex": torch_cpu_hex,
        "cuda_rng_hex": cuda_rng_hex,
    }


def _restore_rng(states: Mapping[str, Any], dev: torch.device) -> None:
    py_r = states["python_random"]
    np_r = states["numpy_random"]
    random.setstate((int(py_r["version"]), tuple(int(x) for x in py_r["state"]), py_r["gauss_next"]))
    np.random.set_state(
        (
            str(np_r["algorithm"]),
            np.asarray(np_r["keys"], dtype=np.uint32),
            int(np_r["pos"]),
            int(np_r["has_gauss"]),
            float(np_r["cached_gaussian"]),
        )
    )
    cpu_t = torch.tensor(list(bytes.fromhex(states["torch_cpu_rng_hex"])), dtype=torch.uint8, device="cpu")
    torch.set_rng_state(cpu_t)
    if dev.type == "cuda" and states.get("cuda_rng_hex") is not None and torch.cuda.is_available():
        cuda_t = torch.tensor(list(bytes.fromhex(states["cuda_rng_hex"])), dtype=torch.uint8, device="cpu")
        idx = int(dev.index if dev.index is not None else torch.cuda.current_device())
        torch.cuda.set_rng_state(cuda_t, device=idx)


def run_wp2_check_config(
    *,
    allowlist: Mapping[str, Any],
    cache_index: Mapping[str, Any],
    mismatch_map: Mapping[str, Any],
    work_root: Path,
) -> dict[str, Any]:
    """Validate frozen WP2 cohort, Fit/Probe disjointness, schedules, and cycle ledger without GPU work."""
    idx_info = verify_idx32_contract()
    clips = list(allowlist["clips"])
    if len(clips) != 120:
        raise T048WP2Error(f"Expected 120 TRAIN clips in allowlist, got {len(clips)}")
    if any(c["split"] != "train" for c in clips):
        raise T048WP2Error("Non-train split detected in allowlist")
    fit_ids = [c["sample_id"] for c in clips if c["cohort_bucket"] in ("fit_vp1", "fit_extra")]
    probe_ids = [c["sample_id"] for c in clips if c["cohort_bucket"] == "probe"]
    if len(fit_ids) != 80 or len(probe_ids) != 40 or (set(fit_ids) & set(probe_ids)):
        raise T048WP2Error("Invalid Fit/Probe disjoint partition")
    if not cache_index.get("all_120_complete"):
        raise T048WP2Error("WP1 cache index incomplete (`all_120_complete` is False)")
    if len(mismatch_map.get("entries", [])) != 40:
        raise T048WP2Error("Probe mismatch map must cover all 40 Probe clips")
    for s in cache_index["samples"].values():
        pass  # presence checked above

    sched_bundle = build_t048_matched_schedules(fit_ids)
    roster = build_unit_roster()
    total_planned_updates = sum(int(u["total_updates"]) for u in roster)
    if total_planned_updates != 7680:
        raise T048WP2Error(f"Unexpected total planned updates: {total_planned_updates} != 7680")

    ledger = PersistentCycleLaunchLedger(work_root / "t048_wp2_cycle_launch_ledger_v1.json")
    return {
        "schema_version": WP2_RUNNER_SCHEMA,
        "ok": True,
        "idx32": idx_info,
        "fit_clips": len(fit_ids),
        "probe_clips": len(probe_ids),
        "units": len(roster),
        "total_planned_updates": total_planned_updates,
        "schedule_audit": sched_bundle["audit_by_seed"],
        "cycle_ledger": ledger.summary(),
    }


def execute_wp2_pipeline_v1(
    *,
    nonce: str,
    allowlist: Mapping[str, Any],
    cache_index: Mapping[str, Any],
    mismatch_map: Mapping[str, Any],
    cache_root: Path,
    work_root: Path,
    out_dir: Path,
    heartbeat_path: Path | None,
    thermal_cfg: Mapping[str, Any] | None = None,
    hardware_profile: str = "server_v100s",
    device: str = "cuda:0",
    warmup_updates: int = WARMUP_UPDATES,
    cont_updates: int = CONT_UPDATES,
    batch_size: int = BATCH_SIZE,
    checkpoint_interval: int = CHECKPOINT_INTERVAL,
    max_launches_cycle: int = MAX_ACTUAL_GPU_LAUNCHES_CYCLE,
    _test_interrupt_unit_id: str | None = None,
    _test_interrupt_after_step: int | None = None,
    _test_token: object | None = None,
) -> dict[str, Any]:
    """Execute or resume full T048 WP2 pipeline with persistent 2-launch cycle ledger & u32 resume."""
    if (_test_interrupt_unit_id is not None or _test_interrupt_after_step is not None) and (_test_token is not _SYNTHETIC_TEST_TOKEN):
        raise T048WP2Error("Synthetic interruption test hooks require internal _test_token")

    dev = _resolve_device_and_verify(device, hardware_profile=hardware_profile)
    work_root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    ledger = PersistentCycleLaunchLedger(work_root / "t048_wp2_cycle_launch_ledger_v1.json", max_launches=max_launches_cycle)
    ledger.reserve_launch(nonce=nonce, mode=f"wp2_{dev.type}")

    logical_updates_this_launch = 0
    loss_rows_this_launch: list[dict[str, Any]] = []
    unit_receipts: dict[str, Any] = {}
    thermal_pacing_events = 0
    thermal_pacing_sec = 0.0
    thermal_pacing_cap_events = 0
    eff_thermal_cfg = apply_wp1_hardware_profile(thermal_cfg, hardware_profile) if thermal_cfg is not None else None
    hb_reader = ThermalHeartbeatReader(heartbeat_path, eff_thermal_cfg) if (heartbeat_path is not None and eff_thermal_cfg is not None) else None
    if hb_reader is not None:
        hb_reader.read_fresh(phase="start")

    try:
        # Step 0 inside launch: verify V3c sensitivity & V3b negative control on target device
        preflight_res = verify_v3c_vs_v3b_sensitivity(seed=17, device=str(dev))

        tensor_store = load_wp2_tensor_store(allowlist=allowlist, cache_index=cache_index, cache_root=cache_root)
        fit_ids = [c["sample_id"] for c in allowlist["clips"] if c["cohort_bucket"] in ("fit_vp1", "fit_extra")]
        sched_bundle = build_t048_matched_schedules(
            fit_ids, warmup_updates=warmup_updates, cont_updates=cont_updates, batch_size=batch_size
        )
        atomic_write_json(out_dir / "t048_wp2_schedule_audit.json", {
            "schema_version": "stc-t048-wp2-schedule-audit-v1",
            "fit_clips_count": len(fit_ids),
            "probe_clips_in_training": 0,
            "audit_by_seed": sched_bundle["audit_by_seed"],
        })

        # Override unit update counts if invoked with smaller synthetic budget in CPU tests
        roster = build_unit_roster()
        for u in roster:
            u["total_updates"] = warmup_updates if u["phase"] == "warmup" else cont_updates

        units_dir = work_root / "units"
        units_dir.mkdir(parents=True, exist_ok=True)

        replay_updates_total = 0
        resumed_units: list[str] = []
        skipped_completed_units: list[str] = []
        model_final_paths: dict[str, Path] = {}

        for u in roster:
            uid = str(u["unit_id"])
            seed = int(u["seed"])
            phase = str(u["phase"])
            text_var = str(u["text_variant"])
            arm_id = str(u["arm_id"])
            arm_policy = str(u["arm_policy"])
            total_u = int(u["total_updates"])

            udir = units_dir / uid
            udir.mkdir(parents=True, exist_ok=True)
            comp_path = udir / f"completed_{uid}.json"
            final_pt_path = udir / "model_final.pt"
            ckpt_pt_path = udir / "ckpt_last.pt"
            ckpt_meta_path = udir / "ckpt_last.meta.json"

            # Check durable completed receipt -> NO silent restart of completed units
            if comp_path.is_file() and final_pt_path.is_file():
                comp_doc = json.loads(comp_path.read_text(encoding="utf-8"))
                if comp_doc.get("completed") is True and sha256_file(final_pt_path) == comp_doc.get("model_final_sha256"):
                    skipped_completed_units.append(uid)
                    model_final_paths[uid] = final_pt_path
                    unit_receipts[uid] = comp_doc
                    continue

            # Build V3c model (`6,288,129` / `5,958,912` active local-only)
            model, param_counts = build_v3c_model_and_init(seed)
            model.to(dev)
            if phase == "cont":
                parent_uid = str(u["parent_unit_id"])
                parent_final = units_dir / parent_uid / "model_final.pt"
                parent_comp = units_dir / parent_uid / f"completed_{parent_uid}.json"
                if not (parent_final.is_file() and parent_comp.is_file()):
                    raise T048WP2Error(f"Missing completed parent warmup unit {parent_uid} for {uid}")
                p_doc = json.loads(parent_comp.read_text(encoding="utf-8"))
                if sha256_file(parent_final) != p_doc.get("model_final_sha256"):
                    raise T048WP2Error(f"Parent warmup SHA256 mismatch for {parent_uid}")
                parent_sd = torch.load(parent_final, map_location=dev, weights_only=True)
                model.load_state_dict(parent_sd)

            peak_lr = WARMUP_LR if phase == "warmup" else CONT_LR
            min_lr = WARMUP_MIN_LR if phase == "warmup" else CONT_MIN_LR
            lin_steps = min(total_u, WARMUP_LINEAR_STEPS if phase == "warmup" else CONT_LINEAR_STEPS)
            opt, _, active_params = core_v22.create_t044_adamw(
                model, head_mode="local_only", lr=peak_lr, weight_decay=WEIGHT_DECAY
            )

            start_step = 0
            if ckpt_pt_path.is_file() and ckpt_meta_path.is_file():
                meta = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))
                actual_ckpt_sha = sha256_file(ckpt_pt_path)
                if actual_ckpt_sha != meta.get("ckpt_sha256"):
                    raise T048WP2Error(f"Checkpoint SHA256 mismatch in {uid}: {actual_ckpt_sha} != {meta.get('ckpt_sha256')}")
                ckpt = torch.load(ckpt_pt_path, map_location=dev, weights_only=False)
                if int(ckpt["unit_step"]) != int(meta["unit_step"]):
                    raise T048WP2Error(f"Checkpoint step mismatch in {uid}")
                model.load_state_dict(ckpt["model_state"])
                opt.load_state_dict(ckpt["optimizer_state"])
                _restore_rng(ckpt["rng_states"], dev)
                start_step = int(ckpt["unit_step"])
                resumed_units.append(f"{uid}@u{start_step}")
            elif ckpt_pt_path.is_file() != ckpt_meta_path.is_file():
                raise T048WP2Error(f"Corrupt half-written checkpoint state in {uid}")

            sched_key = "warmup" if phase == "warmup" else str(u["stage"])
            unit_sched = sched_bundle["schedules_by_seed"][str(seed)][sched_key]
            unit_t0 = time.monotonic()

            for step_1based in range(start_step + 1, total_u + 1):
                if hb_reader is not None:
                    hb_reader.read_fresh(phase="loop", require_advance=False)
                lr_now = cosine_warmup_lr(step_1based, total_u, peak_lr, min_lr, lin_steps)
                set_opt_lr(opt, lr_now)
                batch_specs = unit_sched[step_1based - 1]
                batch_items = materialize_wp2_batch(batch_specs, tensor_store=tensor_store, text_variant=text_var)
                step_out = core_v22.run_unified_training_step(
                    model,
                    opt,
                    active_params,
                    batch_items,
                    arm_policy=arm_policy,  # type: ignore[arg-type]
                    head_mode="local_only",
                    anchor_param="hold_relative",
                    history_cap=HISTORY_CAP,
                    huber_beta=HUBER_BETA,
                    clip_grad_norm=GRAD_CLIP_NORM,
                    device=dev,
                )
                logical_updates_this_launch += 1
                loss_rows_this_launch.append(
                    {
                        "unit_id": uid,
                        "phase": phase,
                        "arm_id": arm_id,
                        "text_variant": text_var,
                        "seed": seed,
                        "unit_step": step_1based,
                        "k_steps": int(batch_specs[0]["k_steps"]),
                        "lr": lr_now,
                        "loss": float(step_out["loss"]),
                        "grad_norm": float(step_out["pre_clip_grad_norm"]),
                    }
                )

                if (step_1based % checkpoint_interval == 0) or (step_1based == total_u):
                    ckpt_payload = {
                        "unit_id": uid,
                        "unit_step": step_1based,
                        "model_state": model.state_dict(),
                        "optimizer_state": opt.state_dict(),
                        "rng_states": _capture_rng(dev),
                        "lr": lr_now,
                    }
                    ckpt_sha = atomic_torch_save(ckpt_pt_path, ckpt_payload)
                    atomic_write_json(ckpt_meta_path, {
                        "unit_id": uid,
                        "unit_step": step_1based,
                        "ckpt_sha256": ckpt_sha,
                        "saved_utc": datetime.now(timezone.utc).isoformat(),
                    })
                    if hardware_profile == "local_rtx5080_laptop" and dev.type == "cuda":
                        rtx_uuid = str(HARDWARE_PROFILES[hardware_profile]["gpu_uuid"])
                        snap_ck = query_local_rtx5080_snapshot(rtx_uuid)
                        if float(snap_ck["gpu_temp_c"]) >= 71.0:
                            thermal_pacing_events += 1
                            cool_t0 = time.monotonic()
                            while float(snap_ck["gpu_temp_c"]) > 67.0 and (time.monotonic() - cool_t0) < 20.0:
                                time.sleep(1.0)
                                snap_ck = query_local_rtx5080_snapshot(rtx_uuid)
                            thermal_pacing_sec += round(time.monotonic() - cool_t0, 3)
                            if float(snap_ck["gpu_temp_c"]) > 67.0:
                                thermal_pacing_cap_events += 1

                if _test_interrupt_unit_id == uid and _test_interrupt_after_step == step_1based:
                    raise KeyboardInterrupt(f"SYNTHETIC_INTERRUPT_AT_{uid}_STEP_{step_1based}")

            # Finalize unit durably (after final checkpoint at total_u)
            final_sha = atomic_torch_save(final_pt_path, model.state_dict())
            comp_doc = {
                "completed": True,
                "unit_id": uid,
                "phase": phase,
                "arm_id": arm_id,
                "text_variant": text_var,
                "seed": seed,
                "total_updates": total_u,
                "resumed_from_step": start_step,
                "adamw_reset_from_parent_u256": (phase == "cont"),
                "param_counts": param_counts,
                "model_final_sha256": final_sha,
                "elapsed_sec": round(time.monotonic() - unit_t0, 3),
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            }
            atomic_write_json(comp_path, comp_doc)
            model_final_paths[uid] = final_pt_path
            unit_receipts[uid] = comp_doc

        # Flush cumulative loss curve JSONL (append-safe across resume launches)
        curve_path = out_dir / "t048_wp2_loss_curves.jsonl"
        with curve_path.open("a", encoding="utf-8") as fh:
            for row in loss_rows_this_launch:
                fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")

        # Evaluate ALL 12 trained continuation models on 40 Probe clips
        per_clip_rows: list[dict[str, Any]] = []
        for arm_id in ("B00", "B01", "B10", "B11"):
            text_var = ARMS[arm_id]["text_variant"]
            for seed in SEEDS:
                uid = f"cont_{arm_id}_s{seed}"
                model_ev, _ = build_v3c_model_and_init(seed)
                sd = torch.load(model_final_paths[uid], map_location=dev, weights_only=True)
                model_ev.load_state_dict(sd)
                rows_u = evaluate_model_on_probe(
                    model_ev,
                    arm_id=arm_id,
                    seed=seed,
                    text_variant=text_var,
                    tensor_store=tensor_store,
                    mismatch_map=mismatch_map,
                    device=dev,
                )
                per_clip_rows.extend(rows_u)

        per_clip_csv = out_dir / "t048_wp2_probe_per_clip_metrics.csv"
        if per_clip_rows:
            with per_clip_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(per_clip_rows[0].keys()))
                writer.writeheader()
                writer.writerows(per_clip_rows)

        stats_anchor = compute_probe_statistics(per_clip_rows, window="anchor_start_k4")
        stats_warm = compute_probe_statistics(per_clip_rows, window="prefix_warm_k4")
        probe_stats_doc = {
            "schema_version": "stc-t048-wp2-probe-statistics-v1",
            "primary_window": stats_anchor,
            "secondary_window": stats_warm,
            "raw_l1_text_included": False,
        }
        atomic_write_json(out_dir / "t048_wp2_probe_statistics.json", probe_stats_doc)

        peak_alloc = int(torch.cuda.max_memory_allocated()) if dev.type == "cuda" else 0
        peak_res = int(torch.cuda.max_memory_reserved()) if dev.type == "cuda" else 0
        ledger_final = ledger.finalize_launch(
            nonce=nonce,
            status="COMPLETED",
            reason="ALL_18_UNITS_AND_PROBE_EVAL_COMPLETED",
            logical_updates_executed=logical_updates_this_launch,
        )

        summary_doc = {
            "schema_version": WP2_RUNNER_SCHEMA,
            "ok": True,
            "hardware_profile": hardware_profile,
            "nonce": nonce,
            "device": str(dev),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "preflight_v3c_vs_v3b": preflight_res,
            "thermal_pacing": {
                "enabled": hardware_profile == "local_rtx5080_laptop" and dev.type == "cuda",
                "events": thermal_pacing_events,
                "seconds": round(thermal_pacing_sec, 3),
                "cap_events": thermal_pacing_cap_events,
            },
            "logical_updates_this_launch": logical_updates_this_launch,
            "total_cumulative_logical_updates": sum(
                int(e.get("logical_updates_executed", 0)) for e in ledger_final["launches"]
            ),
            "skipped_completed_units": skipped_completed_units,
            "resumed_units": resumed_units,
            "replay_updates_bound_per_unit": checkpoint_interval,
            "cycle_ledger": ledger_final,
            "peak_cuda_allocated_bytes": peak_alloc,
            "peak_cuda_reserved_bytes": peak_res,
            "unit_receipts_count": len(unit_receipts),
            "probe_per_clip_rows": len(per_clip_rows),
            "physical_accounting_caveat": CAVEAT_3_VERBATIM,
            "raw_l1_text_included": False,
        }
        atomic_write_json(out_dir / "t048_wp2_execution_summary.json", summary_doc)
        return summary_doc

    except BaseException as exc:
        # Flush partial loss curve + finalize launch ABORTED fail-closed
        if loss_rows_this_launch:
            curve_path = out_dir / "t048_wp2_loss_curves.jsonl"
            with curve_path.open("a", encoding="utf-8") as fh:
                for row in loss_rows_this_launch:
                    fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
        ledger.finalize_launch(
            nonce=nonce,
            status="ABORTED",
            reason=f"{type(exc).__name__}:{exc}",
            logical_updates_executed=logical_updates_this_launch,
        )
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="T048 WP2 V3c 2x2 Matched Transfer Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cc = sub.add_parser("check-config")
    p_cc.add_argument("--allowlist", type=Path, required=True)
    p_cc.add_argument("--cache-index", type=Path, required=True)
    p_cc.add_argument("--mismatch-map", type=Path, required=True)
    p_cc.add_argument("--work-root", type=Path, required=True)

    p_pre = sub.add_parser("preflight-v3c")
    p_pre.add_argument("--device", type=str, default="cuda:0")
    p_pre.add_argument("--hardware-profile", type=str, default="server_v100s", choices=sorted(HARDWARE_PROFILES))
    p_pre.add_argument("--seed", type=int, default=17)
    p_pre.add_argument("--out-json", type=Path, required=True)

    p_run = sub.add_parser("run-wp2")
    p_run.add_argument("--nonce", type=str, required=True)
    p_run.add_argument("--allowlist", type=Path, required=True)
    p_run.add_argument("--cache-index", type=Path, required=True)
    p_run.add_argument("--mismatch-map", type=Path, required=True)
    p_run.add_argument("--cache-root", type=Path, required=True)
    p_run.add_argument("--work-root", type=Path, required=True)
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.add_argument("--heartbeat", type=Path, default=None)
    p_run.add_argument("--thermal-config", type=Path, default=None)
    p_run.add_argument("--hardware-profile", type=str, default="server_v100s", choices=sorted(HARDWARE_PROFILES))
    p_run.add_argument("--device", type=str, default="cuda:0")

    args = parser.parse_args()

    if args.cmd == "check-config":
        res = run_wp2_check_config(
            allowlist=json.loads(args.allowlist.read_text(encoding="utf-8")),
            cache_index=json.loads(args.cache_index.read_text(encoding="utf-8")),
            mismatch_map=json.loads(args.mismatch_map.read_text(encoding="utf-8")),
            work_root=args.work_root,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "preflight-v3c":
        _resolve_device_and_verify(args.device, hardware_profile=args.hardware_profile)
        res = verify_v3c_vs_v3b_sensitivity(seed=args.seed, device=args.device)
        res["hardware_profile"] = str(args.hardware_profile)
        atomic_write_json(args.out_json, res)
        print(json.dumps(res, indent=2))
        return 0

    def _on_term(signum: int, _frame: Any) -> None:
        raise InterruptedError(f"RECEIVED_SIGNAL_{signum}")

    signal.signal(signal.SIGTERM, _on_term)

    thermal_cfg = json.loads(args.thermal_config.read_text(encoding="utf-8")) if args.thermal_config else None
    res = execute_wp2_pipeline_v1(
        nonce=args.nonce,
        allowlist=json.loads(args.allowlist.read_text(encoding="utf-8")),
        cache_index=json.loads(args.cache_index.read_text(encoding="utf-8")),
        mismatch_map=json.loads(args.mismatch_map.read_text(encoding="utf-8")),
        cache_root=args.cache_root,
        work_root=args.work_root,
        out_dir=args.out_dir,
        heartbeat_path=args.heartbeat,
        thermal_cfg=thermal_cfg,
        hardware_profile=args.hardware_profile,
        device=args.device,
    )
    print(json.dumps({
        "ok": res["ok"],
        "nonce": res["nonce"],
        "logical_updates_this_launch": res["logical_updates_this_launch"],
        "total_cumulative_logical_updates": res["total_cumulative_logical_updates"],
        "cycle_launches_used": res["cycle_ledger"]["launches_used"],
        "probe_per_clip_rows": res["probe_per_clip_rows"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
