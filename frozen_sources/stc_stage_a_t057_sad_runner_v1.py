#!/usr/bin/env python3
"""STC-T057-SAD CLI Runner (Offline Checks, Fail-Closed Auth Gate, Live Stage-2 Training & DEV50 Eval).

Pure-stdlib-importable at module top level (`python3 -S` safe; torch/numpy/core_v1/eval_v1
are imported lazily ONLY inside `run-arm-c` after offline validation gates).

Enforces:
- Strict local RTX 5080 CUDA-only admission (ZERO silent CPU fallback for live training).
- Fail-closed `verify_t057_sad_execution_manifest` (12 pinned scripts, config SHA, schedule SHAs).
- Pre-tensor-load `verify_t057_sad_shared_u512_checkpoints` (ZERO `torch.load` until manifest & CUDA pass).
- Flock-protected `T057OneShotNonceLedger` (`RESERVED -> COMPLETED | ABORTED`) and
  `T057CumulativeUpdateLedger` (`reserved_updates <= max_updates_total`).
- Exact `t053` Stage-2 schedule SHA verification, `CurriculumLRSchedule.apply_lr`,
  `execute_stage_transition`, corrected `causal` + `independent_rise` DEV50 evals
  (u512 baseline + Stage-2 checkpoints, full `per_video` retained at endpoints),
  and rolling checkpoint pruning keeping recursive `out_dir <= 512 MiB`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_unified_trainer_core_v2_2 as t044  # noqa: E402
import stc_stage_a_t053_full_trainer_core_v2 as t053  # noqa: E402
import stc_stage_a_t057_sad_core_v1 as t057  # noqa: E402

T057_RUNNER_SCHEMA = "stage-a-t057-sad-runner-v1"
TRAIN364_AUDIT_ONLY = True


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _emit(payload: Any, out_path: str | None) -> None:
    sanitized = t044.sanitize_host_text_or_obj(payload)
    if out_path:
        t044.atomic_write_json(Path(out_path), sanitized)
    print(json.dumps(sanitized, indent=2, sort_keys=True))


def _load_config(
    config_path: Path,
    *,
    allow_synthetic_dim: bool = False,
    allow_synthetic_h_ref: bool = False,
) -> tuple[dict[str, Any], str, t057.T057SADConfig]:
    raw_bytes = Path(config_path).read_bytes()
    cfg_raw = t044.strict_json_loads(raw_bytes)
    cfg_sha = t044.sha256_file(Path(config_path))
    cfg = t057.validate_t057_sad_config(
        cfg_raw,
        allow_synthetic_dim=allow_synthetic_dim,
        allow_synthetic_h_ref=allow_synthetic_h_ref,
    )
    return cfg_raw, cfg_sha, cfg


def _build_lr_schedule(core_v1: Any, cfg: t057.T057SADConfig) -> Any:
    return core_v1.CurriculumLRSchedule(
        stage1_updates=512,
        stage2_updates=cfg.stage2_updates,
        stage1_lr=cfg.stage1_lr,
        stage1_min_lr=cfg.stage1_min_lr,
        stage1_warmup=cfg.stage1_warmup,
        stage2_lr=cfg.stage2_lr,
        stage2_min_lr=cfg.stage2_min_lr,
        stage2_warmup=cfg.stage2_warmup,
        stage3_updates=0,
    )


def _materialize_batch(
    sp_batch: Sequence[Mapping[str, Any]],
    tensors_by_id: Mapping[str, Mapping[str, Any]],
    torch_mod: Any,
) -> list[dict[str, Any]]:
    """Materialize Stage-2 rollout batch identically to `t053_runner_v2._materialize_batch`."""
    out: list[dict[str, Any]] = []
    for sp in sp_batch:
        vid = str(sp["id_movi"])
        rec = tensors_by_id[vid]
        px = rec["proxy"]
        th = rec["text_hidden_states"]
        tm = rec["text_valid_mask"]
        if th.ndim == 2:
            th = th.unsqueeze(0)
        if tm.ndim == 1:
            tm = tm.unsqueeze(0)
        n_frames = int(sp["n_frames"])
        denom = max(1, n_frames - 1)
        pref_ords = [int(x) for x in sp["prefix_ordinals"]]
        tgt_ords = [int(x) for x in sp["target_ordinals"]]
        start_ord = int(sp["start_ordinal"])
        if any(o > start_ord for o in pref_ords) or any(t <= start_ord for t in tgt_ords):
            raise t057.T057SADConfigError(f"Causal ordering violated on {vid}")
        cur_ords = [start_ord, *tgt_ords[:-1]]
        pref_lat = torch_mod.stack([px[o] for o in pref_ords], dim=0).unsqueeze(0).clone()
        tgt_lat = torch_mod.stack([px[o] for o in tgt_ords], dim=0).unsqueeze(0).clone()
        cur_seq = torch_mod.stack([px[o] for o in cur_ords], dim=0).unsqueeze(0).clone()
        out.append(
            {
                "traj_spec": dict(sp),
                "causal_prefix_inputs": {
                    "anchor_latent": px[0:1].clone(),
                    "current_latent": px[start_ord : start_ord + 1].clone(),
                    "prefix_latents": pref_lat,
                    "prefix_progress": torch_mod.tensor(
                        [[float(o) / float(denom) for o in pref_ords]], dtype=torch_mod.float32
                    ),
                    "text_hidden_states": th.clone(),
                    "text_valid_mask": tm.clone(),
                    "transitions": torch_mod.tensor(sp["transitions_coords"], dtype=torch_mod.float32).unsqueeze(0),
                    "step_progress": torch_mod.tensor(
                        [[float(o) / float(denom) for o in tgt_ords]], dtype=torch_mod.float32
                    ),
                },
                "supervision": {
                    "target_latents_proxy": tgt_lat,
                    "true_step_current_latents_proxy": cur_seq,
                },
            }
        )
    return out


def _seed_everything(seed: int, torch_mod: Any, np_mod: Any) -> None:
    import random

    random.seed(int(seed))
    np_mod.random.seed(int(seed))
    torch_mod.manual_seed(int(seed))
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(int(seed))


def _save_arm_c_ckpt(
    out_dir: Path,
    *,
    arm_key: str,
    seed: int,
    step: int,
    step_offset: int,
    model: Any,
    opt: Any,
    lr_schedule: Any,
    cfg_sha: str,
    schedule_sha: str,
    optimizer_just_reset: bool,
    device: Any,
) -> dict[str, Any]:
    return t044.save_t044_checkpoint(
        out_root=Path(out_dir),
        arm_key=arm_key,
        seed=int(seed),
        step=int(step),
        step_offset=int(step_offset),
        arm_policy="stage2_tf",
        head_mode="local_only",
        local_trained=True,
        anchor_trained=False,
        schedule_sha256=schedule_sha,
        config_sha256=cfg_sha,
        model=model,
        opt=opt,
        lr_schedule=lr_schedule,
        rollout_pos=int(step_offset),
        optimizer_just_reset=bool(optimizer_just_reset),
        device=device,
    )


def _prune_old_rolling_ckpt(out_dir: Path, ckpt_ref: Mapping[str, Any] | None, *, keep_step: int) -> None:
    if not ckpt_ref:
        return
    if int(ckpt_ref.get("step", -1)) == int(keep_step):
        return
    rel = ckpt_ref.get("checkpoint_rel_dir") or ckpt_ref.get("checkpoint_dir")
    if not rel:
        return
    p = (Path(out_dir) / str(rel)).resolve()
    out_resolved = Path(out_dir).resolve()
    if p != out_resolved and out_resolved in p.parents and p.is_dir():
        shutil.rmtree(p, ignore_errors=False)


def _cmd_check_config(args: argparse.Namespace) -> int:
    cfg_raw, cfg_sha, cfg = _load_config(
        Path(args.config),
        allow_synthetic_dim=bool(args.allow_synthetic_dim),
        allow_synthetic_h_ref=bool(args.allow_synthetic_h_ref),
    )
    payload = {
        "schema": T057_RUNNER_SCHEMA,
        "command": "check-config",
        "ok": True,
        "torch_imported": ("torch" in sys.modules),
        "numpy_imported": ("numpy" in sys.modules),
        "clearml_imported": ("clearml" in sys.modules),
        "config_sha256": cfg_sha,
        "profile_name": cfg.profile_name,
        "target_hardware_profile": cfg.target_hardware_profile,
        "expected_gpu_uuid": cfg.expected_gpu_uuid,
        "allow_cpu_fallback_for_live_training": cfg.allow_cpu_fallback_for_live_training,
        "allow_host_fallback": cfg.allow_host_fallback,
        "arm_key": cfg.arm.arm_key,
        "arch_variant": cfg.arm.arch_variant,
        "head_mode": cfg.arm.head_mode,
        "step_aware_mode": cfg.arm.step_aware_mode,
        "h_ref": cfg.arm.h_ref,
        "huber_beta": cfg.arm.huber_beta,
        "dir_weight": cfg.arm.dir_weight,
        "mag_weight": cfg.arm.mag_weight,
        "seeds": list(cfg.seeds),
        "stage1_updates": cfg.stage1_updates,
        "stage2_updates": cfg.stage2_updates,
        "max_updates_total": cfg.max_updates_total,
        "pinned_scripts_count": len(cfg.pinned_script_sha256s),
        "reserve23_sealed": cfg.reserve23_sealed,
        "heldout50_sealed": cfg.heldout50_sealed,
        "excluded13_sealed": cfg.excluded13_sealed,
    }
    _emit(payload, args.out)
    return 0


def _cmd_audit_metadata_and_href(args: argparse.Namespace) -> int:
    _, cfg_sha, cfg = _load_config(
        Path(args.config),
        allow_synthetic_dim=bool(args.allow_synthetic_dim),
        allow_synthetic_h_ref=bool(args.allow_synthetic_h_ref),
    )
    h_stats = t057.compute_stage2_h_ref_and_weights(
        cfg,
        adapter_dir=Path(args.adapter_dir),
        splits_dir=Path(args.splits_dir),
        exclusion_manifest_path=Path(args.exclusion_manifest),
        rem215_manifest_path=Path(args.rem215_manifest),
    )
    ckpt_audit: dict[str, Any] | None = None
    if args.t053_ckpt_root:
        ckpt_audit = t057.verify_t057_sad_shared_u512_checkpoints(
            cfg, t053_ckpt_root=Path(args.t053_ckpt_root)
        )
    payload = {
        "schema": T057_RUNNER_SCHEMA,
        "command": "audit-metadata-and-href",
        "ok": True,
        "config_sha256": cfg_sha,
        "payload_bytes_read": int(h_stats["payload_bytes_read"]),
        "h_ref_and_weights": h_stats,
        "u512_and_reference_checkpoints_audit": ckpt_audit,
    }
    _emit(payload, args.out)
    return 0


def _cmd_describe_plan(args: argparse.Namespace) -> int:
    _, cfg_sha, cfg = _load_config(
        Path(args.config),
        allow_synthetic_dim=bool(args.allow_synthetic_dim),
        allow_synthetic_h_ref=bool(args.allow_synthetic_h_ref),
    )
    h_stats: dict[str, Any] | None = None
    if args.adapter_dir and args.splits_dir and args.exclusion_manifest and args.rem215_manifest:
        h_stats = t057.compute_stage2_h_ref_and_weights(
            cfg,
            adapter_dir=Path(args.adapter_dir),
            splits_dir=Path(args.splits_dir),
            exclusion_manifest_path=Path(args.exclusion_manifest),
            rem215_manifest_path=Path(args.rem215_manifest),
        )
    payload = {
        "schema": T057_RUNNER_SCHEMA,
        "command": "describe-plan",
        "config_sha256": cfg_sha,
        "target_hardware_profile": cfg.target_hardware_profile,
        "resource_budget": t057.compute_t057_sad_resource_budget(cfg, h_stats=h_stats),
        "acceptance_criteria": t057.build_t057_sad_acceptance_criteria(),
    }
    _emit(payload, args.out)
    return 0


def _cmd_verify_execution_manifest(args: argparse.Namespace) -> int:
    cfg_raw, cfg_sha, _ = _load_config(
        Path(args.config),
        allow_synthetic_dim=bool(args.allow_synthetic_dim),
        allow_synthetic_h_ref=bool(args.allow_synthetic_h_ref),
    )
    m_doc = t044.strict_json_loads(Path(args.execution_manifest).read_bytes())
    try:
        res = t057.verify_t057_sad_execution_manifest(
            m_doc, cfg_raw=cfg_raw, config_sha256=cfg_sha, script_dir=SCRIPT_DIR
        )
        _emit({"schema": T057_RUNNER_SCHEMA, "command": "verify-execution-manifest", **res}, args.out)
        return 0
    except t057.T057SADExecutionAuthError as exc:
        _emit(
            {
                "schema": T057_RUNNER_SCHEMA,
                "command": "verify-execution-manifest",
                "authorized": False,
                "status": "BLOCKED_FAIL_CLOSED",
                "torch_imported": ("torch" in sys.modules),
                "numpy_imported": ("numpy" in sys.modules),
                "clearml_imported": ("clearml" in sys.modules),
                "error_code": str(exc),
                "config_sha256": cfg_sha,
            },
            args.out,
        )
        return 3


def _cmd_run_arm_c(args: argparse.Namespace) -> int:
    # Step 1: Validate config strictly (zero torch/data reads yet)
    cfg_raw, cfg_sha, cfg = _load_config(
        Path(args.config),
        allow_synthetic_dim=bool(args.allow_synthetic_dim),
        allow_synthetic_h_ref=bool(args.allow_synthetic_h_ref),
    )

    # Step 2: Fail-closed authorization checks BEFORE opening tensors or checkpoints
    try:
        if not args.execution_manifest:
            raise t057.T057SADExecutionAuthError("EXECUTION_MANIFEST_REQUIRED")
        if not args.confirm_live_gpu_training:
            raise t057.T057SADExecutionAuthError("CONFIRM_LIVE_GPU_TRAINING_FLAG_REQUIRED")
        for req_name in (
            "adapter_dir",
            "splits_dir",
            "exclusion_manifest",
            "rem215_manifest",
            "t053_ckpt_root",
            "out_dir",
        ):
            if not getattr(args, req_name):
                raise t057.T057SADExecutionAuthError(f"MISSING_REQUIRED_FLAG:{req_name}")

        manifest_path = Path(args.execution_manifest)
        m_doc = t044.strict_json_loads(manifest_path.read_bytes())
        manifest_sha = t044.sha256_file(manifest_path)
        auth = t057.verify_t057_sad_execution_manifest(
            m_doc, cfg_raw=cfg_raw, config_sha256=cfg_sha, script_dir=SCRIPT_DIR
        )
        nonce = str(m_doc["nonce"]).strip()

        if args.allow_synthetic_cpu_for_test_only and not args.allow_synthetic_dim:
            raise t057.T057SADExecutionAuthError("SYNTHETIC_CPU_FORBIDDEN_FOR_REAL_CONFIG")
        if str(args.device) not in ("cuda", "cuda:0"):
            raise t057.T057SADExecutionAuthError(f"LIVE_CPU_DEVICE_FORBIDDEN:{args.device!r}")

        import numpy as np
        import torch

        if args.allow_synthetic_cpu_for_test_only and args.allow_synthetic_dim:
            device = torch.device("cpu")
            gpu_name = "SYNTHETIC_CPU_TEST_ONLY"
        else:
            if not torch.cuda.is_available():
                raise t057.T057SADExecutionAuthError("CUDA_UNAVAILABLE_NO_SILENT_CPU_FALLBACK")
            dev_str = "cuda:0" if str(args.device) == "cuda" else str(args.device)
            device = torch.device(dev_str)
            dev_idx = 0 if device.index is None else int(device.index)
            gpu_name = str(torch.cuda.get_device_name(dev_idx))
            if cfg.expected_gpu_name_substr not in gpu_name:
                raise t057.T057SADExecutionAuthError(
                    f"UNAUTHORIZED_GPU_DEVICE:{gpu_name!r} (expected {cfg.expected_gpu_name_substr!r})"
                )

        t053_ckpt_root = Path(args.t053_ckpt_root)
        u512_audit: dict[str, Any] | None = None
        if not args.allow_synthetic_dim:
            u512_audit = t057.verify_t057_sad_shared_u512_checkpoints(cfg, t053_ckpt_root=t053_ckpt_root)
    except t057.T057SADExecutionAuthError as exc:
        _emit(
            {
                "schema": T057_RUNNER_SCHEMA,
                "command": "run-arm-c",
                "authorized": False,
                "status": "BLOCKED_FAIL_CLOSED",
                "torch_imported": ("torch" in sys.modules),
                "numpy_imported": ("numpy" in sys.modules),
                "clearml_imported": ("clearml" in sys.modules),
                "error_code": str(exc),
                "config_sha256": cfg_sha,
            },
            args.out,
        )
        return 3

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nonce_ledger_path = Path(args.nonce_ledger) if args.nonce_ledger else (out_dir / "t057_sad_nonce_ledger.json")
    cum_ledger_path = (
        Path(args.cumulative_update_ledger)
        if args.cumulative_update_ledger
        else (out_dir / "t057_sad_cumulative_update_ledger.json")
    )

    nonce_ledger = t057.T057OneShotNonceLedger(nonce_ledger_path, stage="t057_sad")
    cum_ledger = t057.T057CumulativeUpdateLedger(cum_ledger_path, max_updates_total=cfg.max_updates_total)

    try:
        nonce_ledger.reserve(
            nonce,
            manifest_sha256=manifest_sha,
            attempt_index=int(args.attempt_index),
            resume_policy=str(args.resume_policy),
        )
    except t057.T057SADExecutionAuthError as exc:
        _emit(
            {
                "schema": T057_RUNNER_SCHEMA,
                "command": "run-arm-c",
                "authorized": False,
                "status": "BLOCKED_FAIL_CLOSED",
                "torch_imported": ("torch" in sys.modules),
                "numpy_imported": ("numpy" in sys.modules),
                "clearml_imported": ("clearml" in sys.modules),
                "error_code": str(exc),
                "config_sha256": cfg_sha,
            },
            args.out,
        )
        return 3

    import stc_stage_a_t032_v3_ladder_core_v1 as core_v1
    import stc_stage_a_t053_v2_frozen_dev50_diagnostics_v1 as t053_dev50_diag
    import stc_stage_a_t057_sad_eval_v1 as t057_eval

    final_nonce_status: str = "ABORTED"
    final_nonce_reason: str = "UNHANDLED_ABORT"
    total_updates_committed_this_attempt = 0

    try:
        resume_dir = out_dir / "resume_state"
        resume_dir.mkdir(parents=True, exist_ok=True)

        # Load legal splits via T053 loader and adapt strictly
        loaded = t053.load_500_1_legal_split_tensors_v2(
            adapter_dir=Path(args.adapter_dir),
            splits_dir=Path(args.splits_dir),
            exclusion_manifest_path=Path(args.exclusion_manifest),
            rem215_manifest_path=Path(args.rem215_manifest),
            open_dev50=True,
            verify_canonical_shas=not bool(args.allow_synthetic_dim),
        )
        adapted = t057.adapt_t053_loader_payload(
            loaded,
            expected_train_count=cfg.expected_train_video_count,
            expected_dev_count=50,
            allow_synthetic_counts=bool(args.allow_synthetic_dim),
        )
        train_ids = adapted["train_ids"]
        eval_ids = adapted["eval_ids"]
        frames_by_id = adapted["frames_by_id"]
        tensors_by_id = adapted["tensors_by_id"]

        eval_items, wrong_text_map = t053_dev50_diag._build_eval_items_like_runner(
            eval_ids=eval_ids,
            frames_by_id=frames_by_id,
            tensors_by_id=tensors_by_id,
            history_cap=cfg.history_cap,
            core_v1=core_v1,
            fix_anchor_coords=True,
        )
        fit_mean_delta = t057_eval.compute_fit_mean_delta(train_ids=train_ids, tensors_by_id=tensors_by_id)

        per_seed_results: dict[str, Any] = {}
        dev50_endpoints: dict[str, dict[str, Any]] = {
            "causal_corrected": {},
            "independent_rise_corrected": {},
        }
        any_seed_stopped_early = False

        for seed in cfg.seeds:
            sk = str(int(seed))
            seed_key = f"seed_{int(seed)}"
            sched = t053.build_t053_v2_stage1_stage2_schedule(
                train_ids,
                frames_by_id,
                seed=int(seed),
                stage1_updates=512,
                stage2_updates=cfg.stage2_updates,
                batch_size=cfg.batch_size,
                history_cap=cfg.history_cap,
            )
            sched_sha = str(sched["summary"]["schedule_sha256"])
            if not args.allow_synthetic_dim:
                exp_sched_sha = cfg.pinned_schedule_sha256s[seed_key]
                if sched_sha != exp_sched_sha:
                    raise t057.T057SADConfigError(f"Schedule SHA mismatch {seed_key}: {sched_sha} != {exp_sched_sha}")

            seed_resume_path = resume_dir / f"{cfg.arm.arm_key}_seed_{int(seed)}.json"
            existing_state: dict[str, Any] | None = None
            seed_ckpt_root = out_dir / "checkpoints" / cfg.arm.arm_key / seed_key
            if str(args.resume_policy) == "FRESH_ONLY":
                if seed_resume_path.is_file() or (
                    seed_ckpt_root.exists() and any(seed_ckpt_root.glob("**/*.json"))
                ):
                    raise t057.T057SADExecutionAuthError(
                        f"FRESH_ONLY_CONFLICT_EXISTING_ARTIFACTS:{seed_key}"
                    )
            elif seed_resume_path.is_file():
                existing_state = t044.strict_json_loads(seed_resume_path.read_bytes())
                if (
                    existing_state.get("config_sha256") != cfg_sha
                    or existing_state.get("schedule_sha256") != sched_sha
                ):
                    raise t057.T057SADConfigError(f"Resume state config/schedule SHA mismatch for {seed_key}")
                if bool(existing_state.get("completed", False)):
                    # Verify final endpoint integrity before reusing completed seed
                    model_chk = core_v1.build_v3_ladder_model(
                        cfg.arm.arch_variant, d_model=cfg.d_model, transition_hidden_dim=min(128, cfg.d_model)
                    ).to(device)
                    core_v1.configure_active_heads(model_chk, "local_only", local_trained=True, anchor_trained=False)
                    opt_chk, _, _ = t044.create_t044_adamw(
                        model_chk, head_mode="local_only", lr=cfg.stage2_lr, weight_decay=cfg.weight_decay
                    )
                    lr_chk = _build_lr_schedule(core_v1, cfg)
                    t044.restore_t044_checkpoint(
                        out_root=out_dir,
                        ckpt_ref=dict(existing_state["final_ckpt_ref"]),
                        model=model_chk,
                        opt=opt_chk,
                        lr_schedule=lr_chk,
                        expected_arm_key=cfg.arm.arm_key,
                        expected_seed=int(seed),
                        expected_schedule_sha256=sched_sha,
                        expected_config_sha256=cfg_sha,
                        device=device,
                    )
                    per_seed_results[sk] = dict(existing_state["result"])
                    dev50_endpoints["causal_corrected"][sk] = dict(existing_state["endpoint_dev50_causal"])
                    dev50_endpoints["independent_rise_corrected"][sk] = dict(existing_state["endpoint_dev50_indep"])
                    continue

            _seed_everything(int(seed), torch, np)
            model = core_v1.build_v3_ladder_model(
                cfg.arm.arch_variant, d_model=cfg.d_model, transition_hidden_dim=min(128, cfg.d_model)
            ).to(device)
            core_v1.configure_active_heads(model, "local_only", local_trained=False, anchor_trained=False)
            opt, _, active_params = t044.create_t044_adamw(
                model, head_mode="local_only", lr=cfg.stage1_lr, weight_decay=cfg.weight_decay
            )
            lr_sched = _build_lr_schedule(core_v1, cfg)

            latest_ckpt_ref: dict[str, Any] | None = None
            if existing_state is not None and int(existing_state.get("stage2_completed_offset", 0)) > 0:
                start_s2_off = int(existing_state["stage2_completed_offset"]) + 1
                latest_ckpt_ref = dict(existing_state["latest_ckpt_ref"])
                core_v1.configure_active_heads(model, "local_only", local_trained=True, anchor_trained=False)
                opt, _, active_params = t044.create_t044_adamw(
                    model, head_mode="local_only", lr=cfg.stage2_lr, weight_decay=cfg.weight_decay
                )
                lr_sched = _build_lr_schedule(core_v1, cfg)
                t044.restore_t044_checkpoint(
                    out_root=out_dir,
                    ckpt_ref=latest_ckpt_ref,
                    model=model,
                    opt=opt,
                    lr_schedule=lr_sched,
                    expected_arm_key=cfg.arm.arm_key,
                    expected_seed=int(seed),
                    expected_schedule_sha256=sched_sha,
                    expected_config_sha256=cfg_sha,
                    device=device,
                )
                trans_rec = dict(existing_state["transition"])
                s2_hist: list[dict[str, Any]] = list(existing_state["s2_hist"])
                dev_curve: list[dict[str, Any]] = list(existing_state["dev_curve"])
                resumed_from_offset = start_s2_off - 1
            else:
                u512_ms_path = t053_ckpt_root / "shared_stage1" / seed_key / "u512" / "model_state.pt"
                if not u512_ms_path.is_file():
                    raise t057.T057SADConfigError(f"Missing shared Stage-1 u512 model_state.pt at {u512_ms_path}")
                u512_sd = torch.load(u512_ms_path, map_location=device, weights_only=False)
                nonfinite_init = sum(
                    int((~torch.isfinite(t)).sum().item())
                    for t in u512_sd.values()
                    if isinstance(t, torch.Tensor)
                )
                if nonfinite_init != 0:
                    raise t057.T057SADConfigError(f"Non-finite weights in shared u512 {seed_key}")
                model.load_state_dict(u512_sd, strict=True)
                trans_rec = core_v1.execute_stage_transition(
                    opt, lr_sched, from_stage=1, to_stage=2, step_at_boundary=512
                )
                # Explicit u512 baseline evaluation (step_offset=0, keep_per_video=False)
                u512_eval = t057_eval.evaluate_t057_dev50_checkpoint_pair(
                    model,
                    eval_items=eval_items,
                    tensors_by_id=tensors_by_id,
                    wrong_text_map=wrong_text_map,
                    fit_mean_delta=fit_mean_delta,
                    device=device,
                    keep_per_video=False,
                )
                dev_curve = [
                    {
                        "stage2_step": 0,
                        "global_step": 512,
                        "role": "shared_stage1_u512_baseline",
                        **u512_eval,
                    }
                ]
                s2_hist = []
                start_s2_off = 1
                resumed_from_offset = 0

            steps_done_this_seed = 0
            stopped_early_seed = False
            final_global_step = 512 + cfg.stage2_updates

            for st_off in range(start_s2_off, cfg.stage2_updates + 1):
                global_step = 512 + st_off
                update_seq = cum_ledger.reserve_update(
                    seed=int(seed),
                    stage2_step=st_off,
                    global_step=global_step,
                    attempt_index=int(args.attempt_index),
                )
                lr_val = float(lr_sched.apply_lr(opt, global_step))
                sp_batch = sched["stage2_batches"][st_off - 1]
                b_items = _materialize_batch(sp_batch, tensors_by_id, torch)
                measure_comp = (
                    (st_off == 1)
                    or (st_off % cfg.component_grad_telemetry_interval == 0)
                    or (st_off == cfg.stage2_updates)
                )
                step_rec = t057.run_t057_sad_training_step(
                    model,
                    opt,
                    active_params,
                    b_items,
                    arm_spec=cfg.arm,
                    policy="stage2_tf",
                    history_cap=cfg.history_cap,
                    clip_grad_norm=cfg.clip_grad_norm,
                    measure_component_grads=measure_comp,
                    device=device,
                )
                cum_ledger.commit_update(
                    update_seq=update_seq,
                    seed=int(seed),
                    stage2_step=st_off,
                    global_step=global_step,
                    attempt_index=int(args.attempt_index),
                )
                step_rec["stage2_step"] = st_off
                step_rec["global_step"] = global_step
                step_rec["lr"] = lr_val
                s2_hist.append(step_rec)
                steps_done_this_seed += 1
                total_updates_committed_this_attempt += 1

                is_final_step = st_off == cfg.stage2_updates
                hit_attempt_cap = (
                    args.max_stage2_steps_this_attempt is not None
                    and steps_done_this_seed >= int(args.max_stage2_steps_this_attempt)
                    and not is_final_step
                )
                do_eval = (st_off % cfg.eval_interval_updates == 0) or is_final_step
                do_ckpt = (st_off % cfg.checkpoint_interval_updates == 0) or is_final_step or hit_attempt_cap

                if do_eval:
                    ev_pair = t057_eval.evaluate_t057_dev50_checkpoint_pair(
                        model,
                        eval_items=eval_items,
                        tensors_by_id=tensors_by_id,
                        wrong_text_map=wrong_text_map,
                        fit_mean_delta=fit_mean_delta,
                        device=device,
                        keep_per_video=bool(is_final_step),
                    )
                    if is_final_step:
                        causal_compact = dict(ev_pair["causal_corrected"])
                        indep_compact = dict(ev_pair["independent_rise_corrected"])
                        dev50_endpoints["causal_corrected"][sk] = causal_compact
                        dev50_endpoints["independent_rise_corrected"][sk] = indep_compact
                        # Compact entry inside dev_curve (strip bulky per_video; full per_video is stored in endpoints JSON)
                        c_no_pv = {k: v for k, v in causal_compact.items() if k != "per_video"}
                        i_no_pv = {k: v for k, v in indep_compact.items() if k != "per_video"}
                        dev_curve.append(
                            {
                                "stage2_step": st_off,
                                "global_step": global_step,
                                "role": "final_endpoint",
                                "causal_corrected": c_no_pv,
                                "independent_rise_corrected": i_no_pv,
                                "total_physical_forward_calls": ev_pair["total_physical_forward_calls"],
                            }
                        )
                    else:
                        dev_curve.append({"stage2_step": st_off, "global_step": global_step, "role": "stage2_interval", **ev_pair})

                if do_ckpt:
                    prev_ckpt_ref = latest_ckpt_ref
                    new_ckpt_ref = _save_arm_c_ckpt(
                        out_dir,
                        arm_key=cfg.arm.arm_key,
                        seed=int(seed),
                        step=global_step,
                        step_offset=st_off,
                        model=model,
                        opt=opt,
                        lr_schedule=lr_sched,
                        cfg_sha=cfg_sha,
                        schedule_sha=sched_sha,
                        optimizer_just_reset=(st_off == 1 and resumed_from_offset == 0),
                        device=device,
                    )
                    resume_doc: dict[str, Any] = {
                        "schema": T057_RUNNER_SCHEMA,
                        "seed": int(seed),
                        "config_sha256": cfg_sha,
                        "schedule_sha256": sched_sha,
                        "stage2_completed_offset": st_off,
                        "completed": bool(is_final_step),
                        "latest_ckpt_ref": new_ckpt_ref,
                        "transition": trans_rec,
                        "s2_hist": s2_hist,
                        "dev_curve": dev_curve,
                    }
                    if is_final_step:
                        s2_telem = t057.summarize_t057_sad_stage_telemetry(
                            s2_hist,
                            clip_grad_norm=cfg.clip_grad_norm,
                            telemetry_interval=cfg.component_grad_telemetry_interval,
                        )
                        s2_telem["nonfinite_steps"] = 0
                        ep_causal_compact = {k: v for k, v in dev50_endpoints["causal_corrected"][sk].items() if k != "per_video"}
                        ep_indep_compact = {k: v for k, v in dev50_endpoints["independent_rise_corrected"][sk].items() if k != "per_video"}
                        seed_res = {
                            "seed": int(seed),
                            "arm_key": cfg.arm.arm_key,
                            "final_checkpoint_dir": new_ckpt_ref.get("checkpoint_rel_dir") or new_ckpt_ref["checkpoint_dir"],
                            "final_ckpt_ref": new_ckpt_ref,
                            "resumed_from_offset": resumed_from_offset,
                            "transition": trans_rec,
                            "stage2_telemetry": s2_telem,
                            "dev_curve": dev_curve,
                            "endpoint_dev50_causal_summary": ep_causal_compact,
                            "endpoint_dev50_independent_rise_summary": ep_indep_compact,
                        }
                        resume_doc["final_ckpt_ref"] = new_ckpt_ref
                        resume_doc["result"] = seed_res
                        resume_doc["endpoint_dev50_causal"] = dev50_endpoints["causal_corrected"][sk]
                        resume_doc["endpoint_dev50_indep"] = dev50_endpoints["independent_rise_corrected"][sk]
                        per_seed_results[sk] = seed_res

                    t044.atomic_write_json(seed_resume_path, resume_doc)
                    latest_ckpt_ref = new_ckpt_ref
                    _prune_old_rolling_ckpt(out_dir, prev_ckpt_ref, keep_step=final_global_step)

                if hit_attempt_cap:
                    stopped_early_seed = True
                    any_seed_stopped_early = True
                    break

            if stopped_early_seed:
                break

        if any_seed_stopped_early:
            final_nonce_status = "ABORTED"
            final_nonce_reason = "ATTEMPT_MAX_STAGE2_STEPS_STOP"
            partial_payload = t044.sanitize_host_text_or_obj(
                {
                    "schema": T057_RUNNER_SCHEMA,
                    "command": "run-arm-c",
                    "completed": False,
                    "reason": final_nonce_reason,
                    "attempt_index": int(args.attempt_index),
                    "updates_committed_this_attempt": int(total_updates_committed_this_attempt),
                    "cumulative_ledger": cum_ledger.snapshot(),
                    "completed_seeds": sorted(per_seed_results.keys(), key=int),
                }
            )
            _emit(partial_payload, args.out)
            return 2

        # Write full endpoints + training summary
        t044.atomic_write_json(
            out_dir / "t057_sad_arm_c_dev50_per_video_endpoints.json",
            t044.sanitize_host_text_or_obj(dev50_endpoints),
        )
        summary_payload = t044.sanitize_host_text_or_obj(
            {
                "schema": T057_RUNNER_SCHEMA,
                "command": "run-arm-c",
                "completed": True,
                "generated_at_utc": _utc_now_iso(),
                "config_sha256": cfg_sha,
                "execution_manifest_sha256": manifest_sha,
                "authorized_owner_signoff_id": auth["owner_signoff_id"],
                "device": str(device),
                "gpu_name": gpu_name,
                "d_model": cfg.d_model,
                "arm_key": cfg.arm.arm_key,
                "seeds": list(cfg.seeds),
                "u512_audit": u512_audit,
                "updates_committed_this_attempt": int(total_updates_committed_this_attempt),
                "cumulative_ledger": cum_ledger.snapshot(),
                "per_seed_results": per_seed_results,
            }
        )
        t044.atomic_write_json(out_dir / "t057_sad_arm_c_train_summary.json", summary_payload)

        post_eval_payload: dict[str, Any] | None = None
        if args.run_post_eval_after_train:
            for req_pe in ("t053_run_out_dir", "prior_embeds_npz", "seed42_npz", "seed17_101_npz", "d1_arrays_dir"):
                if not getattr(args, req_pe):
                    raise t057.T057SADConfigError(f"--run-post-eval-after-train requires --{req_pe.replace('_', '-')}")
            eval_out_dir = Path(args.eval_out_dir) if args.eval_out_dir else (out_dir / "post_eval")
            post_eval_payload = t057_eval.run_post_eval_pipeline(
                train_out_dir=out_dir,
                eval_out_dir=eval_out_dir,
                t053_run_out_dir=Path(args.t053_run_out_dir),
                prior_embeds_npz=Path(args.prior_embeds_npz),
                seed42_npz_path=Path(args.seed42_npz),
                seed17_101_npz_path=Path(args.seed17_101_npz),
                d1_arrays_dir=Path(args.d1_arrays_dir),
                adapter_dir=Path(args.adapter_dir),
                splits_dir=Path(args.splits_dir),
                exclusion_manifest_path=Path(args.exclusion_manifest),
                rem215_manifest_path=Path(args.rem215_manifest),
                skip_canonical_sha_check=bool(args.allow_synthetic_dim),
                baseline_per_video_cache=(
                    Path(args.baseline_per_video_cache) if args.baseline_per_video_cache else None
                ),
            )
            summary_payload["post_eval_summary_path"] = str(eval_out_dir / "t057_sad_post_eval_summary.json")
            summary_payload["decision_outcome"] = post_eval_payload["acceptance_gates"]["decision_outcome"]
            t044.atomic_write_json(out_dir / "t057_sad_arm_c_train_summary.json", summary_payload)

        final_nonce_status = "COMPLETED"
        final_nonce_reason = "COMPLETED_ALL_SEEDS"
        _emit(summary_payload, args.out)
        return 0
    except t057.T057SADExecutionAuthError as exc:
        final_nonce_status = "ABORTED"
        final_nonce_reason = f"AUTH_ERROR:{exc}"
        _emit(
            {
                "schema": T057_RUNNER_SCHEMA,
                "command": "run-arm-c",
                "authorized": False,
                "status": "BLOCKED_FAIL_CLOSED",
                "torch_imported": ("torch" in sys.modules),
                "numpy_imported": ("numpy" in sys.modules),
                "clearml_imported": ("clearml" in sys.modules),
                "error_code": str(exc),
                "config_sha256": cfg_sha,
            },
            args.out,
        )
        return 3
    except Exception as exc:
        final_nonce_status = "ABORTED"
        final_nonce_reason = f"EXCEPTION:{type(exc).__name__}:{exc}"
        raise
    finally:
        try:
            nonce_ledger.finalize(
                nonce,
                status=final_nonce_status,  # type: ignore[arg-type]
                reason=final_nonce_reason,
                counters={
                    "updates_committed_this_attempt": int(total_updates_committed_this_attempt),
                    "cumulative_ledger": cum_ledger.snapshot(),
                },
            )
        except Exception:
            pass


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="STC-T057-SAD Stage-2 Arm C Runner v1")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check-config")
    p_chk.add_argument("--config", required=True)
    p_chk.add_argument("--allow-synthetic-dim", action="store_true")
    p_chk.add_argument("--allow-synthetic-h-ref", action="store_true")
    p_chk.add_argument("--out")

    p_aud = sub.add_parser("audit-metadata-and-href")
    p_aud.add_argument("--config", required=True)
    p_aud.add_argument("--adapter-dir", required=True)
    p_aud.add_argument("--splits-dir", required=True)
    p_aud.add_argument("--exclusion-manifest", required=True)
    p_aud.add_argument("--rem215-manifest", required=True)
    p_aud.add_argument("--t053-ckpt-root")
    p_aud.add_argument("--allow-synthetic-dim", action="store_true")
    p_aud.add_argument("--allow-synthetic-h-ref", action="store_true")
    p_aud.add_argument("--out")

    p_pln = sub.add_parser("describe-plan")
    p_pln.add_argument("--config", required=True)
    p_pln.add_argument("--adapter-dir")
    p_pln.add_argument("--splits-dir")
    p_pln.add_argument("--exclusion-manifest")
    p_pln.add_argument("--rem215-manifest")
    p_pln.add_argument("--allow-synthetic-dim", action="store_true")
    p_pln.add_argument("--allow-synthetic-h-ref", action="store_true")
    p_pln.add_argument("--out")

    p_ver = sub.add_parser("verify-execution-manifest")
    p_ver.add_argument("--config", required=True)
    p_ver.add_argument("--execution-manifest", required=True)
    p_ver.add_argument("--allow-synthetic-dim", action="store_true")
    p_ver.add_argument("--allow-synthetic-h-ref", action="store_true")
    p_ver.add_argument("--out")

    p_run = sub.add_parser("run-arm-c")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--execution-manifest")
    p_run.add_argument("--confirm-live-gpu-training", action="store_true")
    p_run.add_argument("--adapter-dir")
    p_run.add_argument("--splits-dir")
    p_run.add_argument("--exclusion-manifest")
    p_run.add_argument("--rem215-manifest")
    p_run.add_argument("--t053-ckpt-root")
    p_run.add_argument("--out-dir")
    p_run.add_argument("--device", default="cuda:0", choices=("cuda", "cuda:0"))
    p_run.add_argument("--nonce-ledger")
    p_run.add_argument("--cumulative-update-ledger")
    p_run.add_argument("--resume-policy", default="FRESH_ONLY", choices=("FRESH_ONLY", "RESUME_ALLOWED"))
    p_run.add_argument("--attempt-index", type=int, default=1)
    p_run.add_argument("--max-stage2-steps-this-attempt", type=int, default=None)
    p_run.add_argument("--allow-synthetic-dim", action="store_true")
    p_run.add_argument("--allow-synthetic-h-ref", action="store_true")
    p_run.add_argument("--allow-synthetic-cpu-for-test-only", action="store_true")
    p_run.add_argument("--run-post-eval-after-train", action="store_true")
    p_run.add_argument("--eval-out-dir")
    p_run.add_argument("--t053-run-out-dir")
    p_run.add_argument("--prior-embeds-npz")
    p_run.add_argument("--seed42-npz")
    p_run.add_argument("--seed17-101-npz")
    p_run.add_argument("--d1-arrays-dir")
    p_run.add_argument("--baseline-per-video-cache")
    p_run.add_argument("--out")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "check-config":
        return _cmd_check_config(args)
    if args.cmd == "audit-metadata-and-href":
        return _cmd_audit_metadata_and_href(args)
    if args.cmd == "describe-plan":
        return _cmd_describe_plan(args)
    if args.cmd == "verify-execution-manifest":
        return _cmd_verify_execution_manifest(args)
    if args.cmd == "run-arm-c":
        return _cmd_run_arm_c(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
