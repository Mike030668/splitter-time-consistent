#!/usr/bin/env python3
"""STC-T053 V2 Final Exact Execution Runner for Full Historical SplitterV3.

Subcommands:
- check-config (offline, zero torch/numpy/clearml import under python3 -S)
- audit-metadata (500_1 metadata + safetensors header-only verification; ZERO payload bytes read)
- describe-plan (offline schedule + TRAIN364 coverage + resource/thermal projection)
- verify-execution-manifest (EXISTING_SERVER_ZONE_POLICY_V1 exact-hash gate)
- run-full-train (fail-closed exit code 3 without verified execution manifest;
  supports --resume-policy FRESH_ONLY|RESUME_ALLOWED, --attempt-index,
  --max-stage2-steps-this-attempt, component grad telemetry & clipping summaries)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Literal, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stc_stage_a_t044_unified_trainer_core_v2_2 as t044  # noqa: E402
import stc_stage_a_t053_full_trainer_core_v2 as t053  # noqa: E402

T053_V2_RUNNER_SCHEMA = "stage-a-t053-full-trainer-runner-v2"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _lazy_runtime() -> dict[str, Any]:
    if "clearml" in sys.modules:
        raise t053.T053ExecutionAuthError("CLEARML_MUST_NOT_BE_IMPORTED")
    import numpy as np  # noqa: WPS433
    import torch  # noqa: WPS433

    if "clearml" in sys.modules:
        raise t053.T053ExecutionAuthError("CLEARML_IMPORTED_SIDE_EFFECT")
    core_v1 = t053.load_t032_core()
    return {"torch": torch, "np": np, "core_v1": core_v1}


def _seed_everything(seed: int, torch_mod: Any, np_mod: Any) -> None:
    random.seed(int(seed))
    np_mod.random.seed(int(seed))
    torch_mod.manual_seed(int(seed))
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(int(seed))


def _materialize_batch(sp_batch: Sequence[dict[str, Any]], tensors_by_id: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    import torch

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
            raise t053.T053ConfigError(f"Causal ordering violated on {vid}")
        cur_ords = [start_ord, *tgt_ords[:-1]]
        pref_lat = torch.stack([px[o] for o in pref_ords], dim=0).unsqueeze(0).clone()
        tgt_lat = torch.stack([px[o] for o in tgt_ords], dim=0).unsqueeze(0).clone()
        cur_seq = torch.stack([px[o] for o in cur_ords], dim=0).unsqueeze(0).clone()
        out.append(
            {
                "traj_spec": dict(sp),
                "causal_prefix_inputs": {
                    "anchor_latent": px[0:1].clone(),
                    "current_latent": px[start_ord : start_ord + 1].clone(),
                    "prefix_latents": pref_lat,
                    "prefix_progress": torch.tensor([[float(o) / float(denom) for o in pref_ords]], dtype=torch.float32),
                    "text_hidden_states": th.clone(),
                    "text_valid_mask": tm.clone(),
                    "transitions": torch.tensor(sp["transitions_coords"], dtype=torch.float32).unsqueeze(0),
                    "step_progress": torch.tensor([[float(o) / float(denom) for o in tgt_ords]], dtype=torch.float32),
                },
                "supervision": {
                    "target_latents_proxy": tgt_lat,
                    "true_step_current_latents_proxy": cur_seq,
                },
            }
        )
    return out


def _save_t053_ckpt(
    out_root: Path,
    *,
    arm_key: str,
    seed: int,
    step: int,
    step_offset: int,
    arm_policy: str,
    head_mode: str,
    model: Any,
    opt: Any,
    lr_schedule: Any,
    config_sha256: str,
    schedule_sha256: str,
    optimizer_just_reset: bool,
    device: Any,
) -> dict[str, Any]:
    return t044.save_t044_checkpoint(
        out_root=Path(out_root),
        arm_key=arm_key,
        seed=int(seed),
        step=int(step),
        step_offset=int(step_offset),
        arm_policy=arm_policy,
        head_mode=head_mode,
        local_trained=False,
        anchor_trained=False,
        schedule_sha256=schedule_sha256,
        config_sha256=config_sha256,
        model=model,
        opt=opt,
        lr_schedule=lr_schedule,
        rollout_pos=int(step_offset),
        optimizer_just_reset=bool(optimizer_just_reset),
        device=device,
    )


def _restore_t053_ckpt(
    out_root: Path,
    *,
    ckpt_ref: dict[str, Any],
    model: Any,
    opt: Any,
    lr_schedule: Any,
    expected_config_sha256: str,
    expected_schedule_sha256: str,
    expected_seed: int,
    expected_arm_key: str,
    device: Any,
) -> dict[str, Any]:
    return t044.restore_t044_checkpoint(
        out_root=Path(out_root),
        ckpt_ref=ckpt_ref,
        model=model,
        opt=opt,
        lr_schedule=lr_schedule,
        expected_arm_key=expected_arm_key,
        expected_seed=int(expected_seed),
        expected_schedule_sha256=expected_schedule_sha256,
        expected_config_sha256=expected_config_sha256,
        device=device,
    )


def _build_lr_schedule(core_v1: Any, cfg: t053.T053V2TrainerConfig) -> Any:
    return core_v1.CurriculumLRSchedule(
        stage1_updates=cfg.stage1_updates,
        stage2_updates=cfg.stage2_updates,
        stage1_lr=cfg.stage1_lr,
        stage1_min_lr=cfg.stage1_min_lr,
        stage1_warmup=cfg.stage1_warmup,
        stage2_lr=cfg.stage2_lr,
        stage2_min_lr=cfg.stage2_min_lr,
        stage2_warmup=cfg.stage2_warmup,
        stage3_updates=0,
        stage3_lr=cfg.stage3_lr,
        stage3_min_lr=cfg.stage3_min_lr,
        stage3_warmup=cfg.stage3_warmup,
    )


def _eval_curve_point(
    model: Any,
    eval_items: Sequence[dict[str, Any]],
    *,
    tensors_by_id: Mapping[str, Mapping[str, Any]],
    wrong_text_map: Mapping[str, tuple[Any, Any]],
    fit_mean_delta: Any,
    device: Any,
    global_step: int,
    step_offset: int,
) -> dict[str, Any]:
    ev_p = t053.evaluate_t053_v2_dev_paired(
        model,
        eval_items,
        tensors_by_id=tensors_by_id,
        wrong_text_map=wrong_text_map,
        apply_geofeedback=False,
        independent_rise_mode=False,
        fit_mean_delta=fit_mean_delta,
        device=device,
    )
    return {
        "global_step": int(global_step),
        "step_offset": int(step_offset),
        "video_macro_cos": ev_p["video_macro_cos"],
        "video_macro_sl1": ev_p["video_macro_sl1"],
        "video_macro_mag_log_err": ev_p["video_macro_mag_log_err"],
    }


def _run_t053_v2_training_protocol_core(
    *,
    cfg: t053.T053V2TrainerConfig,
    raw_cfg: Mapping[str, Any],
    train_ids: Sequence[str],
    eval_ids: Sequence[str],
    frames_by_id: Mapping[str, Sequence[int]],
    tensors_by_id: Mapping[str, Any],
    out_root: Path,
    device: Any | None = None,
    resume_policy: Literal["FRESH_ONLY", "RESUME_ALLOWED"] = "FRESH_ONLY",
    attempt_index: int = 1,
    max_stage2_steps_this_attempt: int | None = None,
    raw_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Execute or resume primary 2-arm V3c protocol: Shared Stage 1 -> AdamW reset -> Branched Stage 2 -> Eval."""
    if resume_policy not in ("FRESH_ONLY", "RESUME_ALLOWED"):
        raise t053.T053ConfigError(f"Unsupported resume_policy: {resume_policy!r}")
    if int(attempt_index) < 1 or int(attempt_index) > int(cfg.max_attempts):
        raise t053.T053ConfigError(f"attempt_index={attempt_index} outside [1, {cfg.max_attempts}]")
    if max_stage2_steps_this_attempt is not None and int(max_stage2_steps_this_attempt) <= 0:
        raise t053.T053ConfigError("max_stage2_steps_this_attempt must be > 0 when set")

    rt = _lazy_runtime()
    torch, np, core_v1 = rt["torch"], rt["np"], rt["core_v1"]
    if device is None:
        device = torch.device("cpu")

    # Enforce FP32 strict deterministic precision policy (zero TF32 / AMP)
    if torch.backends.cuda.matmul.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
    if torch.backends.cudnn.allow_tf32:
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    cfg_sha = str(raw_config_sha256) if raw_config_sha256 is not None else t044.sha256_json(dict(raw_cfg))
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    resume_dir = out_root / "resume_state"
    if resume_policy == "FRESH_ONLY" and (resume_dir.exists() or (out_root / "checkpoints").exists()):
        existing = list(resume_dir.glob("*.json")) if resume_dir.exists() else []
        existing_ckpts = list((out_root / "checkpoints").glob("**/*.json")) if (out_root / "checkpoints").exists() else []
        if existing or existing_ckpts:
            raise t053.T053ConfigError(
                "FRESH_ONLY refuses non-empty checkpoint/resume directory; use RESUME_ALLOWED or clean out_dir"
            )
    resume_dir.mkdir(parents=True, exist_ok=True)

    # Fit-mean baseline from train targets ONLY (zero eval access)
    train_deltas = []
    for vid in sorted(train_ids):
        px = tensors_by_id[str(vid)]["proxy"]
        if int(px.size(0)) >= 2:
            train_deltas.append((px[1:] - px[:-1]).reshape(-1, px.size(-1)).mean(dim=0))
    lat_dim = int(tensors_by_id[str(train_ids[0])]["proxy"].size(-1))
    fit_mean_delta = torch.stack(train_deltas, dim=0).mean(dim=0) if train_deltas else torch.zeros((lat_dim,), dtype=torch.float32)

    ev_sorted = sorted(str(v) for v in eval_ids)
    wrong_text_map: dict[str, tuple[Any, Any]] = {}
    if len(ev_sorted) >= 2:
        for idx, vid in enumerate(ev_sorted):
            donor = ev_sorted[(idx + 1) % len(ev_sorted)]
            d_rec = tensors_by_id[donor]
            w_th = d_rec["text_hidden_states"].unsqueeze(0) if d_rec["text_hidden_states"].ndim == 2 else d_rec["text_hidden_states"]
            w_tm = d_rec["text_valid_mask"].unsqueeze(0) if d_rec["text_valid_mask"].ndim == 1 else d_rec["text_valid_mask"]
            wrong_text_map[vid] = (w_th, w_tm)

    eval_items: list[dict[str, Any]] = []
    for idx, vid in enumerate(ev_sorted):
        f_list = list(frames_by_id[vid])
        for k_eval in (1, 2, 4):
            if len(f_list) >= k_eval + 4:
                eval_items.append(
                    t044._sample_t044_rollout_item(
                        vid,
                        f_list,
                        k_steps=k_eval,
                        step_offset=(idx * 3) + k_eval,
                        item_idx=0,
                        seed=17,
                        history_cap=cfg.history_cap,
                    )
                )
        t_anc = min(len(f_list) - 1, 1 + (idx % 4))
        eval_items.append(
            {
                "id_movi": vid,
                "n_frames": len(f_list),
                "k_steps": 1,
                "start_ordinal": 0,
                "prefix_ordinals": [0],
                "target_ordinals": [t_anc],
                "transitions_coords": [t053.schedule_coords_5tuple_safe(len(f_list), 0, t_anc)],
                "history_mode": "anchor_only",
            }
        )

    arm_keys = list(cfg.arms.keys())
    per_seed_arm_results: dict[str, dict[str, Any]] = {}
    any_partial_stop = False

    for seed in cfg.seeds:
        per_seed_arm_results[str(seed)] = {}
        sched_base = t053.build_t053_v2_stage1_stage2_schedule(
            train_ids,
            frames_by_id,
            seed=int(seed),
            stage1_updates=cfg.stage1_updates,
            stage2_updates=cfg.stage2_updates,
            batch_size=cfg.batch_size,
            history_cap=cfg.history_cap,
        )
        base_sched_sha = sched_base["summary"]["schedule_sha256"]

        # Shared Stage 1 per seed (or verified resume from Stage 1 endpoint)
        s1_state_path = resume_dir / f"shared_stage1_seed_{seed}.json"
        if resume_policy == "RESUME_ALLOWED" and s1_state_path.is_file():
            s1_state = t044.strict_json_loads(s1_state_path.read_bytes())
            if s1_state.get("config_sha256") != cfg_sha or s1_state.get("schedule_sha256") != base_sched_sha:
                raise t053.T053ConfigError(f"Shared Stage 1 resume state mismatch for seed {seed}")
            s1_ref = dict(s1_state["ckpt_ref"])
            s1_telem_summary = dict(s1_state["stage1_telemetry"])
        else:
            _seed_everything(int(seed), torch, np)
            model_s1 = core_v1.build_v3_ladder_model(
                cfg.arch_variant,
                d_model=cfg.d_model,
                transition_hidden_dim=min(128, cfg.d_model),
            ).to(device)
            core_v1.apply_t032_arm_init(
                model_s1,
                arm_key="custom_test" if cfg.d_model != 256 else "arm_v3c_dual_context",
                seed=int(seed),
                head_mode="local_only",
            )
            opt_s1, _, active_s1 = t044.create_t044_adamw(
                model_s1,
                head_mode="local_only",
                lr=cfg.stage1_lr,
                weight_decay=cfg.weight_decay,
            )
            lr_sched_s1 = _build_lr_schedule(core_v1, cfg)
            s1_arm = t053.T053V2ArmSpec(arm_key="shared_stage1")
            s1_hist: list[dict[str, Any]] = []
            for idx_u, sp_batch in enumerate(sched_base["stage1_batches"], start=1):
                lr_sched_s1.apply_lr(opt_s1, idx_u)
                b_items = _materialize_batch(sp_batch, tensors_by_id)
                measure_comp = (idx_u == 1) or (idx_u % cfg.component_grad_telemetry_interval == 0) or (idx_u == cfg.stage1_updates)
                s1_hist.append(
                    t053.run_t053_v2_training_step(
                        model_s1,
                        opt_s1,
                        active_s1,
                        b_items,
                        policy="stage1_tf",
                        arm_spec=s1_arm,
                        history_cap=cfg.history_cap,
                        clip_grad_norm=cfg.clip_grad_norm,
                        measure_component_grads=measure_comp,
                        device=device,
                    )
                )
            s1_ref = _save_t053_ckpt(
                out_root,
                arm_key="shared_stage1",
                seed=int(seed),
                step=cfg.stage1_updates,
                step_offset=cfg.stage1_updates,
                arm_policy="stage1_tf",
                head_mode="local_only",
                model=model_s1,
                opt=opt_s1,
                lr_schedule=lr_sched_s1,
                config_sha256=cfg_sha,
                schedule_sha256=base_sched_sha,
                optimizer_just_reset=False,
                device=device,
            )
            s1_telem_summary = t053.summarize_t053_v2_stage_telemetry(s1_hist, clip_grad_norm=cfg.clip_grad_norm)
            t044.atomic_write_json(
                s1_state_path,
                {
                    "schema": t053.T053_V2_CORE_SCHEMA,
                    "seed": int(seed),
                    "config_sha256": cfg_sha,
                    "schedule_sha256": base_sched_sha,
                    "ckpt_ref": s1_ref,
                    "stage1_telemetry": s1_telem_summary,
                },
            )

        for arm_key in arm_keys:
            arm_spec = cfg.arms[arm_key]
            arm_state_path = resume_dir / f"{arm_key}_seed_{seed}.json"

            # Check if arm already completed or has verified partial resume state
            existing_arm_state: dict[str, Any] | None = None
            if resume_policy == "RESUME_ALLOWED" and arm_state_path.is_file():
                existing_arm_state = t044.strict_json_loads(arm_state_path.read_bytes())
                if existing_arm_state.get("config_sha256") != cfg_sha or existing_arm_state.get("schedule_sha256") != base_sched_sha:
                    raise t053.T053ConfigError(f"Arm resume state SHA mismatch for {arm_key} seed {seed}")
                if bool(existing_arm_state.get("completed", False)):
                    # Verify final endpoint checkpoint integrity before accepting cached completion
                    fin_ref = existing_arm_state["final_ckpt_ref"]
                    m_chk = core_v1.build_v3_ladder_model(
                        arm_spec.arch_variant, d_model=cfg.d_model, transition_hidden_dim=min(128, cfg.d_model)
                    ).to(device)
                    core_v1.configure_active_heads(m_chk, arm_spec.head_mode, local_trained=False, anchor_trained=False)
                    o_chk, _, _ = t044.create_t044_adamw(m_chk, head_mode=arm_spec.head_mode, lr=cfg.stage2_lr, weight_decay=cfg.weight_decay)
                    l_chk = _build_lr_schedule(core_v1, cfg)
                    _restore_t053_ckpt(
                        out_root,
                        ckpt_ref=fin_ref,
                        model=m_chk,
                        opt=o_chk,
                        lr_schedule=l_chk,
                        expected_config_sha256=cfg_sha,
                        expected_schedule_sha256=base_sched_sha,
                        expected_seed=int(seed),
                        expected_arm_key=arm_key,
                        device=device,
                    )
                    per_seed_arm_results[str(seed)][arm_key] = dict(existing_arm_state["result"])
                    continue

            _seed_everything(int(seed), torch, np)
            model = core_v1.build_v3_ladder_model(
                arm_spec.arch_variant,
                d_model=cfg.d_model,
                transition_hidden_dim=min(128, cfg.d_model),
            ).to(device)
            core_v1.apply_t032_arm_init(
                model,
                arm_key="custom_test" if cfg.d_model != 256 else "arm_v3c_dual_context",
                seed=int(seed),
                head_mode=arm_spec.head_mode,
            )
            opt, _, active_params = t044.create_t044_adamw(
                model,
                head_mode=arm_spec.head_mode,
                lr=cfg.stage1_lr,
                weight_decay=cfg.weight_decay,
            )
            lr_sched = _build_lr_schedule(core_v1, cfg)

            if existing_arm_state is not None and int(existing_arm_state.get("stage2_completed_offset", 0)) > 0:
                start_s2_off = int(existing_arm_state["stage2_completed_offset"]) + 1
                mid_ref = dict(existing_arm_state["latest_ckpt_ref"])
                core_v1.configure_active_heads(model, arm_spec.head_mode, local_trained=False, anchor_trained=False)
                opt, _, active_params = t044.create_t044_adamw(
                    model, head_mode=arm_spec.head_mode, lr=cfg.stage2_lr, weight_decay=cfg.weight_decay
                )
                lr_sched = _build_lr_schedule(core_v1, cfg)
                _restore_t053_ckpt(
                    out_root,
                    ckpt_ref=mid_ref,
                    model=model,
                    opt=opt,
                    lr_schedule=lr_sched,
                    expected_config_sha256=cfg_sha,
                    expected_schedule_sha256=base_sched_sha,
                    expected_seed=int(seed),
                    expected_arm_key=arm_key,
                    device=device,
                )
                trans_rec = dict(existing_arm_state["transition"])
                s2_hist: list[dict[str, Any]] = list(existing_arm_state["s2_hist"])
                dev_curve: list[dict[str, Any]] = list(existing_arm_state["dev_curve"])
                periodic_ckpts: list[dict[str, Any]] = list(existing_arm_state["periodic_ckpts"])
                resumed_from_offset = start_s2_off - 1
            else:
                _restore_t053_ckpt(
                    out_root,
                    ckpt_ref=s1_ref,
                    model=model,
                    opt=opt,
                    lr_schedule=lr_sched,
                    expected_config_sha256=cfg_sha,
                    expected_schedule_sha256=base_sched_sha,
                    expected_seed=int(seed),
                    expected_arm_key="shared_stage1",
                    device=device,
                )
                trans_rec = core_v1.execute_stage_transition(
                    opt,
                    lr_sched,
                    from_stage=1,
                    to_stage=2,
                    step_at_boundary=cfg.stage1_updates,
                )
                start_s2_off = 1
                s2_hist = []
                dev_curve = []
                periodic_ckpts = []
                resumed_from_offset = 0

            steps_done_this_attempt = 0
            stopped_mid_stage2 = False
            for st_off in range(start_s2_off, cfg.stage2_updates + 1):
                sp_batch = sched_base["stage2_batches"][st_off - 1]
                global_step = cfg.stage1_updates + st_off
                lr_sched.apply_lr(opt, global_step)
                b_items = _materialize_batch(sp_batch, tensors_by_id)
                measure_comp = (
                    (st_off == 1)
                    or (st_off % cfg.component_grad_telemetry_interval == 0)
                    or (st_off == cfg.stage2_updates)
                )
                st_res = t053.run_t053_v2_training_step(
                    model,
                    opt,
                    active_params,
                    b_items,
                    policy=arm_spec.stage2_policy,
                    arm_spec=arm_spec,
                    history_cap=cfg.history_cap,
                    clip_grad_norm=cfg.clip_grad_norm,
                    measure_component_grads=measure_comp,
                    device=device,
                )
                st_res["global_step"] = int(global_step)
                st_res["step_offset"] = int(st_off)
                s2_hist.append(st_res)
                steps_done_this_attempt += 1

                if cfg.checkpoint_interval_updates > 0 and (global_step % cfg.checkpoint_interval_updates == 0) and st_off < cfg.stage2_updates:
                    p_ref = _save_t053_ckpt(
                        out_root,
                        arm_key=arm_key,
                        seed=int(seed),
                        step=global_step,
                        step_offset=st_off,
                        arm_policy=arm_spec.stage2_policy,
                        head_mode=arm_spec.head_mode,
                        model=model,
                        opt=opt,
                        lr_schedule=lr_sched,
                        config_sha256=cfg_sha,
                        schedule_sha256=base_sched_sha,
                        optimizer_just_reset=False,
                        device=device,
                    )
                    periodic_ckpts.append(p_ref)

                if cfg.eval_interval_updates > 0 and (global_step % cfg.eval_interval_updates == 0) and st_off < cfg.stage2_updates:
                    dev_curve.append(
                        _eval_curve_point(
                            model,
                            eval_items,
                            tensors_by_id=tensors_by_id,
                            wrong_text_map=wrong_text_map,
                            fit_mean_delta=fit_mean_delta,
                            device=device,
                            global_step=global_step,
                            step_offset=st_off,
                        )
                    )

                if (
                    max_stage2_steps_this_attempt is not None
                    and steps_done_this_attempt >= int(max_stage2_steps_this_attempt)
                    and st_off < cfg.stage2_updates
                ):
                    mid_ckpt_ref = _save_t053_ckpt(
                        out_root,
                        arm_key=arm_key,
                        seed=int(seed),
                        step=global_step,
                        step_offset=st_off,
                        arm_policy=arm_spec.stage2_policy,
                        head_mode=arm_spec.head_mode,
                        model=model,
                        opt=opt,
                        lr_schedule=lr_sched,
                        config_sha256=cfg_sha,
                        schedule_sha256=base_sched_sha,
                        optimizer_just_reset=False,
                        device=device,
                    )
                    t044.atomic_write_json(
                        arm_state_path,
                        {
                            "schema": t053.T053_V2_CORE_SCHEMA,
                            "seed": int(seed),
                            "arm_key": arm_key,
                            "config_sha256": cfg_sha,
                            "schedule_sha256": base_sched_sha,
                            "completed": False,
                            "attempt_index": int(attempt_index),
                            "stage2_completed_offset": int(st_off),
                            "latest_ckpt_ref": mid_ckpt_ref,
                            "transition": trans_rec,
                            "s2_hist": s2_hist,
                            "dev_curve": dev_curve,
                            "periodic_ckpts": periodic_ckpts,
                        },
                    )
                    stopped_mid_stage2 = True
                    any_partial_stop = True
                    break

            if stopped_mid_stage2:
                per_seed_arm_results[str(seed)][arm_key] = {
                    "status": "PAUSED_CHECKPOINT_SAVED",
                    "attempt_index": int(attempt_index),
                    "stage2_completed_offset": len(s2_hist),
                    "resumed_from_offset": resumed_from_offset,
                    "stage2_telemetry": t053.summarize_t053_v2_stage_telemetry(s2_hist, clip_grad_norm=cfg.clip_grad_norm),
                }
                break

            final_step = cfg.stage1_updates + cfg.stage2_updates
            ckpt_rec = _save_t053_ckpt(
                out_root,
                arm_key=arm_key,
                seed=int(seed),
                step=final_step,
                step_offset=cfg.stage2_updates,
                arm_policy=arm_spec.stage2_policy,
                head_mode=arm_spec.head_mode,
                model=model,
                opt=opt,
                lr_schedule=lr_sched,
                config_sha256=cfg_sha,
                schedule_sha256=base_sched_sha,
                optimizer_just_reset=False,
                device=device,
            )

            ev_causal = t053.evaluate_t053_v2_dev_paired(
                model,
                eval_items,
                tensors_by_id=tensors_by_id,
                wrong_text_map=wrong_text_map,
                apply_geofeedback=False,
                independent_rise_mode=False,
                fit_mean_delta=fit_mean_delta,
                device=device,
            )
            ev_indep = t053.evaluate_t053_v2_dev_paired(
                model,
                eval_items,
                tensors_by_id=tensors_by_id,
                wrong_text_map=wrong_text_map,
                apply_geofeedback=False,
                independent_rise_mode=True,
                fit_mean_delta=fit_mean_delta,
                device=device,
            )
            dev_curve.append(
                {
                    "global_step": int(final_step),
                    "step_offset": int(cfg.stage2_updates),
                    "video_macro_cos": ev_causal["video_macro_cos"],
                    "video_macro_sl1": ev_causal["video_macro_sl1"],
                    "video_macro_mag_log_err": ev_causal["video_macro_mag_log_err"],
                    "endpoint": True,
                }
            )

            blocks = core_v1.classify_ladder_param_blocks(model)
            s2_telem_summary = t053.summarize_t053_v2_stage_telemetry(s2_hist, clip_grad_norm=cfg.clip_grad_norm)
            arm_res = {
                "status": "COMPLETED",
                "attempt_index": int(attempt_index),
                "resumed_from_offset": resumed_from_offset,
                "transition": trans_rec,
                "final_step": int(final_step),
                "final_model_sha256": core_v1._params_digest_subset(blocks["all_params"], torch),
                "ckpt_manifest_sha256": ckpt_rec["checkpoint_manifest_sha256"],
                "stage1_telemetry": s1_telem_summary,
                "stage2_telemetry": s2_telem_summary,
                "stage2_last": s2_hist[-1],
                "stage3_count": 0,
                "eval_causal": ev_causal,
                "eval_independent_rise": ev_indep,
                "dev_curve": dev_curve,
                "periodic_ckpt_count": len(periodic_ckpts),
                "schedule_summary": sched_base["summary"],
            }
            per_seed_arm_results[str(seed)][arm_key] = arm_res
            t044.atomic_write_json(
                arm_state_path,
                {
                    "schema": t053.T053_V2_CORE_SCHEMA,
                    "seed": int(seed),
                    "arm_key": arm_key,
                    "config_sha256": cfg_sha,
                    "schedule_sha256": base_sched_sha,
                    "completed": True,
                    "attempt_index": int(attempt_index),
                    "stage2_completed_offset": int(cfg.stage2_updates),
                    "final_ckpt_ref": ckpt_rec,
                    "result": arm_res,
                },
            )
        if any_partial_stop:
            break

    if any_partial_stop:
        return {
            "schema": T053_V2_RUNNER_SCHEMA,
            "status": "PARTIAL_CHECKPOINT_SAVED",
            "attempt_index": int(attempt_index),
            "config_sha256": cfg_sha,
            "per_seed_arm_results": per_seed_arm_results,
            "bootstrap_summary": {},
        }

    bootstrap_summary: dict[str, Any] = {}
    a_lhs, a_rhs = arm_keys[0], arm_keys[1]
    for seed in cfg.seeds:
        e0 = per_seed_arm_results[str(seed)][a_lhs]["eval_causal"]
        e1 = per_seed_arm_results[str(seed)][a_rhs]["eval_causal"]
        bootstrap_summary[f"seed_{seed}:{a_rhs}_minus_{a_lhs}:cos"] = t053.paired_video_bootstrap_b2000_rng17(
            e0["per_video_cos"], e1["per_video_cos"]
        )
        bootstrap_summary[f"seed_{seed}:{a_rhs}_minus_{a_lhs}:sl1"] = t053.paired_video_bootstrap_b2000_rng17(
            e0["per_video_sl1"], e1["per_video_sl1"]
        )
        bootstrap_summary[f"seed_{seed}:{a_rhs}_minus_{a_lhs}:mag_ratio_err"] = t053.paired_video_bootstrap_b2000_rng17(
            e0["per_video_mag_ratio_err"], e1["per_video_mag_ratio_err"]
        )

    return {
        "schema": T053_V2_RUNNER_SCHEMA,
        "status": "COMPLETED",
        "attempt_index": int(attempt_index),
        "config_sha256": cfg_sha,
        "per_seed_arm_results": per_seed_arm_results,
        "bootstrap_summary": bootstrap_summary,
    }


def _cmd_check_config(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).resolve()
    raw_bytes = cfg_path.read_bytes()
    raw_cfg = t044.strict_json_loads(raw_bytes)
    cfg = t053.validate_t053_v2_config(raw_cfg, allow_synthetic_dim=bool(args.allow_synthetic_dim))
    out = {
        "schema": T053_V2_RUNNER_SCHEMA,
        "command": "check-config",
        "status": "OK",
        "config_sha256": t044.sha256_bytes(raw_bytes),
        "profile_name": cfg.profile_name,
        "authorization_policy": cfg.authorization_policy,
        "precision_policy": cfg.precision_policy,
        "legal_train_partition": cfg.legal_train_partition,
        "expected_train_video_count": cfg.expected_train_video_count,
        "arch_variant": cfg.arch_variant,
        "d_model": cfg.d_model,
        "arms": list(cfg.arms.keys()),
        "seeds": list(cfg.seeds),
        "stage1_updates": cfg.stage1_updates,
        "stage2_updates": cfg.stage2_updates,
        "stage3_updates": cfg.stage3_updates,
        "max_updates_total": cfg.max_updates_total,
        "reserve23_sealed": cfg.reserve23_sealed,
        "heldout50_sealed": cfg.heldout50_sealed,
        "excluded13_sealed": cfg.excluded13_sealed,
        "secondary_compatibility_profile_active": cfg.secondary_compatibility_profile_active,
        "geofeedback_training_active": cfg.geofeedback_training_active,
        "optional_stage3_active": cfg.optional_stage3_active,
        "thermal_profile_id": cfg.hardware_and_thermal_profile["thermal_profile_id"],
        "gpu_temp_start_max_c": cfg.hardware_and_thermal_profile["gpu_temp_start_max_c"],
        "gpu_temp_watchdog_max_c": cfg.hardware_and_thermal_profile["gpu_temp_watchdog_max_c"],
        "gpu_temp_policy_abort_c": cfg.hardware_and_thermal_profile["gpu_temp_policy_abort_c"],
        "torch_imported": "torch" in sys.modules,
        "numpy_imported": "numpy" in sys.modules,
        "clearml_imported": "clearml" in sys.modules,
    }
    print(json.dumps(t044.sanitize_host_text_or_obj(out), indent=2, sort_keys=True))
    return 0


_LIGHT_EXCLUDED_KEYS = (
    "train364_ids",
    "reserve23_ids",
    "dev50_ids",
    "heldout50_ids",
    "excluded13_ids",
    "sealed_ids",
    "id_to_record_key",
    "frames_by_id",
)


def _cmd_audit_metadata(args: argparse.Namespace) -> int:
    audit = t053.audit_500_1_metadata_only_v2(
        adapter_dir=Path(args.adapter_dir).resolve(),
        splits_dir=Path(args.splits_dir).resolve(),
        exclusion_manifest_path=Path(args.exclusion_manifest).resolve(),
        rem215_manifest_path=Path(args.rem215_manifest).resolve(),
    )
    light = {k: v for k, v in audit.items() if k not in _LIGHT_EXCLUDED_KEYS}
    light["torch_imported"] = "torch" in sys.modules
    light["numpy_imported"] = "numpy" in sys.modules
    light["clearml_imported"] = "clearml" in sys.modules
    if args.out_json:
        t044.atomic_write_json(Path(args.out_json), t044.sanitize_host_text_or_obj(light))
    print(json.dumps(t044.sanitize_host_text_or_obj(light), indent=2, sort_keys=True))
    return 0


def _cmd_describe_plan(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).resolve()
    raw_bytes = cfg_path.read_bytes()
    raw_cfg = t044.strict_json_loads(raw_bytes)
    cfg = t053.validate_t053_v2_config(raw_cfg, allow_synthetic_dim=bool(args.allow_synthetic_dim))

    if args.adapter_dir:
        audit = t053.audit_500_1_metadata_only_v2(
            adapter_dir=Path(args.adapter_dir).resolve(),
            splits_dir=Path(args.splits_dir).resolve(),
            exclusion_manifest_path=Path(args.exclusion_manifest).resolve(),
            rem215_manifest_path=Path(args.rem215_manifest).resolve(),
        )
        train_ids = list(audit["train364_ids"])
        frames_by_id = dict(audit["frames_by_id"])
        meta_summary = {k: v for k, v in audit.items() if k not in _LIGHT_EXCLUDED_KEYS}
    else:
        n_syn = int(args.synthetic_n_videos)
        train_ids = [f"syn_{i:03d}" for i in range(n_syn)]
        frames_by_id = {v: list(range(16 + (i % 9))) for i, v in enumerate(train_ids)}
        meta_summary = {"mode": "SYNTHETIC_IDS_DRY_PLAN", "n_videos": n_syn, "payload_bytes_read": 0}

    per_seed_sched: dict[str, Any] = {}
    for seed in cfg.seeds:
        sc = t053.build_t053_v2_stage1_stage2_schedule(
            train_ids,
            frames_by_id,
            seed=int(seed),
            stage1_updates=cfg.stage1_updates,
            stage2_updates=cfg.stage2_updates,
            batch_size=cfg.batch_size,
            history_cap=cfg.history_cap,
        )
        per_seed_sched[f"seed_{seed}"] = sc["summary"]

    budget = t053.compute_t053_v2_resource_and_thermal_budget(cfg, schedule_summaries=per_seed_sched)
    plan = {
        "schema": T053_V2_RUNNER_SCHEMA,
        "command": "describe-plan",
        "status": "PROSPECTIVE_V2_VERIFIED_NOT_EXECUTED",
        "config_sha256": t044.sha256_bytes(raw_bytes),
        "profile_name": cfg.profile_name,
        "metadata_audit": meta_summary,
        "per_seed_schedule_summaries": per_seed_sched,
        "resource_and_thermal_budget": budget,
    }
    clean_plan = t044.sanitize_host_text_or_obj(plan)
    if args.out_json:
        t044.atomic_write_json(Path(args.out_json), clean_plan)
    print(json.dumps(clean_plan, indent=2, sort_keys=True))
    return 0


def _verify_manifest_cli_common(args: argparse.Namespace) -> tuple[dict[str, Any], t053.T053V2TrainerConfig, str, dict[str, Any], dict[str, Any]]:
    cfg_path = Path(args.config).resolve()
    raw_bytes = cfg_path.read_bytes()
    config_sha = t044.sha256_bytes(raw_bytes)
    raw_cfg = t044.strict_json_loads(raw_bytes)
    cfg = t053.validate_t053_v2_config(raw_cfg, allow_synthetic_dim=bool(args.allow_synthetic_dim))
    if not args.execution_manifest:
        raise t053.T053ExecutionAuthError("EXECUTION_MANIFEST_REQUIRED")
    man_path = Path(args.execution_manifest).resolve()
    if not man_path.is_file():
        raise t053.T053ExecutionAuthError(f"EXECUTION_MANIFEST_NOT_FOUND:{man_path.name}")
    m_doc = t044.strict_json_loads(man_path.read_bytes())
    auth = t053.verify_t053_v2_execution_manifest(m_doc, cfg_raw=raw_cfg, config_sha256=config_sha, script_dir=SCRIPT_DIR)
    return raw_cfg, cfg, config_sha, m_doc, auth


def _cmd_verify_execution_manifest(args: argparse.Namespace) -> int:
    try:
        _, _, _, _, auth = _verify_manifest_cli_common(args)
        print(json.dumps(t044.sanitize_host_text_or_obj({"schema": T053_V2_RUNNER_SCHEMA, "status": "AUTHORIZED", "auth": auth}), indent=2, sort_keys=True))
        return 0
    except t053.T053ExecutionAuthError as exc:
        print(json.dumps({"schema": T053_V2_RUNNER_SCHEMA, "status": "DENIED_FAIL_CLOSED", "reason": str(exc)}, indent=2, sort_keys=True), file=sys.stderr)
        return 3


class _T053V2NonceLedger:
    """Flock-protected one-shot nonce ledger with monotonic RESUME_ALLOWED on PARTIAL_PAUSED only."""

    def __init__(self, ledger_path: Path, config_sha256: str) -> None:
        self.path = Path(ledger_path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.config_sha256 = str(config_sha256)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked():
            if not self.path.is_file():
                t044.atomic_write_json(self.path, {"schema": T053_V2_RUNNER_SCHEMA, "entries": {}})

    @contextmanager
    def _locked(self) -> Any:
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def _load(self) -> dict[str, Any]:
        return t044.strict_json_loads(self.path.read_bytes())

    def reserve(self, nonce: str, *, resume_policy: str, attempt_index: int) -> None:
        with self._locked():
            doc = self._load()
            entries = dict(doc.get("entries", {}))
            nonce_hash = hashlib.sha256(nonce.encode("utf-8")).hexdigest()
            existing = entries.get(nonce_hash)
            if existing is not None:
                st = str(existing.get("status", ""))
                prev_attempt = int(existing.get("attempt_index", 1))
                if st == "COMPLETED":
                    raise t053.T053ExecutionAuthError("NONCE_ALREADY_CONSUMED_COMPLETED")
                if st == "ABORTED":
                    raise t053.T053ExecutionAuthError("NONCE_ABORTED_CANNOT_BE_REUSED")
                if st == "RESERVED":
                    raise t053.T053ExecutionAuthError("NONCE_ALREADY_RESERVED")
                if st == "PARTIAL_PAUSED":
                    if resume_policy != "RESUME_ALLOWED":
                        raise t053.T053ExecutionAuthError("NONCE_REQUIRES_RESUME_ALLOWED")
                    if int(attempt_index) <= prev_attempt:
                        raise t053.T053ExecutionAuthError(
                            f"NONCE_RESUME_REQUIRES_STRICTLY_GREATER_ATTEMPT:{attempt_index}<={prev_attempt}"
                        )
                else:
                    raise t053.T053ExecutionAuthError(f"NONCE_INVALID_PRIOR_STATE:{st}")
            entries[nonce_hash] = {
                "status": "RESERVED",
                "config_sha256": self.config_sha256,
                "attempt_index": int(attempt_index),
                "reserved_at_utc": utc_now_iso(),
            }
            t044.atomic_write_json(self.path, {"schema": T053_V2_RUNNER_SCHEMA, "entries": entries})

    def finalize(self, nonce: str, *, status: str, reason: str, attempt_index: int) -> None:
        with self._locked():
            doc = self._load()
            entries = dict(doc.get("entries", {}))
            nonce_hash = hashlib.sha256(nonce.encode("utf-8")).hexdigest()
            rec = dict(entries.get(nonce_hash, {}))
            rec.update(
                {
                    "status": str(status),
                    "reason": str(reason),
                    "attempt_index": int(attempt_index),
                    "finalized_at_utc": utc_now_iso(),
                }
            )
            entries[nonce_hash] = rec
            t044.atomic_write_json(self.path, {"schema": T053_V2_RUNNER_SCHEMA, "entries": entries})


def _cmd_run_full_train(args: argparse.Namespace) -> int:
    try:
        raw_cfg, cfg, config_sha, m_doc, auth = _verify_manifest_cli_common(args)
    except t053.T053ExecutionAuthError as exc:
        print(json.dumps({"schema": T053_V2_RUNNER_SCHEMA, "status": "DENIED_FAIL_CLOSED", "reason": str(exc)}, indent=2, sort_keys=True), file=sys.stderr)
        return 3

    if args.dry_run_manifest_only:
        print(json.dumps(t044.sanitize_host_text_or_obj({"schema": T053_V2_RUNNER_SCHEMA, "status": "MANIFEST_AUTHORIZED_DRY_RUN", "auth": auth}), indent=2, sort_keys=True))
        return 0

    for req_name in ("adapter_dir", "splits_dir", "exclusion_manifest", "rem215_manifest", "out_dir", "nonce_ledger"):
        if not getattr(args, req_name):
            raise t053.T053ConfigError(f"--{req_name.replace('_', '-')} is required for run-full-train")

    nonce = str(m_doc["nonce"]).strip()
    ledger = _T053V2NonceLedger(Path(args.nonce_ledger).resolve(), config_sha)
    try:
        ledger.reserve(nonce, resume_policy=str(args.resume_policy), attempt_index=int(args.attempt_index))
    except t053.T053ExecutionAuthError as exc:
        print(json.dumps({"schema": T053_V2_RUNNER_SCHEMA, "status": "DENIED_NONCE_REPLAY", "reason": str(exc)}, indent=2, sort_keys=True), file=sys.stderr)
        return 3

    try:
        rt = _lazy_runtime()
        torch = rt["torch"]
        device = torch.device(args.device)
        loaded = t053.load_500_1_legal_split_tensors_v2(
            adapter_dir=Path(args.adapter_dir).resolve(),
            splits_dir=Path(args.splits_dir).resolve(),
            exclusion_manifest_path=Path(args.exclusion_manifest).resolve(),
            rem215_manifest_path=Path(args.rem215_manifest).resolve(),
            open_dev50=True,
            open_reserve23=False,
            open_heldout50=False,
            open_excluded13=False,
        )
        audit = loaded["audit"]
        out_dir = Path(args.out_dir).resolve()
        run_res = _run_t053_v2_training_protocol_core(
            cfg=cfg,
            raw_cfg=raw_cfg,
            train_ids=list(audit["train364_ids"]),
            eval_ids=list(audit["dev50_ids"]),
            frames_by_id=dict(audit["frames_by_id"]),
            tensors_by_id=loaded["tensors"],
            out_root=out_dir,
            device=device,
            resume_policy=args.resume_policy,
            attempt_index=int(args.attempt_index),
            max_stage2_steps_this_attempt=(
                int(args.max_stage2_steps_this_attempt) if args.max_stage2_steps_this_attempt is not None else None
            ),
            raw_config_sha256=config_sha,
        )
        if run_res["status"] == "COMPLETED":
            ledger.finalize(nonce, status="COMPLETED", reason="RUN_FULL_TRAIN_COMPLETED", attempt_index=int(args.attempt_index))
        else:
            ledger.finalize(nonce, status="PARTIAL_PAUSED", reason="CHECKPOINT_SAVED_FOR_RESUME", attempt_index=int(args.attempt_index))
        out_payload = t044.sanitize_host_text_or_obj(
            {
                "schema": T053_V2_RUNNER_SCHEMA,
                "status": run_res["status"],
                "auth": auth,
                "custody": {
                    "legal_train_partition": "TRAIN364",
                    "train_videos_loaded": len(audit["train364_ids"]),
                    "eval_videos_loaded": len(audit["dev50_ids"]),
                    "reserve23_sealed": True,
                    "heldout50_sealed": True,
                    "excluded13_sealed": True,
                },
                "training_result": run_res,
            }
        )
        t044.atomic_write_json(out_dir / "t053_v2_run_summary.json", out_payload)
        print(json.dumps(out_payload, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        try:
            ledger.finalize(nonce, status="ABORTED", reason=f"RUNTIME_ERROR:{exc}", attempt_index=int(args.attempt_index))
        except Exception:
            pass
        raise


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="STC-T053 V2 Final Exact Execution Runner")
    sub = p.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("check-config")
    pc.add_argument("--config", required=True)
    pc.add_argument("--allow-synthetic-dim", action="store_true")

    pa = sub.add_parser("audit-metadata")
    pa.add_argument("--adapter-dir", required=True)
    pa.add_argument("--splits-dir", required=True)
    pa.add_argument("--exclusion-manifest", required=True)
    pa.add_argument("--rem215-manifest", required=True)
    pa.add_argument("--out-json", default="")

    pd = sub.add_parser("describe-plan")
    pd.add_argument("--config", required=True)
    pd.add_argument("--allow-synthetic-dim", action="store_true")
    pd.add_argument("--adapter-dir", default="")
    pd.add_argument("--splits-dir", default="")
    pd.add_argument("--exclusion-manifest", default="")
    pd.add_argument("--rem215-manifest", default="")
    pd.add_argument("--synthetic-n-videos", type=int, default=16)
    pd.add_argument("--out-json", default="")

    pv = sub.add_parser("verify-execution-manifest")
    pv.add_argument("--config", required=True)
    pv.add_argument("--execution-manifest", default="")
    pv.add_argument("--allow-synthetic-dim", action="store_true")

    pr = sub.add_parser("run-full-train")
    pr.add_argument("--config", required=True)
    pr.add_argument("--execution-manifest", default="")
    pr.add_argument("--adapter-dir", default="")
    pr.add_argument("--splits-dir", default="")
    pr.add_argument("--exclusion-manifest", default="")
    pr.add_argument("--rem215-manifest", default="")
    pr.add_argument("--out-dir", default="")
    pr.add_argument("--nonce-ledger", default="")
    pr.add_argument("--device", default="cpu")
    pr.add_argument("--resume-policy", default="FRESH_ONLY", choices=("FRESH_ONLY", "RESUME_ALLOWED"))
    pr.add_argument("--attempt-index", type=int, default=1)
    pr.add_argument("--max-stage2-steps-this-attempt", type=int, default=None)
    pr.add_argument("--allow-synthetic-dim", action="store_true")
    pr.add_argument("--dry-run-manifest-only", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check-config":
        return _cmd_check_config(args)
    if args.command == "audit-metadata":
        return _cmd_audit_metadata(args)
    if args.command == "describe-plan":
        return _cmd_describe_plan(args)
    if args.command == "verify-execution-manifest":
        return _cmd_verify_execution_manifest(args)
    if args.command == "run-full-train":
        return _cmd_run_full_train(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
