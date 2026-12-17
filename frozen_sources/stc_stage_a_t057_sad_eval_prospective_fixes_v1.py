#!/usr/bin/env python3
"""Additive prospective fixes for Stage-A T057-SAD evaluator schema, completeness, and G1 gate reporting.

This standalone module does NOT modify or rerun the pinned T057 evaluator (`stc_stage_a_t057_sad_eval_v1.py`).
It resolves three defects documented in STC_T057_DS_ACCEPTANCE_AND_NATIVE_VISUAL_TASK_20261214.md for future use:
1. Arm-label alias normalization (`'A'/'arm_a'/'arm_a_sl1_local'`, `'B'/'arm_b'/'arm_b_sl1_dir_mag'`,
   `'C'/'arm_c'/'arm_c_sad_sl1_stepaware_dir_mag'`).
2. Fail-closed D1 completeness denominator checks (`30/30` native C0/C1 pairs, `15/15` each, `5/5` per seed/context,
   `3/3` complete G1 cohorts).
3. Unconditional `g1_veto_triggered = not bool(g1_pass)` decoupled from `t2_pass` so G1 failure is never masked.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

PROSPECTIVE_FIX_SCHEMA = "stage-a-t057-sad-eval-prospective-fixes-v1"

_ARM_ALIASES: dict[str, str] = {
    "a": "A",
    "arm_a": "A",
    "arm_a_sl1_local": "A",
    "b": "B",
    "arm_b": "B",
    "arm_b_sl1_dir_mag": "B",
    "c": "C",
    "arm_c": "C",
    "arm_c_sad_sl1_stepaware_dir_mag": "C",
}


def normalize_arm_short(val: str) -> str:
    """Normalize arm label aliases to canonical short codes ('A', 'B', 'C')."""
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Invalid empty arm label: {val!r}")
    key = val.strip().lower()
    if key not in _ARM_ALIASES:
        raise ValueError(f"Unrecognized arm label: {val!r}")
    return _ARM_ALIASES[key]


def check_d1_completeness(
    native_rows: Sequence[Mapping[str, Any]],
    gram_rows: Sequence[Mapping[str, Any]],
    *,
    expected_seeds: Sequence[int] = (17, 42, 101),
    expected_prompts_per_cohort: int = 5,
    required_contexts: Sequence[str] = ("C0", "C1"),
    g1_context: str = "C1",
    g1_step: str = "hS",
) -> dict[str, Any]:
    """Fail-closed completeness verification for D1 native pairs and G1 spectral cohorts."""
    seed_set = {int(s) for s in expected_seeds}
    ctx_set = set(required_contexts)

    per_seed_ctx: dict[str, int] = {}
    for s in sorted(seed_set):
        for c in required_contexts:
            per_seed_ctx[f"s{s}_{c}"] = 0

    seen_native: set[tuple[int, str, str]] = set()
    for row in native_rows:
        try:
            s = int(row["seed"])
            c = str(row["context_id"]).strip()
            pid = str(row["prompt_id"]).strip()
        except (KeyError, ValueError, TypeError):
            continue
        if s not in seed_set or c not in ctx_set or not pid:
            continue
        key = (s, c, pid)
        if key not in seen_native:
            seen_native.add(key)
            per_seed_ctx[f"s{s}_{c}"] += 1

    native_c0_valid = sum(per_seed_ctx[f"s{s}_C0"] for s in sorted(seed_set)) if "C0" in ctx_set else 0
    native_c1_valid = sum(per_seed_ctx[f"s{s}_C1"] for s in sorted(seed_set)) if "C1" in ctx_set else 0
    expected_per_ctx = len(seed_set) * int(expected_prompts_per_cohort)
    expected_total = len(seed_set) * len(ctx_set) * int(expected_prompts_per_cohort)
    native_valid_total = len(seen_native)

    g1_seeds_complete: set[int] = set()
    for row in gram_rows:
        try:
            s = int(row["seed"])
            c = str(row["context_id"]).strip()
            st = str(row["step_id"]).strip()
            n_prompts = int(row.get("n_prompts", expected_prompts_per_cohort))
        except (KeyError, ValueError, TypeError):
            continue
        if s in seed_set and c == g1_context and st == g1_step and n_prompts >= int(expected_prompts_per_cohort):
            g1_seeds_complete.add(s)

    native_cells_ok = all(cnt == int(expected_prompts_per_cohort) for cnt in per_seed_ctx.values())
    g1_cohorts_ok = len(g1_seeds_complete) == len(seed_set)
    completeness_ok = bool(native_valid_total == expected_total and native_cells_ok and g1_cohorts_ok)

    return {
        "schema": PROSPECTIVE_FIX_SCHEMA,
        "completeness_ok": completeness_ok,
        "native_c0_c1_valid_pairs": native_valid_total,
        "native_c0_c1_expected": expected_total,
        "native_c0_valid_count": native_c0_valid,
        "native_c1_valid_count": native_c1_valid,
        "expected_per_context": expected_per_ctx,
        "per_seed_context_counts": per_seed_ctx,
        "g1_complete_cohorts": len(g1_seeds_complete),
        "g1_expected_cohorts": len(seed_set),
    }


def evaluate_g1_and_decision(
    *,
    t1_pass: bool,
    t2_pass: bool,
    t3_pass: bool,
    m1_pass: bool,
    m2_pass: bool,
    m3_pass: bool,
    g1_pass: bool,
    completeness_ok: bool,
) -> dict[str, Any]:
    """Evaluate overall gate verdict with unconditional G1 veto reporting (independent of T2)."""
    g1_veto_triggered = not bool(g1_pass)
    mandatory_all_pass = all(
        bool(x) for x in (t1_pass, t2_pass, t3_pass, m1_pass, m3_pass, g1_pass)
    )
    if not bool(completeness_ok):
        outcome = "INCOMPLETE_AUDIT_REJECT"
    elif g1_veto_triggered or not mandatory_all_pass:
        outcome = "REJECT_ARM_C"
    else:
        outcome = "ACCEPT_ARM_C"

    return {
        "schema": PROSPECTIVE_FIX_SCHEMA,
        "completeness_ok": bool(completeness_ok),
        "g1_pass": bool(g1_pass),
        "g1_veto_triggered": g1_veto_triggered,
        "g1_veto_decoupled_from_t2": True,
        "m2_descriptive_pass": bool(m2_pass),
        "mandatory_gates_all_pass": mandatory_all_pass,
        "decision_outcome": outcome,
    }
