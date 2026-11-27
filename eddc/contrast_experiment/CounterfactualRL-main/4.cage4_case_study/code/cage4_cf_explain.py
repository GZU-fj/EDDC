#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CounterfactualRL-style explanations for saved CAGE4 DRL v2 trajectories.

The original CounterfactualRL implementation targets continuous-action RL.
This CAGE4 case study keeps the counterfactual objective but searches over
binary host security-state features for a discrete-action Cybermonics policy.
No CAGE4 environment reset/step or model training is performed.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cage4_adapter import (
    DEFAULT_CYBORG_PATH,
    DEFAULT_DEVICE,
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    DEFAULT_WEIGHTS_DIR,
    StateTensorCache,
    action_name,
    actor_probs,
    bool_from_blocked,
    expand_output_dir,
    is_obs_pair,
    iter_trajectory,
    load_action_maps,
    load_agents,
    load_step_context,
    log,
    missing_required_record_fields,
    prepare_output_dir,
    preflight,
    require_dir,
    require_file,
    resolve_existing_dir,
)
from cage4_feature_space import (
    DEFAULT_MUTABLE_BITS,
    FeatureUnit,
    build_feature_metadata,
    build_grounding_refs,
    extract_feature_vector,
    mutable_feature_indices,
    normalize_mutable_bits,
    replace_feature_vector,
)
from cage4_outputs import (
    METHOD,
    OUTPUT_JSONL,
    OUTPUT_SUMMARY,
    OUTPUT_TABLE,
    CFSummary,
    add_error,
    validate_outputs,
    write_summary,
    write_table,
)


RELATIVE_DROP_THRESHOLD = 0.2
PROBABILITY_EPSILON = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a CounterfactualRL-style CAGE4 case study over saved DRL v2 "
            "trajectories. The script only reads offline tensors and performs "
            "Cybermonics actor forward passes."
        )
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Trajectory v2 dataset directory containing trajectory.jsonl and state_tensors/.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Output directory. '*' is replaced with a timestamp.",
    )
    parser.add_argument(
        "--cyborg-path",
        default=str(DEFAULT_CYBORG_PATH),
        help="Path to cage-challenge-4 so Cybermonics actor classes can be imported.",
    )
    parser.add_argument(
        "--weights-dir",
        default=str(DEFAULT_WEIGHTS_DIR),
        help="Directory containing Cybermonics gnn_ppo-0.pt ... gnn_ppo-4.pt.",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Number of ranked units to keep.")
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Explain at most this many unblocked records; omit for full run.",
    )
    parser.add_argument(
        "--episode",
        type=int,
        default=None,
        help="Explain only records from this episode; omit for all episodes.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Reserved for reproducible tie breaks.")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Torch device, typically cpu.")
    parser.add_argument(
        "--state-cache-size",
        type=int,
        default=1,
        help="Number of episode .pt files to keep in memory.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=100,
        help="Print progress every N explained records; 0 disables progress.",
    )
    parser.add_argument("--fail-fast", action="store_true", help="Stop on the first per-record error.")
    parser.add_argument(
        "--max-changes",
        type=int,
        default=5,
        help="Maximum number of host-state bits to flip in the greedy counterfactual.",
    )
    parser.add_argument(
        "--target-drop",
        type=float,
        default=0.2,
        help="Required drop in the original action probability for success.",
    )
    parser.add_argument(
        "--candidate-pool",
        type=int,
        default=50,
        help="Number of single-feature candidates retained before greedy combination.",
    )
    parser.add_argument(
        "--mutable-bits",
        default=",".join(DEFAULT_MUTABLE_BITS),
        help="Comma-separated host-tabular bits allowed to change.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_args(args)

    input_dir = resolve_existing_dir(args.input, "input dataset")
    trajectory_path = require_file(input_dir / "trajectory.jsonl")
    step_context_path = require_file(input_dir / "step_context.jsonl")
    action_map_path = require_file(input_dir / "action_id_map.json")
    require_dir(input_dir / "state_tensors")

    cyborg_path = resolve_existing_dir(args.cyborg_path, "CybORG path")
    weights_dir = resolve_existing_dir(args.weights_dir, "Cybermonics weights directory")
    mutable_bits = sorted(normalize_mutable_bits(parse_mutable_bits(args.mutable_bits)))

    log("[SETUP] Checking runtime dependencies...")
    runtime = preflight(cyborg_path, args.device)
    log(f"[SETUP] Runtime ready: device={runtime.device}")

    output_dir = expand_output_dir(args.output)
    prepare_output_dir(output_dir)

    started = datetime.now()
    summary = CFSummary(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        started_at=started.isoformat(),
        episode_filter=args.episode,
        device=str(runtime.device),
    )

    log("[SETUP] Loading step contexts, action maps, and Cybermonics actor weights...")
    step_contexts = load_step_context(step_context_path)
    log(f"[SETUP] Loaded step contexts: {len(step_contexts)}")
    action_maps = load_action_maps(action_map_path)
    agents = load_agents(runtime, weights_dir)
    state_cache = StateTensorCache(input_dir, runtime.torch, args.state_cache_size)

    output_jsonl = output_dir / OUTPUT_JSONL
    top_k = int(args.top_k)
    explained_unblocked = 0
    num_units: List[int] = []
    abs_top1: List[float] = []
    probability_drops: List[float] = []
    successes = 0
    absolute_drop_successes = 0
    argmax_changes = 0
    relative_drop_20pct_successes = 0

    with output_jsonl.open("w", encoding="utf-8") as dst:
        for line_no, record in iter_trajectory(trajectory_path):
            summary.input_records_scanned += 1

            if args.episode is not None and record.get("episode") != args.episode:
                summary.episode_filter_skipped += 1
                continue

            summary.total_records += 1
            action_type = str(record.get("action_type") or "unknown")
            summary.action_type_counts[action_type] = summary.action_type_counts.get(action_type, 0) + 1

            if bool(record.get("blocked", False)):
                summary.blocked_skipped += 1
                continue

            if args.max_records is not None and explained_unblocked >= args.max_records:
                summary.limit_skipped += 1
                continue

            missing = missing_required_record_fields(record)
            if missing:
                summary.missing_input_skipped += 1
                add_error(
                    summary,
                    record.get("record_id"),
                    f"missing required fields: {', '.join(missing)}",
                    line_no=line_no,
                )
                continue

            try:
                tensor_payload = state_cache.get(str(record["state_tensor_file"]))
                tensor_entry = tensor_payload.get(str(record["state_tensor_key"]))
                if not isinstance(tensor_entry, dict):
                    raise KeyError(f"state tensor key not found: {record['state_tensor_key']}")

                explanation = explain_record(
                    runtime=runtime,
                    agents=agents,
                    action_maps=action_maps,
                    record=record,
                    tensor_entry=tensor_entry,
                    top_k=top_k,
                    max_changes=args.max_changes,
                    target_drop=args.target_drop,
                    candidate_pool=args.candidate_pool,
                    mutable_bits=mutable_bits,
                )
                dst.write(json.dumps(explanation, ensure_ascii=False) + "\n")
                summary.explained_records += 1
                explained_unblocked += 1
                summary.explained_action_type_counts[action_type] = (
                    summary.explained_action_type_counts.get(action_type, 0) + 1
                )

                units = explanation.get("explanation_units") or []
                num_units.append(len(units))
                if units:
                    abs_top1.append(abs(float(units[0].get("score", 0.0))))
                cf_meta = explanation.get("cf_meta") or {}
                probability_drops.append(float(cf_meta.get("probability_drop", 0.0)))
                if bool(cf_meta.get("success", False)):
                    successes += 1
                if bool(cf_meta.get("absolute_drop_success", False)):
                    absolute_drop_successes += 1
                if bool(cf_meta.get("argmax_changed", False)):
                    argmax_changes += 1
                if bool(cf_meta.get("relative_drop_20pct_success", False)):
                    relative_drop_20pct_successes += 1

                if args.progress_interval and summary.explained_records % args.progress_interval == 0:
                    log(
                        f"[PROGRESS] explained={summary.explained_records} "
                        f"line={line_no} record={record.get('record_id')}"
                    )
            except Exception as exc:
                summary.error_skipped += 1
                add_error(summary, record.get("record_id"), str(exc), line_no=line_no)
                if args.fail_fast:
                    raise

    summary.skipped_records = summary.total_records - summary.explained_records
    summary.mean_num_units = float(mean(num_units)) if num_units else 0.0
    summary.mean_abs_score_top1 = float(mean(abs_top1)) if abs_top1 else 0.0
    summary.mean_probability_drop = float(mean(probability_drops)) if probability_drops else 0.0
    summary.success_rate = float(successes / summary.explained_records) if summary.explained_records else 0.0
    summary.absolute_drop_success_rate = (
        float(absolute_drop_successes / summary.explained_records)
        if summary.explained_records
        else 0.0
    )
    summary.argmax_change_rate = (
        float(argmax_changes / summary.explained_records) if summary.explained_records else 0.0
    )
    summary.argmax_change_success_rate = summary.argmax_change_rate
    summary.relative_drop_20pct_rate = (
        float(relative_drop_20pct_successes / summary.explained_records)
        if summary.explained_records
        else 0.0
    )
    summary.validation = validate_outputs(output_jsonl, trajectory_path)
    completed = datetime.now()
    summary.completed_at = completed.isoformat()
    summary.elapsed_seconds = round((completed - started).total_seconds(), 6)

    write_summary(output_dir / OUTPUT_SUMMARY, summary)
    write_table(output_dir / OUTPUT_TABLE, summary, args)

    log(f"[DONE] Output directory: {output_dir}")
    log(
        f"[DONE] explained={summary.explained_records} "
        f"blocked_skipped={summary.blocked_skipped} "
        f"errors={summary.error_skipped} "
        f"success_rate={summary.success_rate:.4f}"
    )
    if summary.explained_records == 0 and summary.error_skipped > 0:
        first_error = summary.any_errors[0]["message"] if summary.any_errors else "unknown error"
        raise SystemExit(f"No counterfactual explanations were produced; first error: {first_error}")


def explain_record(
    runtime: Any,
    agents: Dict[str, Any],
    action_maps: Dict[str, Dict[int, str]],
    record: Dict[str, Any],
    tensor_entry: Dict[str, Any],
    top_k: int,
    max_changes: int,
    target_drop: float,
    candidate_pool: int,
    mutable_bits: Sequence[str],
) -> Dict[str, Any]:
    agent_name = str(record["agent"])
    action_id = int(record["action_id"])
    if agent_name not in agents:
        raise KeyError(f"unknown Cybermonics agent: {agent_name}")
    agent = agents[agent_name]

    obs_pair = tensor_entry.get("pre_model_obs")
    if not is_obs_pair(obs_pair):
        raise ValueError("pre_model_obs is not a (state, is_blocked) pair")
    if bool_from_blocked(runtime.torch, obs_pair[1]):
        raise ValueError("pre_model_obs is blocked despite trajectory blocked=false")

    probs0 = actor_probs(runtime, agent, obs_pair)
    if probs0 is None or int(probs0.shape[0]) == 0:
        raise ValueError("actor did not return action probabilities")
    if not (0 <= action_id < int(probs0.shape[0])):
        raise ValueError(f"action_id out of range: {action_id} for {probs0.shape[0]} actions")

    selected_action_prob = float(probs0[action_id])
    original_argmax = int(runtime.np.argmax(probs0))

    metadata = build_feature_metadata(runtime.torch, obs_pair[0], agent_name)
    x0 = extract_feature_vector(runtime.np, obs_pair[0], metadata)
    if int(x0.shape[0]) == 0:
        raise ValueError("no host-tabular features available")

    candidate_indices = mutable_feature_indices(metadata, mutable_bits)
    if not candidate_indices:
        raise ValueError(f"no mutable host-tabular features found for bits: {', '.join(mutable_bits)}")

    single_candidates = run_single_feature_search(
        runtime=runtime,
        agent=agent,
        obs_pair=obs_pair,
        metadata=metadata,
        x0=x0,
        action_id=action_id,
        selected_action_prob=selected_action_prob,
        original_argmax=original_argmax,
        candidate_indices=candidate_indices,
        mutable_bits=mutable_bits,
    )
    single_candidates.sort(key=lambda item: item["drop"], reverse=True)
    retained = single_candidates[: max(1, int(candidate_pool))]
    retained_by_index = {int(item["feature_index"]): item for item in retained}

    greedy = run_greedy_search(
        runtime=runtime,
        agent=agent,
        obs_pair=obs_pair,
        metadata=metadata,
        x0=x0,
        action_id=action_id,
        selected_action_prob=selected_action_prob,
        original_argmax=original_argmax,
        probs0=probs0,
        retained_candidates=retained,
        max_changes=max_changes,
        target_drop=target_drop,
        mutable_bits=mutable_bits,
    )

    final_probs = greedy["probs"]
    counterfactual_action_prob = float(final_probs[action_id])
    counterfactual_argmax = int(runtime.np.argmax(final_probs))
    outcome = evaluate_counterfactual_outcome(
        original_action_prob=selected_action_prob,
        counterfactual_action_prob=counterfactual_action_prob,
        original_argmax=original_argmax,
        counterfactual_argmax=counterfactual_argmax,
        executed_action_id=action_id,
        target_drop=target_drop,
    )
    success = bool(outcome["success"])
    changed_indices = [int(idx) for idx in greedy["changed_feature_indices"]]

    if success:
        unit_indices = changed_indices
    else:
        unit_indices = [int(item["feature_index"]) for item in single_candidates[:top_k]]
    units = build_explanation_units(
        unit_indices=unit_indices,
        metadata=metadata,
        candidate_scores=retained_by_index,
        all_single_candidates=single_candidates,
        top_k=top_k,
    )

    cf_meta: Dict[str, Any] = {
        "success": success,
        "original_action_prob": selected_action_prob,
        "counterfactual_action_prob": counterfactual_action_prob,
        "probability_drop": outcome["probability_drop"],
        "relative_probability_drop": outcome["relative_probability_drop"],
        "original_argmax": original_argmax,
        "counterfactual_argmax": counterfactual_argmax,
        "argmax_changed": outcome["argmax_changed"],
        "absolute_drop_success": outcome["absolute_drop_success"],
        "argmax_change_success": outcome["argmax_change_success"],
        "relative_drop_20pct_success": outcome["relative_drop_20pct_success"],
        "counterfactual_argmax_differs_from_executed_action": outcome[
            "counterfactual_argmax_differs_from_executed_action"
        ],
        "num_changed_features": len(changed_indices),
        "changed_feature_indices": changed_indices,
        "max_changes": int(max_changes),
        "target_drop": float(target_drop),
        "candidate_pool": int(candidate_pool),
        "mutable_bits": list(mutable_bits),
    }
    if not success:
        cf_meta["failure_reason"] = (
            "greedy search did not reach target_drop and did not change the policy argmax"
        )

    return {
        "record_id": record.get("record_id"),
        "method": METHOD,
        "episode": record.get("episode"),
        "step": record.get("step"),
        "agent": agent_name,
        "action_id": action_id,
        "action_type": record.get("action_type"),
        "selected_action_prob": selected_action_prob,
        "explanation_units": units,
        "top_k": top_k,
        "risk_score": None,
        "decision": None,
        "alternative_action": action_name(action_maps, agent_name, counterfactual_argmax),
        "grounding_refs": build_grounding_refs(units, metadata, record),
        "cf_meta": cf_meta,
    }


def run_single_feature_search(
    runtime: Any,
    agent: Any,
    obs_pair: Tuple[Sequence[Any], Any],
    metadata: Sequence[FeatureUnit],
    x0: Any,
    action_id: int,
    selected_action_prob: float,
    original_argmax: int,
    candidate_indices: Sequence[int],
    mutable_bits: Sequence[str],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for feature_index in candidate_indices:
        x_i = x0.copy()
        x_i[int(feature_index)] = flip_binary_value(x_i[int(feature_index)])
        perturbed_obs = replace_feature_vector(runtime.np, obs_pair, metadata, x_i, mutable_bits)
        probs_i = actor_probs(runtime, agent, perturbed_obs)
        if probs_i is None or int(probs_i.shape[0]) <= action_id:
            continue
        action_prob = float(probs_i[action_id])
        drop = selected_action_prob - action_prob
        out.append(
            {
                "feature_index": int(feature_index),
                "drop": float(drop),
                "action_prob": action_prob,
                "argmax": int(runtime.np.argmax(probs_i)),
                "argmax_changed": int(runtime.np.argmax(probs_i)) != int(original_argmax),
            }
        )
    return out


def run_greedy_search(
    runtime: Any,
    agent: Any,
    obs_pair: Tuple[Sequence[Any], Any],
    metadata: Sequence[FeatureUnit],
    x0: Any,
    action_id: int,
    selected_action_prob: float,
    original_argmax: int,
    probs0: Any,
    retained_candidates: Sequence[Dict[str, Any]],
    max_changes: int,
    target_drop: float,
    mutable_bits: Sequence[str],
) -> Dict[str, Any]:
    x_cf = x0.copy()
    current_probs = probs0
    changed: List[int] = []
    candidate_indices = [int(item["feature_index"]) for item in retained_candidates]

    for _step in range(max(0, int(max_changes))):
        remaining = [idx for idx in candidate_indices if idx not in changed]
        if not remaining:
            break

        current_action_prob = float(current_probs[action_id])
        best: Optional[Tuple[float, int, Any, Any]] = None
        for feature_index in remaining:
            x_try = x_cf.copy()
            x_try[feature_index] = flip_binary_value(x_try[feature_index])
            perturbed_obs = replace_feature_vector(runtime.np, obs_pair, metadata, x_try, mutable_bits)
            probs_try = actor_probs(runtime, agent, perturbed_obs)
            if probs_try is None or int(probs_try.shape[0]) <= action_id:
                continue
            marginal_drop = current_action_prob - float(probs_try[action_id])
            if best is None or marginal_drop > best[0]:
                best = (float(marginal_drop), int(feature_index), x_try, probs_try)

        if best is None:
            break

        _marginal_drop, feature_index, x_cf, current_probs = best
        changed.append(feature_index)
        probability_drop = selected_action_prob - float(current_probs[action_id])
        if probability_drop >= target_drop or int(runtime.np.argmax(current_probs)) != int(original_argmax):
            break

    return {
        "x": x_cf,
        "probs": current_probs,
        "changed_feature_indices": changed,
    }


def evaluate_counterfactual_outcome(
    original_action_prob: float,
    counterfactual_action_prob: float,
    original_argmax: int,
    counterfactual_argmax: int,
    executed_action_id: int,
    target_drop: float,
) -> Dict[str, Any]:
    probability_drop = float(original_action_prob) - float(counterfactual_action_prob)
    relative_probability_drop = probability_drop / max(
        float(original_action_prob), PROBABILITY_EPSILON
    )
    absolute_drop_success = probability_drop >= float(target_drop)
    argmax_change_success = int(counterfactual_argmax) != int(original_argmax)
    relative_drop_20pct_success = relative_probability_drop >= RELATIVE_DROP_THRESHOLD
    differs_from_executed = int(counterfactual_argmax) != int(executed_action_id)
    return {
        "probability_drop": float(probability_drop),
        "relative_probability_drop": float(relative_probability_drop),
        "absolute_drop_success": bool(absolute_drop_success),
        "argmax_change_success": bool(argmax_change_success),
        "argmax_changed": bool(argmax_change_success),
        "relative_drop_20pct_success": bool(relative_drop_20pct_success),
        "counterfactual_argmax_differs_from_executed_action": bool(differs_from_executed),
        "success": bool(absolute_drop_success or argmax_change_success),
    }


def build_explanation_units(
    unit_indices: Sequence[int],
    metadata: Sequence[FeatureUnit],
    candidate_scores: Dict[int, Dict[str, Any]],
    all_single_candidates: Sequence[Dict[str, Any]],
    top_k: int,
) -> List[Dict[str, Any]]:
    all_by_index = {int(item["feature_index"]): item for item in all_single_candidates}
    rows: List[Tuple[FeatureUnit, float]] = []
    seen = set()
    for raw_idx in unit_indices:
        idx = int(raw_idx)
        if idx in seen or not (0 <= idx < len(metadata)):
            continue
        seen.add(idx)
        source = candidate_scores.get(idx) or all_by_index.get(idx)
        score = float(source.get("drop", 0.0)) if source else 0.0
        rows.append((metadata[idx], score))

    rows.sort(key=lambda item: abs(item[1]), reverse=True)
    units: List[Dict[str, Any]] = []
    for rank, (unit, score) in enumerate(rows[:top_k], start=1):
        units.append(
            {
                "rank": rank,
                "feature_index": unit.feature_index,
                "unit_id": unit.unit_id,
                "type": "host" if unit.real else unit.type,
                "name": unit.name,
                "score": score,
                "sign": "negative" if score >= 0 else "positive",
            }
        )
    return units


def flip_binary_value(value: Any) -> float:
    return 0.0 if float(value) >= 0.5 else 1.0


def parse_mutable_bits(raw: str) -> List[str]:
    return [part.strip().lower() for part in str(raw).split(",") if part.strip()]


def validate_args(args: argparse.Namespace) -> None:
    if args.top_k < 1:
        raise SystemExit("--top-k must be >= 1")
    if args.max_records is not None and args.max_records < 1:
        raise SystemExit("--max-records must be >= 1 when provided")
    if args.episode is not None and args.episode < 0:
        raise SystemExit("--episode must be >= 0 when provided")
    if args.state_cache_size < 1:
        raise SystemExit("--state-cache-size must be >= 1")
    if args.progress_interval < 0:
        raise SystemExit("--progress-interval must be >= 0")
    if args.max_changes < 1:
        raise SystemExit("--max-changes must be >= 1")
    if args.target_drop < 0.0:
        raise SystemExit("--target-drop must be >= 0")
    if args.candidate_pool < 1:
        raise SystemExit("--candidate-pool must be >= 1")
    mutable_bits = parse_mutable_bits(args.mutable_bits)
    if not mutable_bits:
        raise SystemExit("--mutable-bits must include at least one feature bit")


if __name__ == "__main__":
    main()
