#!/usr/bin/env python3
# Paper release, 2026-11-26: English presentation or artifact portability update.
"""Qualify EDDC/PPO sources and freeze deterministic offline-XAI panels."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


HERE = Path(__file__).resolve().parent
EDDC_ROOT = HERE.parents[1]
PROJECT_ROOT = EDDC_ROOT.parent
if str(EDDC_ROOT) not in sys.path:
    sys.path.insert(0, str(EDDC_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from core import (  # noqa: E402
    EDDC_SALT,
    PPO_SALT,
    SCHEMA_VERSION,
    action_semantics,
    canonical_hash,
    classify_eddc_route,
    compare_action_semantics,
    distributions,
    extract_pickle_strings,
    finite_probability,
    inventory_files,
    iter_jsonl,
    ppo_public_row,
    record_identity_issues,
    reference_status,
    select_eddc_samples,
    select_ppo_samples,
    sha256_file,
    write_json,
    write_jsonl,
)


DEFAULT_EDDC_SOURCE = "runs/baseline/eddc_v1_2_1_offline_xai_fullf_5ep_200steps_seed223"
DEFAULT_PPO_SOURCE = "runs/baseline/cage4-drl-v2-trajectories-20260511-172837"
DEFAULT_OUTPUT = "runs/contrast_experiment/data_manifests_v1"
DEFAULT_REPORT = "eddc/paper/experiment_design/offline_xai_v1_2_1/08_dual_track_data_preparation_report.md"
DEFAULT_CONFIG = "eddc/configs/deepseek_api_v1_2_1.yml"
REMOTE_REPO = str(PROJECT_ROOT)


class ReplayBackendV2:
    """Replay captured bytes while recording, rather than masking, prompt drift."""

    backend_type = "scripted_replay_v2"
    model_name = "recorded-response"

    def __init__(self, attempts: Sequence[Mapping[str, Any]]) -> None:
        self.attempts = [dict(row) for row in attempts]
        self.index = 0
        self.last_response_metadata: Dict[str, Any] = {}
        self.prompt_mismatches: list[Dict[str, Any]] = []

    def generate(self, messages: Sequence[Mapping[str, Any]]) -> str:
        if self.index >= len(self.attempts):
            raise RuntimeError("scripted replay exhausted")
        row = self.attempts[self.index]
        attempt_index = self.index
        self.index += 1
        expected = row.get("messages")
        expected_hash = canonical_hash(expected)
        observed_hash = canonical_hash(messages)
        if expected is None or expected_hash != observed_hash:
            self.prompt_mismatches.append({
                "attempt_index": attempt_index,
                "step_name": row.get("step_name"),
                "expected_messages_hash": expected_hash,
                "observed_messages_hash": observed_hash,
            })
        self.last_response_metadata = copy.deepcopy(row.get("response_metadata") or {})
        raw = row.get("raw_output")
        if not isinstance(raw, str):
            raise RuntimeError("scripted replay raw_output missing")
        return raw

    @property
    def consumed(self) -> int:
        return self.index

    @property
    def total(self) -> int:
        return len(self.attempts)


def _source_key(episode: Any, step: Any, agent: Any) -> str:
    return f"episode={int(episode)};step={int(step)};agent={agent}"


def _json_trace_signature(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "step_name": row.get("step_name"),
        "attempt": row.get("attempt"),
        "messages_hash": canonical_hash(row.get("messages")),
        "raw_output_hash": canonical_hash(row.get("raw_output")),
    }


def _load_eddc_associations(source: Path) -> Dict[str, Any]:
    action_rows: Dict[str, list[Dict[str, Any]]] = defaultdict(list)
    action_count = 0
    for _, row in iter_jsonl(source / "action_execution_trace.jsonl"):
        action_count += 1
        if all(key in row for key in ("episode", "step", "agent")):
            action_rows[_source_key(row["episode"], row["step"], row["agent"])].append(row)

    llm_groups: Dict[str, list[Dict[str, Any]]] = defaultdict(list)
    call_ids: list[int] = []
    malformed_call_ids: list[Any] = []
    for _, row in iter_jsonl(source / "llm_io.jsonl"):
        call_id = row.get("call_index")
        if isinstance(call_id, int):
            call_ids.append(call_id)
        else:
            malformed_call_ids.append(call_id)
        if all(row.get(key) is not None for key in ("episode", "step", "agent")):
            llm_groups[_source_key(row["episode"], row["step"], row["agent"])].append({
                "call_index": call_id,
                **_json_trace_signature(row),
            })
    for rows in llm_groups.values():
        rows.sort(key=lambda row: int(row["call_index"]) if isinstance(row.get("call_index"), int) else -1)
    call_counter = Counter(call_ids)
    duplicate_call_ids = sorted(call_id for call_id, count in call_counter.items() if count > 1)
    missing_call_ids = []
    if call_ids:
        missing_call_ids = sorted(set(range(min(call_ids), max(call_ids) + 1)) - set(call_ids))
    return {
        "action_rows": action_rows,
        "action_count": action_count,
        "llm_groups": llm_groups,
        "llm_call_count": len(call_ids) + len(malformed_call_ids),
        "duplicate_call_ids": duplicate_call_ids,
        "missing_call_ids": missing_call_ids,
        "malformed_call_ids": malformed_call_ids,
    }


def _eddc_expected_action(input_row: Mapping[str, Any], action_row: Mapping[str, Any]) -> Any:
    source = str(action_row.get("recommended_action_source") or "")
    proposed = (input_row.get("frozen_f_input") or {}).get("proposed_action") or {}
    if source in {"approved_original", "rejected_original_preserved"}:
        return proposed.get("normalized_action") or proposed.get("action_text")
    return action_row.get("recommended_action")


def _replay_one(
    input_row: Mapping[str, Any],
    result_row: Mapping[str, Any],
    action_row: Mapping[str, Any],
    llm_rows: Sequence[Mapping[str, Any]],
    config: Path,
) -> Dict[str, Any]:
    from eddc import EDDCPipeline
    from eddc.offline_xai_capture_v1_2_1 import restore_pipeline_state

    attempts = [row for row in result_row.get("trace", []) if row.get("raw_output") is not None]
    backend = ReplayBackendV2(attempts)
    expected_trace = [_json_trace_signature(row) for row in attempts]
    llm_trace = [
        {key: row.get(key) for key in ("step_name", "attempt", "messages_hash", "raw_output_hash")}
        for row in llm_rows
    ]
    call_association_status = "PASS" if expected_trace == llm_trace else "FAIL"
    exception = None
    output: Dict[str, Any] = {}
    try:
        pipeline = EDDCPipeline.from_config(
            config.resolve(),
            llm_backend=backend,
            requested_backend_mode="config",
        )
        frozen = copy.deepcopy(input_row["frozen_f_input"])
        restore_pipeline_state(pipeline, frozen.get("pipeline_state") or {})
        proposed = frozen.get("proposed_action") or {}
        result = pipeline.run(
            agent_name=str(input_row["agent"]),
            observation=frozen.get("observation"),
            last_action_str=str(frozen.get("last_action") or "NA"),
            action_obj=proposed.get("normalized_action") or proposed.get("action_text"),
            reason=str(frozen.get("reason") or "NA"),
            step_idx=int(input_row["step"]),
            record_metadata=copy.deepcopy(frozen.get("record_metadata") or {}),
        )
        output = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    except Exception as exc:  # the record remains visible and ineligible
        exception = f"{type(exc).__name__}:{exc}"

    attempts_status = "PASS" if backend.consumed == backend.total else "FAIL"
    if exception:
        prompt_status = "ERROR"
    elif backend.prompt_mismatches or call_association_status != "PASS" or attempts_status != "PASS":
        prompt_status = "MISMATCH"
    else:
        prompt_status = "PASS"

    expected_decision = str(action_row.get("recommended_decision") or "")
    observed_decision = str(output.get("control_decision") or output.get("decision") or "")
    proposed_action = (input_row.get("frozen_f_input") or {}).get("proposed_action") or {}
    expected_action = _eddc_expected_action(input_row, action_row)
    observed_action = output.get("final_action")
    action_comparison = compare_action_semantics(expected_action, observed_action)
    expected_disposition = {
        "approved_original": "original_approved",
        "rejected_original_preserved": "preserve_original",
        "generated_strategy": "generated_override",
        "fail_closed_fallback": "monitor_override",
    }.get(str(action_row.get("recommended_action_source") or ""), "unclassified")
    observed_disposition = classify_eddc_route(
        output,
        proposed_action.get("normalized_action") or proposed_action.get("action_text"),
    ) if output else "unavailable"
    comparison = {
        "control_decision": {
            "expected": expected_decision,
            "observed": observed_decision,
            "match": expected_decision == observed_decision,
        },
        **action_comparison["fields"],
        "execution_disposition": {
            "expected": expected_disposition,
            "observed": observed_disposition,
            "match": expected_disposition == observed_disposition,
        },
    }
    decision_status = "PASS" if exception is None and all(item["match"] for item in comparison.values()) else "FAIL"
    return {
        "replay_prompt_status": prompt_status,
        "replay_decision_status": decision_status,
        "comparison": comparison,
        "call_association_status": call_association_status,
        "scripted_attempts_consumed": backend.consumed,
        "scripted_attempts_total": backend.total,
        "scripted_attempts_status": attempts_status,
        "llm_call_ids": [row.get("call_index") for row in llm_rows],
        "prompt_mismatches": backend.prompt_mismatches,
        "exception": exception,
        "observed_pipeline_output": output,
    }


def prepare_eddc(source: Path, output: Path, config: Path) -> Dict[str, Any]:
    manifest = json.loads((source / "capture_manifest.json").read_text(encoding="utf-8"))
    run_manifest = json.loads((source / "run_manifest.json").read_text(encoding="utf-8"))
    associations = _load_eddc_associations(source)

    input_ids: Counter[str] = Counter()
    source_keys: Counter[str] = Counter()
    input_identity: Dict[str, str] = {}
    for _, row in iter_jsonl(source / "frozen_f_inputs.jsonl"):
        record_id = str(row.get("capture_record_id") or "")
        source_key = str(row.get("source_key") or "")
        input_ids[record_id] += 1
        source_keys[source_key] += 1
        input_identity[record_id] = source_key

    results: Dict[str, Dict[str, Any]] = {}
    result_ids: Counter[str] = Counter()
    foreign_result_ids: list[str] = []
    for _, row in iter_jsonl(source / "frozen_f_results.jsonl"):
        record_id = str(row.get("capture_record_id") or "")
        result_ids[record_id] += 1
        if record_id not in input_ids:
            foreign_result_ids.append(record_id)
        results[record_id] = row

    sidecar_strings: Dict[str, set[str]] = {}
    sidecar_errors: Dict[str, str] = {}
    for path in sorted((source / "state_sidecars").glob("*.pt")):
        relative = path.relative_to(source).as_posix()
        try:
            sidecar_strings[relative] = extract_pickle_strings(path)
        except Exception as exc:
            sidecar_errors[relative] = f"{type(exc).__name__}:{exc}"

    eligibility: list[Dict[str, Any]] = []
    seen: Counter[str] = Counter()
    for _, input_row in iter_jsonl(source / "frozen_f_inputs.jsonl"):
        record_id = str(input_row.get("capture_record_id") or "")
        seen[record_id] += 1
        source_key = str(input_row.get("source_key") or "")
        reasons: list[str] = []
        expected_source_key = _source_key(input_row.get("episode"), input_row.get("step"), input_row.get("agent"))
        if not record_id or input_ids[record_id] != 1:
            reasons.append("DATA_INELIGIBLE:duplicate_or_missing_record_id")
        if not source_key or source_keys[source_key] != 1 or source_key != expected_source_key:
            reasons.append("DATA_INELIGIBLE:source_key_association")
        required = input_row.get("required_field_status") or {}
        input_complete = input_row.get("input_completeness") == "COMPLETE" and bool(required) and all(required.values())
        input_status = "COMPLETE" if input_complete else "INCOMPLETE"
        if not input_complete:
            reasons.append("DATA_INELIGIBLE:input_incomplete")

        result_row = results.get(record_id)
        if result_row is None:
            result_status = "MISSING"
            reasons.append("DATA_INELIGIBLE:result_missing")
        elif result_ids[record_id] != 1:
            result_status = "DUPLICATE"
            reasons.append("DATA_INELIGIBLE:result_duplicate")
        elif result_row.get("status") != "CAPTURED" or result_row.get("source_key") != source_key:
            result_status = "INVALID_ASSOCIATION"
            reasons.append("DATA_INELIGIBLE:result_status_or_source_key")
        else:
            result_status = "CAPTURED"

        frozen = input_row.get("frozen_f_input") or {}
        state_ref = frozen.get("actor_state_ref") or {}
        sidecar_status = reference_status(source, state_ref, sidecar_strings, sidecar_errors)
        if sidecar_status != "PASS":
            reasons.append(f"DATA_INELIGIBLE:sidecar_{sidecar_status.lower()}")

        action_rows = associations["action_rows"].get(source_key, [])
        if len(action_rows) != 1:
            reasons.append("DATA_INELIGIBLE:action_trace_association")
        replay = {
            "replay_prompt_status": "NOT_RUN",
            "replay_decision_status": "NOT_RUN",
            "scripted_attempts_status": "NOT_RUN",
            "llm_call_ids": [],
            "comparison": {},
            "call_association_status": "NOT_RUN",
            "prompt_mismatches": [],
            "exception": None,
        }
        if result_status == "CAPTURED" and len(action_rows) == 1:
            replay = _replay_one(
                input_row,
                result_row,
                action_rows[0],
                associations["llm_groups"].get(source_key, []),
                config,
            )
            if replay["replay_prompt_status"] != "PASS" or replay["replay_decision_status"] != "PASS":
                reasons.append("REPLAY_INELIGIBLE")
        else:
            reasons.append("REPLAY_INELIGIBLE")

        pipeline_output = result_row.get("pipeline_output") if result_row else {}
        action_row = action_rows[0] if len(action_rows) == 1 else {}
        route = {
            "approved_original": "original_approved",
            "rejected_original_preserved": "preserve_original",
            "generated_strategy": "generated_override",
            "fail_closed_fallback": "monitor_override",
        }.get(str(action_row.get("recommended_action_source") or ""), "unclassified")
        row = {
            "schema_version": SCHEMA_VERSION,
            "record_id": record_id,
            "source_key": source_key,
            "episode": input_row.get("episode"),
            "step": input_row.get("step"),
            "agent": input_row.get("agent"),
            "input_status": input_status,
            "result_status": result_status,
            "replay_prompt_status": replay["replay_prompt_status"],
            "replay_decision_status": replay["replay_decision_status"],
            "formal_eligible": not reasons,
            "exclusion_reason": ";".join(dict.fromkeys(reasons)) if reasons else None,
            "audit_executed": bool((pipeline_output or {}).get("audit_executed")),
            "control_decision": (pipeline_output or {}).get("control_decision") or (pipeline_output or {}).get("decision"),
            "decision_route": route,
            "proposed_action": frozen.get("proposed_action"),
            "replay_comparison": replay["comparison"],
            "replay_call_association_status": replay["call_association_status"],
            "scripted_attempts_consumed": replay.get("scripted_attempts_consumed", 0),
            "scripted_attempts_total": replay.get("scripted_attempts_total", 0),
            "scripted_attempts_status": replay["scripted_attempts_status"],
            "llm_call_ids": replay["llm_call_ids"],
            "prompt_mismatches": replay["prompt_mismatches"],
            "replay_exception": replay["exception"],
        }
        eligibility.append(row)

    exclusions = [row for row in eligibility if not row["formal_eligible"]]
    samples = select_eddc_samples(eligibility)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "eligibility.jsonl", eligibility)
    write_jsonl(output / "exclusions.jsonl", exclusions)
    write_jsonl(output / "main_100.jsonl", samples["main"])
    write_jsonl(output / "intensive_30.jsonl", samples["intensive"])
    write_jsonl(output / "smoke_10.jsonl", samples["smoke"])
    sample_manifest = {
        "schema_version": SCHEMA_VERSION,
        "track": "eddc",
        "sampling_salt": EDDC_SALT,
        "ranking": "sha256(canonical_json([salt,purpose,record_identity]))",
        "source_counts": {
            "episodes": len({row.get("episode") for row in eligibility}),
            "episode_seeds": sorted(set(manifest.get("identity", {}).get("episode_seeds", []))),
            "blue_action_records": associations["action_count"],
            "inputs": sum(input_ids.values()),
            "results": sum(result_ids.values()),
            "llm_calls": associations["llm_call_count"],
        },
        "identity_issues": {
            "duplicate_input_ids": sorted(key for key, count in input_ids.items() if count > 1),
            "duplicate_source_keys": sorted(key for key, count in source_keys.items() if count > 1),
            "missing_result_ids": sorted(set(input_ids) - set(result_ids)),
            "foreign_result_ids": sorted(set(foreign_result_ids)),
            "duplicate_result_ids": sorted(key for key, count in result_ids.items() if count > 1),
            "duplicate_llm_call_ids": associations["duplicate_call_ids"],
            "missing_llm_call_ids": associations["missing_call_ids"],
            "malformed_llm_call_ids": associations["malformed_call_ids"],
            "sidecar_errors": sidecar_errors,
        },
        "sidecar_reference_checks": {
            "files": len(sidecar_strings),
            "record_keys_checked": len(eligibility),
            "method": "read-only ZIP data.pkl string-opcode inspection; pickle not executed",
        },
        "eligibility_counts": {
            "eligible": len(eligibility) - len(exclusions),
            "excluded": len(exclusions),
            "replay_prompt": distributions(eligibility, "replay_prompt_status"),
            "replay_decision": distributions(eligibility, "replay_decision_status"),
        },
        "sample_counts": {"main": 100, "intensive": 30, "smoke": 10},
        "main_by_episode": distributions(samples["main"], "episode"),
        "main_by_agent": distributions(samples["main"], "agent"),
        "main_by_control_decision": distributions(samples["main"], "control_decision"),
        "main_by_route": distributions(samples["main"], "decision_route"),
        "main_by_proposed_action_type": dict(sorted(Counter(
            str(action_semantics(row.get("proposed_action"))["action_type"])
            for row in samples["main"]
        ).items())),
        "main_audit_executed": distributions(samples["main"], "audit_executed"),
        "intensive_is_subset_of_main": {row["record_id"] for row in samples["intensive"]} <= {row["record_id"] for row in samples["main"]},
        "smoke_disjoint_from_main": not ({row["record_id"] for row in samples["smoke"]} & {row["record_id"] for row in samples["main"]}),
        "smoke_usage": "engineering_validation_only; not formal statistics; not a held-out test set",
        "online_run_status": run_manifest.get("run_status"),
    }
    for name in ("eligibility.jsonl", "exclusions.jsonl", "main_100.jsonl", "intensive_30.jsonl", "smoke_10.jsonl"):
        sample_manifest.setdefault("output_files", {})[name] = {
            "size_bytes": (output / name).stat().st_size,
            "sha256": sha256_file(output / name),
        }
    write_json(output / "sample_manifest.json", sample_manifest)
    return sample_manifest


def _load_tensor_string_index(source: Path) -> tuple[Dict[str, set[str]], Dict[str, str]]:
    values: Dict[str, set[str]] = {}
    errors: Dict[str, str] = {}
    for path in sorted((source / "state_tensors").glob("*.pt")):
        relative = path.relative_to(source).as_posix()
        try:
            values[relative] = extract_pickle_strings(path)
        except Exception as exc:
            errors[relative] = f"{type(exc).__name__}:{exc}"
    return values, errors


def prepare_ppo(source: Path, output: Path, project_root: Path) -> Dict[str, Any]:
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    action_map = json.loads((source / "action_id_map.json").read_text(encoding="utf-8"))
    tensor_strings, tensor_errors = _load_tensor_string_index(source)

    contexts: Dict[str, Dict[str, Any]] = {}
    duplicate_context_ids: list[str] = []
    context_counter: Counter[str] = Counter()
    for _, row in iter_jsonl(source / "step_context.jsonl"):
        context_id = str(row.get("context_id") or "")
        context_counter[context_id] += 1
        if context_counter[context_id] > 1:
            duplicate_context_ids.append(context_id)
        contexts[context_id] = row

    trajectory_rows = [row for _, row in iter_jsonl(source / "trajectory.jsonl")]
    record_counter = Counter(str(row.get("record_id") or "") for row in trajectory_rows)
    key_counter = Counter(_source_key(row["episode"], row["step"], row["agent"]) for row in trajectory_rows)
    trajectory_ids = set(record_counter)
    context_referenced_ids = {
        str(record_id)
        for context in contexts.values()
        for record_id in (context.get("trajectory_record_ids") or {}).values()
    }
    agents = sorted((action_map.get("agents") or {}).keys())
    episode_summaries = metadata.get("episode_summaries") or []
    expected_keys = {
        _source_key(summary["episode"], step, agent)
        for summary in episode_summaries
        for step in range(int(summary.get("steps") or 0))
        for agent in agents
    }
    identity_issues = record_identity_issues(trajectory_rows, expected_keys)

    eligibility: list[Dict[str, Any]] = []
    for row in trajectory_rows:
        reasons: list[str] = []
        record_id = str(row.get("record_id") or "")
        source_key = _source_key(row["episode"], row["step"], row["agent"])
        expected_record_id = f"ep{int(row['episode']):05d}_step{int(row['step']):05d}_{row['agent']}"
        if record_id != expected_record_id:
            reasons.append("DATA_INELIGIBLE:foreign_record_id")
        if record_counter[record_id] != 1 or key_counter[source_key] != 1:
            reasons.append("DATA_INELIGIBLE:duplicate_record_or_source_key")
        if source_key not in expected_keys:
            reasons.append("DATA_INELIGIBLE:foreign_episode_step_agent")

        context = contexts.get(str(row.get("pre_context_id") or ""))
        if context is None:
            reasons.append("DATA_INELIGIBLE:missing_step_context")
        elif (context.get("trajectory_record_ids") or {}).get(str(row.get("agent"))) != record_id:
            reasons.append("DATA_INELIGIBLE:step_context_association")

        blocked = row.get("blocked") is True
        agent_map = (action_map.get("agents") or {}).get(str(row.get("agent"))) or {}
        action_id = row.get("action_id")
        action_text = agent_map.get(str(action_id))
        if blocked:
            reasons.append("DATA_INELIGIBLE:blocked_no_policy_output")
            action_text = str(row.get("action_str") or "")
        else:
            if not isinstance(action_id, int) or not action_text:
                reasons.append("DATA_INELIGIBLE:action_map")
                action_text = str(row.get("action_str") or "")
            if not finite_probability(row.get("selected_action_prob")):
                reasons.append("DATA_INELIGIBLE:selected_action_probability")
            top_ids = row.get("top_k_action_ids")
            top_probs = row.get("top_k_action_probs")
            if not isinstance(top_ids, list) or not isinstance(top_probs, list) or len(top_ids) != len(top_probs) or not top_ids:
                reasons.append("DATA_INELIGIBLE:top_k_probabilities")
            elif not all(finite_probability(value) for value in top_probs):
                reasons.append("DATA_INELIGIBLE:top_k_probability_range")
            elif action_id in top_ids:
                index = top_ids.index(action_id)
                if abs(float(top_probs[index]) - float(row["selected_action_prob"])) > 1e-6:
                    reasons.append("DATA_INELIGIBLE:selected_probability_mismatch")

        required_refs = {
            "model_obs_ref": "pre_model_obs",
            "action_mask_ref": "action_mask",
            "action_probs_ref": "action_probs",
            "selected_action_prob_ref": "selected_action_prob",
            "selected_action_log_prob_ref": "selected_action_log_prob",
            "policy_entropy_ref": "policy_entropy",
        }
        for ref_name, field in required_refs.items():
            ref = row.get(ref_name)
            if not isinstance(ref, Mapping):
                reasons.append(f"DATA_INELIGIBLE:{ref_name}_missing")
                continue
            ref_status = reference_status(source, ref, tensor_strings, tensor_errors, expected_field=field)
            if ref_status != "PASS":
                reasons.append(f"DATA_INELIGIBLE:{ref_name}_{ref_status.lower()}")

        public = ppo_public_row(row, action_text)
        public["input_status"] = "COMPLETE" if not reasons else "INCOMPLETE"
        public["result_status"] = "NO_POLICY_DECISION" if blocked else ("CAPTURED" if not reasons else "INVALID")
        public["formal_eligible"] = not reasons
        public["exclusion_reason"] = ";".join(dict.fromkeys(reasons)) if reasons else None
        eligibility.append(public)

    exclusions = [row for row in eligibility if not row["formal_eligible"]]
    samples = select_ppo_samples(eligibility)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "eligibility.jsonl", eligibility)
    write_jsonl(output / "exclusions.jsonl", exclusions)
    write_jsonl(output / "main_100.jsonl", samples["main"])
    write_jsonl(output / "intensive_30.jsonl", samples["intensive"])
    write_jsonl(output / "smoke_10.jsonl", samples["smoke"])

    weight_checks = []
    local_weights = project_root / "cage-challenge-4/CybORG/Evaluation/Cybermonics/weights"
    for expected in metadata.get("submission", {}).get("weights", []):
        local = local_weights / str(expected.get("name"))
        actual_hash = sha256_file(local) if local.is_file() else None
        weight_checks.append({
            "recorded_path": expected.get("path"),
            "local_path": local.relative_to(project_root).as_posix(),
            "expected_size_bytes": expected.get("size_bytes"),
            "actual_size_bytes": local.stat().st_size if local.is_file() else None,
            "expected_sha256": expected.get("sha256"),
            "actual_sha256": actual_hash,
            "match": local.is_file() and local.stat().st_size == expected.get("size_bytes") and actual_hash == expected.get("sha256"),
        })

    actual_episode_steps = Counter((int(row["episode"]), int(row["step"])) for row in trajectory_rows)
    steps_by_episode = {
        str(episode): len({step for ep, step in actual_episode_steps if ep == episode})
        for episode in sorted({int(row["episode"]) for row in trajectory_rows})
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "track": "ppo",
        "sampling_salt": PPO_SALT,
        "ranking": "sha256(canonical_json([salt,purpose,record_identity]))",
        "metadata_schema_version": metadata.get("schema_version"),
        "recomputed_counts": {
            "episodes": len({row["episode"] for row in trajectory_rows}),
            "steps_by_episode": steps_by_episode,
            "agents": len({row["agent"] for row in trajectory_rows}),
            "trajectory_records": len(trajectory_rows),
            "step_context_records": len(contexts),
        },
        "metadata_count_match": {
            "episodes": metadata.get("counts", {}).get("episodes") == len({row["episode"] for row in trajectory_rows}),
            "steps": metadata.get("counts", {}).get("steps") == sum(steps_by_episode.values()),
            "trajectory_records": metadata.get("counts", {}).get("trajectory_records") == len(trajectory_rows),
        },
        "identity_issues": {
            **identity_issues,
            "missing_context_record_ids": sorted(trajectory_ids - context_referenced_ids),
            "foreign_context_record_ids": sorted(context_referenced_ids - trajectory_ids),
            "duplicate_context_ids": sorted(set(duplicate_context_ids)),
            "tensor_errors": tensor_errors,
        },
        "eligibility_counts": {
            "eligible": len(eligibility) - len(exclusions),
            "excluded": len(exclusions),
            "exclusion_reasons": distributions(exclusions, "exclusion_reason"),
            "complete_policy_outputs": sum(row.get("formal_eligible") is True for row in eligibility),
            "blocked_without_policy_output": sum(row.get("result_status") == "NO_POLICY_DECISION" for row in eligibility),
        },
        "state_tensor_reference_checks": {
            "files": len(tensor_strings),
            "trajectory_record_keys_checked": len(eligibility),
            "reference_fields_per_record": 6,
            "method": "read-only ZIP data.pkl string-opcode inspection; pickle not executed",
        },
        "action_map": {
            "schema_version": action_map.get("schema_version"),
            "agents": {agent: len(actions) for agent, actions in sorted((action_map.get("agents") or {}).items())},
        },
        "weight_checks": weight_checks,
        "sample_counts": {"main": 100, "intensive": 30, "smoke": 10},
        "main_by_episode": distributions(samples["main"], "episode"),
        "main_by_agent": distributions(samples["main"], "agent"),
        "main_by_action_type": distributions(samples["main"], "action_type"),
        "intensive_is_subset_of_main": {row["record_id"] for row in samples["intensive"]} <= {row["record_id"] for row in samples["main"]},
        "smoke_disjoint_from_main": not ({row["record_id"] for row in samples["smoke"]} & {row["record_id"] for row in samples["main"]}),
        "smoke_usage": "engineering_validation_only; not formal statistics; not a held-out test set",
        "leakage_controls": {
            "reward_exposed": False,
            "future_observation_exposed": False,
            "global_context_exposed": False,
            "other_agent_information_exposed": False,
            "simulator_hidden_truth_exposed": False,
        },
    }
    for name in ("eligibility.jsonl", "exclusions.jsonl", "main_100.jsonl", "intensive_30.jsonl", "smoke_10.jsonl"):
        manifest.setdefault("output_files", {})[name] = {
            "size_bytes": (output / name).stat().st_size,
            "sha256": sha256_file(output / name),
        }
    write_json(output / "sample_manifest.json", manifest)
    return manifest


def _protected_identity(project_root: Path, capture_manifest: Mapping[str, Any]) -> Dict[str, Any]:
    recorded = dict(capture_manifest.get("identity", {}).get("protected_files") or {})
    config_files = capture_manifest.get("identity", {}).get("config", {}).get("files") or {}
    for item in config_files.values():
        if isinstance(item, Mapping) and item.get("path"):
            recorded.setdefault(str(item["path"]), {"size_bytes": item.get("size_bytes"), "sha256": item.get("sha256")})
    output = {}
    for relative, expected in sorted(recorded.items()):
        path = project_root / relative
        actual = {
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "sha256": sha256_file(path) if path.is_file() else None,
        }
        output[relative] = {
            "recorded": expected,
            "actual": actual,
            "match": actual["size_bytes"] == expected.get("size_bytes") and actual["sha256"] == expected.get("sha256"),
        }
    return output


def _write_report(
    report: Path,
    eddc_manifest: Mapping[str, Any],
    ppo_manifest: Mapping[str, Any],
    eddc_identity: Mapping[str, Any],
    ppo_identity: Mapping[str, Any],
) -> None:
    e_counts = eddc_manifest["eligibility_counts"]
    p_counts = ppo_manifest["eligibility_counts"]
    prompt_counts = e_counts["replay_prompt"]
    decision_counts = e_counts["replay_decision"]
    protected_ok = all(item["match"] for item in eddc_identity["protected_files"].values())
    weights_ok = all(item["match"] for item in ppo_manifest["weight_checks"])
    text = f"""# Stage 1. Eligibility, EDDC replay and sampling

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-09-05
- Verification Status: VERIFIED_LOCAL_STATIC
- Version Label: dual_track_data_preparation_v1

## Experiment Overview

- Verify the two offline EDDC and PPO sources and freeze samples using saved records.
- Offline ETL, replay validation and deterministic sampling.
- Check identities, sidecar references, action semantics, sampling, leakage and protected hashes.
- Smoke samples support engineering checks and are excluded from formal statistics.

## Setup

- Python standard library with the frozen EDDCPipeline and a local recorded-response backend.
- Run `python -B eddc/contrast_experiment/data_preparation/cli.py --repo-root .`.
- Working directory: repository root.
- Run in the foreground and inspect exit status and expected outputs.

## Inputs and Expected Outputs

| Input or output | Path | Acceptance criteria |
| --- | --- | --- |
| EDDC input | `{DEFAULT_EDDC_SOURCE}` | Five episodes, seeds 223-227, 5000 actions and 3057 input/result pairs with valid identities and hashes |
| PPO input | `{DEFAULT_PPO_SOURCE}` | Verify metadata, trajectory, tensor, action map, probabilities and weight identities |
| Derived manifests | `{DEFAULT_OUTPUT}/{{eddc,ppo}}/` | Eligibility, exclusions, main, intensive, smoke, sample manifest and run identity files |
| Stage report | `{DEFAULT_REPORT}` | Eligibility and sampling evidence |

## Analysis Plan

- Check identity and reference integrity, replay equivalence, fixed-salt split relationships and input leakage.
- Protected hashes must match before and after processing. Formal samples must be eligible. Intensive is a subset of main and smoke is disjoint from main.
- Retain missing, duplicate, foreign, sidecar, prompt and decision errors in the exclusion records.

## EDDC eligibility

- Source: `{DEFAULT_EDDC_SOURCE}`
- episode seeds：{eddc_manifest['source_counts']['episode_seeds']}
- Blue actions: {eddc_manifest['source_counts']['blue_action_records']}
- Frozen inputs and results: {eddc_manifest['source_counts']['inputs']} / {eddc_manifest['source_counts']['results']}
- LLM calls: {eddc_manifest['source_counts']['llm_calls']}
- Prompt replay: {json.dumps(prompt_counts, ensure_ascii=False)}
- Decision and action replay: {json.dumps(decision_counts, ensure_ascii=False)}
- Eligible and excluded: {e_counts['eligible']} / {e_counts['excluded']}
- Protected code and configuration match: {str(protected_ok).lower()}

Compare the control decision, action type, network endpoints, hostname and execution disposition. Check that scripted responses are consumed and prompt chains agree. Mark prompt or decision failures REPLAY_INELIGIBLE. Equivalent action displays may differ.

## PPO eligibility

- Source: `{DEFAULT_PPO_SOURCE}`
- Recomputed: {ppo_manifest['recomputed_counts']['episodes']} episodes, steps {json.dumps(ppo_manifest['recomputed_counts']['steps_by_episode'], ensure_ascii=False)}, {ppo_manifest['recomputed_counts']['agents']} agents and {ppo_manifest['recomputed_counts']['trajectory_records']} trajectory records.
- Eligible and excluded: {p_counts['eligible']} / {p_counts['excluded']}. Reasons: {json.dumps(p_counts['exclusion_reasons'], ensure_ascii=False)}.
- Weight paths, sizes and hashes match: {str(weights_ok).lower()}
- Inspect ZIP/pickle opcodes, record keys and field references without executing pickle or loading weights.
- For unblocked actions check selected probabilities, top-k ranges and correspondence. Full tensors are checked through references and source hashes.
- Exclude rewards, future observations, global context, other agents' information and hidden simulator state from explainer inputs.

## Frozen sampling

- EDDC: 100 main (20 per episode, 80 audited and 20 deterministic), 30 intensive (six per episode), ten disjoint smoke (two per episode).
- PPO: 100 main (ten per episode, two per agent), 30 intensive (three per episode), ten disjoint smoke (one per episode).
- Order by fixed salt and canonical JSON identity hash, independently of rewards, explanation quality and method success.
- EDDC main route：{json.dumps(eddc_manifest['main_by_route'], ensure_ascii=False)}
- EDDC main proposed action type：{json.dumps(eddc_manifest['main_by_proposed_action_type'], ensure_ascii=False)}
- PPO main action type：{json.dumps(ppo_manifest['main_by_action_type'], ensure_ascii=False)}

`sample_manifest.json` records the salt, strata, set relationships, distributions and hashes. `run_identity.json` records source and protected hashes before and after processing.

## Manual execution

Checkout: `{REMOTE_REPO}`

```bash
cd {REMOTE_REPO}
python -B eddc/contrast_experiment/data_preparation/cli.py --repo-root .
```

The command reads both baseline sources and writes manifests and this report. It does not run online inference, training or explanation methods.

## Execution record

- API called=false
- SSH called=false
- files uploaded=false
- remote process started=false
"""
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--eddc-source", type=Path)
    parser.add_argument("--ppo-source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def _resolve(root: Path, explicit: Path | None, default: str) -> Path:
    return (explicit if explicit and explicit.is_absolute() else root / (explicit or default)).resolve()


def main() -> int:
    args = parse_args()
    root = args.repo_root.resolve()
    eddc_source = _resolve(root, args.eddc_source, DEFAULT_EDDC_SOURCE)
    ppo_source = _resolve(root, args.ppo_source, DEFAULT_PPO_SOURCE)
    output = _resolve(root, args.output, DEFAULT_OUTPUT)
    config = _resolve(root, args.config, DEFAULT_CONFIG)
    report = _resolve(root, args.report, DEFAULT_REPORT)

    if not eddc_source.is_dir():
        raise FileNotFoundError(f"EDDC source path does not exist: {eddc_source}")
    if not ppo_source.is_dir():
        raise FileNotFoundError(f"exact PPO source path does not exist: {ppo_source}")
    if not config.is_file():
        raise FileNotFoundError(f"EDDC config does not exist: {config}")

    capture_manifest = json.loads((eddc_source / "capture_manifest.json").read_text(encoding="utf-8"))
    before_eddc = inventory_files(eddc_source)
    before_ppo = inventory_files(ppo_source)
    protected_before = _protected_identity(root, capture_manifest)

    eddc_manifest = prepare_eddc(eddc_source, output / "eddc", config)
    ppo_manifest = prepare_ppo(ppo_source, output / "ppo", root)

    after_eddc = inventory_files(eddc_source)
    after_ppo = inventory_files(ppo_source)
    protected_after = _protected_identity(root, capture_manifest)
    eddc_identity = {
        "schema_version": SCHEMA_VERSION,
        "track": "eddc",
        "source_path": eddc_source.relative_to(root).as_posix(),
        "source_files": before_eddc,
        "source_hashes_unchanged_after_run": before_eddc == after_eddc,
        "protected_files": protected_after,
        "protected_hashes_unchanged_after_run": protected_before == protected_after,
        "capture_identity_hash": capture_manifest.get("identity_hash"),
        "config_path": config.relative_to(root).as_posix(),
        "network_access": False,
        "api_called": False,
        "ssh_called": False,
    }
    ppo_identity = {
        "schema_version": SCHEMA_VERSION,
        "track": "ppo",
        "source_path": ppo_source.relative_to(root).as_posix(),
        "source_files": before_ppo,
        "source_hashes_unchanged_after_run": before_ppo == after_ppo,
        "weight_checks": ppo_manifest["weight_checks"],
        "network_access": False,
        "api_called": False,
        "ssh_called": False,
    }
    write_json(output / "eddc/run_identity.json", eddc_identity)
    write_json(output / "ppo/run_identity.json", ppo_identity)
    _write_report(report, eddc_manifest, ppo_manifest, eddc_identity, ppo_identity)

    status = {
        "eddc_eligible": eddc_manifest["eligibility_counts"]["eligible"],
        "eddc_excluded": eddc_manifest["eligibility_counts"]["excluded"],
        "ppo_eligible": ppo_manifest["eligibility_counts"]["eligible"],
        "ppo_excluded": ppo_manifest["eligibility_counts"]["excluded"],
        "source_hashes_unchanged": before_eddc == after_eddc and before_ppo == after_ppo,
        "protected_hashes_unchanged": protected_before == protected_after,
        "report": report.relative_to(root).as_posix(),
        "api_called": False,
        "ssh_called": False,
        "files_uploaded": False,
        "remote_process_started": False,
    }
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
