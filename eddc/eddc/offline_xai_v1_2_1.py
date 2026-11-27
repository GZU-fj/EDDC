# -*- coding: utf-8 -*-
"""Offline data and metric layer for the frozen EDDC v1.2.1 XAI protocol.

This module reads saved JSON/JSONL only.  It does not import the online
pipeline, a model client, CybORG, or any network library.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple


PROTOCOL_VERSION = "offline-xai-fixed-eddc-protocol-v1.0-frozen"
IMPLEMENTATION_VERSION = "offline-xai-data-metrics-v1.0.0"
METHOD_VERSION = "eddc-canonical-v1.2.1"
SALT = "offline-xai-v1.2.1-protocol-01"
VALID = "VALID"
NA = "N/A"
NOT_MEASURED = "NOT_MEASURED"
FAILURE_STATUSES = {
    "FAILED_BACKEND",
    "FAILED_SCHEMA",
    "INVALID_INPUT",
    "IDENTITY_MISMATCH",
    "BUDGET_STOPPED",
}
KNOWN_STATUSES = FAILURE_STATUSES | {
    VALID,
    NA,
    NOT_MEASURED,
    "DECISION_CHANGED",
    "EMPTY_EVIDENCE",
    "UNMAPPABLE",
    "NONSELECTIVE_ALL_INPUT",
    "N/A_NO_MATCHED_CONTROL",
}
FORBIDDEN_EXPLAINER_KEYS = {
    "reward",
    "future",
    "simulator_truth",
    "ground_truth",
    "native_explanation",
    "security_report",
    "explanation_report",
    "raw_output",
    "parsed_output",
}
LABEL_LEAKAGE_KEYS = {"reward", "future", "simulator_truth", "ground_truth"}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_value(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            value = json.loads(text)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            yield line_no, value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")


def source_key(row: Mapping[str, Any]) -> Tuple[int, int, str]:
    return int(row["episode"]), int(row["step"]), str(row["agent"])


def record_id(namespace: str, key: Tuple[int, int, str]) -> str:
    episode, step, agent = key
    return f"{namespace}/episode={episode:02d}/step={step:03d}/agent={agent}"


def hash_rank(label: str, rid: str) -> Tuple[str, str]:
    payload = canonical_json([SALT, label, rid]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), rid


def y_from_decision(row: Mapping[str, Any]) -> Dict[str, Any]:
    disposition = str(row.get("execution_disposition") or "")
    recommended = " ".join(str(row.get("recommended_action") or "").split())
    if disposition in {"original_approved", "preserve_original"}:
        token: Dict[str, Any] = {
            "kind": "KEEP_ORIGINAL",
            "proposed_action_id": row.get("proposed_action_id"),
            "recommended_action": recommended,
        }
    elif disposition == "monitor_override":
        token = {"kind": "COMMAND", "normalized_action": "Monitor"}
    else:
        token = {"kind": "COMMAND", "normalized_action": recommended}
    value = {
        "control_decision": row.get("control_decision"),
        "execution_disposition": disposition,
        "controller_action_token": token,
    }
    value["canonical"] = canonical_json(value)
    return value


def same_y(left: Any, right: Any) -> bool:
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return False
    fields = ("control_decision", "execution_disposition", "controller_action_token")
    return all(canonical_json(left.get(field)) == canonical_json(right.get(field)) for field in fields)


def _candidate_minimal(row: Mapping[str, Any], namespace: str, line_no: int) -> Dict[str, Any]:
    key = source_key(row)
    return {
        "key": key,
        "record_id": record_id(namespace, key),
        "source_line": line_no,
        "episode": key[0],
        "step": key[1],
        "agent": key[2],
        "audit_executed": row.get("audit_executed") is True,
        "execution_disposition": row.get("execution_disposition"),
        "control_decision": row.get("control_decision"),
        "proposed_action_id": row.get("proposed_action_id"),
        "proposed_action_text": row.get("proposed_action_text"),
    }


def select_samples(candidates: Sequence[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    by_episode: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    ids = set()
    keys = set()
    for row in candidates:
        rid = str(row["record_id"])
        key = tuple(row["key"])
        if rid in ids or key in keys:
            raise ValueError(f"duplicate candidate identity: {rid}")
        ids.add(rid)
        keys.add(key)
        by_episode[int(row["episode"])].append(row)
    if set(by_episode) != set(range(10)):
        raise ValueError("expected candidate records from episodes 0 through 9")

    smoke: List[Dict[str, Any]] = []
    main: List[Dict[str, Any]] = []
    audited_selected: Dict[int, Dict[str, List[Dict[str, Any]]]] = defaultdict(dict)
    for episode in range(10):
        rows = by_episode[episode]
        smoke_pool = [
            row for row in rows
            if row["audit_executed"] and row["execution_disposition"] == "original_approved"
        ]
        smoke_pick = sorted(smoke_pool, key=lambda r: hash_rank("smoke", str(r["record_id"])))[:1]
        if len(smoke_pick) != 1:
            raise ValueError(f"episode {episode}: smoke quota shortfall")
        smoke_ids = {str(row["record_id"]) for row in smoke_pick}
        smoke.extend(dict(row, sample_role="smoke") for row in smoke_pick)

        deterministic = [row for row in rows if not row["audit_executed"]]
        deterministic = sorted(deterministic, key=lambda r: hash_rank("formal-d", str(r["record_id"])))[:2]
        if len(deterministic) != 2:
            raise ValueError(f"episode {episode}: deterministic quota shortfall")
        main.extend(dict(row, sample_role="main_deterministic") for row in deterministic)

        quotas = {
            "original_approved": 4 if episode == 0 else 5,
            "preserve_original": 2,
            "generated_override": 1,
            "monitor_override": 1 if episode == 0 else 0,
        }
        for route, count in quotas.items():
            pool = [
                row for row in rows
                if row["audit_executed"]
                and row["execution_disposition"] == route
                and str(row["record_id"]) not in smoke_ids
            ]
            picked = sorted(pool, key=lambda r: hash_rank(f"formal-l:{route}", str(r["record_id"])))[:count]
            if len(picked) != count:
                raise ValueError(f"episode {episode}: {route} quota shortfall ({len(picked)}/{count})")
            converted = [dict(row, sample_role="main_audited") for row in picked]
            audited_selected[episode][route] = converted
            main.extend(converted)

    intensive: List[Dict[str, Any]] = []
    for episode in range(10):
        routes = ["original_approved", "preserve_original"]
        routes.append("monitor_override" if episode == 0 else "generated_override")
        for route in routes:
            rows = audited_selected[episode][route]
            picked = sorted(rows, key=lambda r: hash_rank("intensive", str(r["record_id"])))[:1]
            intensive.extend(dict(picked[0], sample_role="intensive") for _ in [0])

    main = sorted(main, key=lambda r: (r["episode"], r["step"], r["agent"]))
    smoke = sorted(smoke, key=lambda r: (r["episode"], r["step"], r["agent"]))
    intensive = sorted(intensive, key=lambda r: (r["episode"], r["step"], r["agent"]))
    if len(main) != 100 or len(smoke) != 10 or len(intensive) != 30:
        raise AssertionError("frozen sample sizes were not produced")
    if {r["record_id"] for r in main} & {r["record_id"] for r in smoke}:
        raise AssertionError("smoke and formal records overlap")
    if not {r["record_id"] for r in intensive} <= {r["record_id"] for r in main}:
        raise AssertionError("intensive records are not a subset of the main sample")
    return {"main": main, "smoke": smoke, "intensive": intensive}


def _flatten_leaves(value: Any, path: str = "") -> Iterator[Tuple[str, Any]]:
    if isinstance(value, Mapping):
        for key in sorted(value, key=str):
            token = str(key).replace("~", "~0").replace("/", "~1")
            yield from _flatten_leaves(value[key], f"{path}/{token}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _flatten_leaves(item, f"{path}/{index}")
    else:
        yield path or "/", value


def _unit(fields: Mapping[str, Any]) -> Dict[str, Any]:
    value = dict(fields)
    value["unit_id"] = sha256_value(value)
    return value


def build_evidence_universe(
    decision: Mapping[str, Any],
    observation: Mapping[str, Any],
    graph: Mapping[str, Any],
    llm_calls: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    key = source_key(decision)
    units: Dict[str, Dict[str, Any]] = {}
    structured = observation.get("structured_observation") if isinstance(observation, Mapping) else {}
    for pointer, value in _flatten_leaves(structured or {}):
        if pointer == "/action" or value is None:
            continue
        fields = {
            "source_record_key": list(key),
            "entity": pointer.split("/")[1] if len(pointer.split("/")) > 1 else "observation",
            "property_or_event": pointer,
            "value_or_polarity": value,
            "time_or_window": {"step": key[1], "kind": "current"},
            "source_field": "defender_observation_trace.jsonl" + pointer,
            "evidence_role": "local_visible_fact",
            "perturbable": pointer not in {"/success", "/phase", "/mission_phase"},
        }
        item = _unit(fields)
        units[item["unit_id"]] = item

    signals = graph.get("signals") if isinstance(graph, Mapping) else []
    for signal in signals or []:
        if not isinstance(signal, Mapping) or signal.get("topology_only") is True:
            continue
        fields = {
            "source_record_key": list(key),
            "entity": signal.get("target") or signal.get("signal_id"),
            "property_or_event": signal.get("signal_type"),
            "value_or_polarity": "observed",
            "time_or_window": {
                "first_seen": signal.get("first_seen"),
                "last_seen": signal.get("last_seen"),
                "kind": "graph_persistent",
            },
            "source_field": "policy_graph_events.jsonl",
            "evidence_role": "remote_communication" if signal.get("provenance") == "remote" else "local_visible_fact",
            "perturbable": True,
        }
        item = _unit(fields)
        units[item["unit_id"]] = item

    kill_payload = next(
        (call.get("task_payload") for call in llm_calls if call.get("step_name") == "kill_chain" and call.get("attempt") == 1),
        None,
    )
    visible = kill_payload.get("defender_visible_evidence") if isinstance(kill_payload, Mapping) else {}
    for event in (visible or {}).get("local_events") or []:
        if not isinstance(event, Mapping):
            continue
        fields = {
            "source_record_key": list(key),
            "entity": event.get("host"),
            "property_or_event": event.get("event_type"),
            "value_or_polarity": event.get("evidence_text"),
            "time_or_window": {
                "step": event.get("step_idx"),
                "age_steps": event.get("age_steps"),
                "kind": "historical" if (event.get("age_steps") or 0) > 0 else "current",
            },
            "source_field": event.get("source_field"),
            "evidence_role": "historical_fact" if (event.get("age_steps") or 0) > 0 else "local_visible_fact",
            "perturbable": True,
        }
        item = _unit(fields)
        units[item["unit_id"]] = item
    return sorted(units.values(), key=lambda item: item["unit_id"])


def adapt_explanation(
    *,
    method: str,
    raw_explanation: Mapping[str, Any],
    universe: Sequence[Mapping[str, Any]],
    record_step: int,
) -> Dict[str, Any]:
    """Apply the same exact-reference adapter to every explanation method."""
    by_text: Dict[str, List[str]] = defaultdict(list)
    by_id = {str(unit.get("unit_id")): unit for unit in universe}
    for unit in universe:
        value = unit.get("value_or_polarity")
        if isinstance(value, str) and value:
            by_text[value].append(str(unit["unit_id"]))

    explicit_ids = raw_explanation.get("evidence_unit_ids") or []
    references = raw_explanation.get("evidence") or []
    mapped: List[str] = []
    unmapped: List[Any] = []
    for value in explicit_ids:
        text = str(value)
        if text in by_id:
            mapped.append(text)
        else:
            unmapped.append(value)
    for value in references:
        if isinstance(value, str) and len(by_text.get(value, [])) == 1:
            mapped.append(by_text[value][0])
        elif isinstance(value, Mapping) and str(value.get("unit_id")) in by_id:
            mapped.append(str(value["unit_id"]))
        else:
            unmapped.append(value)
    mapped = sorted(set(mapped))
    if not mapped and not references and not explicit_ids:
        status = "EMPTY_EVIDENCE"
        completeness = "unable_to_extract"
        reason = "no_explicit_evidence_reference"
    elif unmapped and mapped:
        status = VALID
        completeness = "partial"
        reason = "some_references_unmapped"
    elif unmapped:
        status = "UNMAPPABLE"
        completeness = "unable_to_extract"
        reason = "no_reference_exactly_maps_to_input"
    elif len(mapped) == len(universe) and mapped:
        status = "NONSELECTIVE_ALL_INPUT"
        completeness = "complete"
        reason = "all_available_units_selected"
    else:
        status = VALID
        completeness = "complete"
        reason = None
    future = [
        uid for uid in mapped
        if _unit_latest_step(by_id[uid]) is not None and _unit_latest_step(by_id[uid]) > record_step
    ]
    if future:
        status = "INVALID_INPUT"
        reason = "future_evidence_reference"
    return {
        "adapter_version": IMPLEMENTATION_VERSION,
        "method": method,
        "status": status,
        "extraction_completeness": completeness,
        "reason": reason,
        "evidence_unit_ids": mapped,
        "unmapped_references": unmapped,
        "future_reference_ids": future,
        "raw_preserved": dict(raw_explanation),
        "correctness_claim": "NOT_ASSESSED",
    }


def _unit_latest_step(unit: Mapping[str, Any]) -> Optional[int]:
    time = unit.get("time_or_window")
    if not isinstance(time, Mapping):
        return None
    for field in ("step", "last_seen", "first_seen"):
        value = time.get(field)
        if isinstance(value, int):
            return value
    return None


def _native_raw(decision: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "kill_chain_context": decision.get("kill_chain_context"),
        "impact_analysis": decision.get("impact_analysis"),
        "original_action_audit": decision.get("original_action_audit"),
        "generated_strategy": decision.get("generated_strategy"),
        "generated_strategy_audit": decision.get("generated_strategy_audit"),
        "explanation_report": decision.get("explanation_report"),
    }


def _native_reference_input(decision: Mapping[str, Any]) -> Dict[str, Any]:
    kill = decision.get("kill_chain_context")
    evidence = ((kill or {}).get("kill_chain") or {}).get("evidence") if isinstance(kill, Mapping) else []
    return {"evidence": evidence or []}


def _safe_policy_metadata(decision: Mapping[str, Any]) -> Dict[str, Any]:
    security = decision.get("security_report") if isinstance(decision.get("security_report"), Mapping) else {}
    fields = (
        "generator_context",
        "remove_type_prob",
        "remove_type_rank",
        "remove_type_relative_prob",
        "remove_retarget_candidates",
        "restore_type_prob",
        "restore_type_rank",
        "restore_type_relative_prob",
        "restore_retarget_candidates",
        "valid_restore_action_count",
    )
    output = {field: decision.get(field) for field in fields if decision.get(field) is not None}
    if security.get("generator_context") is not None:
        output["generator_context"] = security.get("generator_context")
    return _drop_forbidden(output)


def _candidate_actions(decision: Mapping[str, Any], llm_calls: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    candidates = []
    semantics = []
    for call in llm_calls:
        payload = call.get("task_payload")
        if not isinstance(payload, Mapping):
            continue
        for field in ("retarget_candidates", "candidate_action_semantics"):
            values = payload.get(field)
            if isinstance(values, list):
                (semantics if field.endswith("semantics") else candidates).extend(values)
    security = decision.get("security_report") if isinstance(decision.get("security_report"), Mapping) else {}
    return _drop_forbidden({
        "proposed": {
            "action_id": decision.get("proposed_action_id"),
            "action_text": decision.get("proposed_action_text"),
            "normalized_action": decision.get("original_action"),
        },
        "policy_generator_context": security.get("generator_context") or {},
        "retarget_candidates": candidates,
        "candidate_action_semantics": semantics,
    })


def _drop_forbidden(value: Any) -> Any:
    """Copy a saved input while removing protocol-forbidden field names."""
    if isinstance(value, Mapping):
        return {
            str(key): _drop_forbidden(item)
            for key, item in value.items()
            if str(key).lower() not in FORBIDDEN_EXPLAINER_KEYS
        }
    if isinstance(value, list):
        return [_drop_forbidden(item) for item in value]
    return value


def _drop_label_leakage(value: Any) -> Any:
    """Remove outcome/privileged labels while retaining raw model outputs."""
    if isinstance(value, Mapping):
        return {
            str(key): _drop_label_leakage(item)
            for key, item in value.items()
            if str(key).lower() not in LABEL_LEAKAGE_KEYS
        }
    if isinstance(value, list):
        return [_drop_label_leakage(item) for item in value]
    return value


def _forbidden_paths(value: Any, path: str = "") -> List[str]:
    found: List[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}/{key}"
            if str(key).lower() in FORBIDDEN_EXPLAINER_KEYS:
                found.append(child)
            found.extend(_forbidden_paths(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_forbidden_paths(item, f"{path}/{index}"))
    return found


def _collect_selected(path: Path, selected: set) -> Tuple[Dict[Tuple[int, int, str], Dict[str, Any]], Dict[Tuple[int, int, str], int]]:
    rows: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    lines: Dict[Tuple[int, int, str], int] = {}
    for line_no, row in iter_jsonl(path):
        key = source_key(row)
        if key not in selected:
            continue
        if key in rows:
            raise ValueError(f"{path}: duplicate selected key {key}")
        rows[key] = row
        lines[key] = line_no
    missing = selected - set(rows)
    if missing:
        raise ValueError(f"{path}: missing selected keys: {sorted(missing)[:3]}")
    return rows, lines


def _collect_calls(path: Path, selected: set) -> Tuple[Dict[Tuple[int, int, str], List[Dict[str, Any]]], Dict[Tuple[int, int, str], List[int]]]:
    rows: Dict[Tuple[int, int, str], List[Dict[str, Any]]] = defaultdict(list)
    lines: Dict[Tuple[int, int, str], List[int]] = defaultdict(list)
    call_ids = set()
    for line_no, row in iter_jsonl(path):
        key = source_key(row)
        if key not in selected:
            continue
        call_id = row.get("call_index")
        if call_id in call_ids:
            raise ValueError(f"duplicate call_index {call_id}")
        call_ids.add(call_id)
        rows[key].append(row)
        lines[key].append(line_no)
    for key in rows:
        rows[key].sort(key=lambda row: int(row.get("call_index") or -1))
    return rows, lines


def _collect_graph_states(path: Path, selected: set) -> Tuple[Dict[Tuple[int, int, str], Dict[str, Any]], Dict[Tuple[int, int, str], Optional[int]]]:
    targets: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    for episode, step, agent in selected:
        targets[(episode, agent)].append(step)
    targets = {group: sorted(set(steps)) for group, steps in targets.items()}
    states: Dict[Tuple[int, str], Dict[str, Any]] = defaultdict(lambda: {"signals": {}, "available": False, "unavailable_reason": "no_event", "graph_state_id": None})
    output: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    lines: Dict[Tuple[int, int, str], Optional[int]] = {}
    positions = {group: 0 for group in targets}

    def capture(group: Tuple[int, str], step: int, line_no: Optional[int]) -> None:
        state = states[group]
        key = (group[0], step, group[1])
        output[key] = {
            "available": state["available"],
            "unavailable_reason": state["unavailable_reason"],
            "graph_state_id": state["graph_state_id"],
            "signals": sorted(state["signals"].values(), key=lambda item: str(item.get("signal_id"))),
            "reconstruction": "baseline_plus_changed_signal_upserts",
        }
        lines[key] = line_no

    for line_no, event in iter_jsonl(path):
        group = (int(event["episode"]), str(event["agent"]))
        if group not in targets:
            continue
        event_step = int(event["step"])
        position = positions[group]
        while position < len(targets[group]) and targets[group][position] < event_step:
            capture(group, targets[group][position], None)
            position += 1
        state = states[group]
        if event.get("event_type") == "baseline":
            state["signals"] = {str(item.get("signal_id")): dict(item) for item in event.get("signals") or []}
        else:
            for item in event.get("changed_signals") or []:
                state["signals"][str(item.get("signal_id"))] = dict(item)
        state["available"] = event.get("available") is True
        state["unavailable_reason"] = event.get("unavailable_reason")
        state["graph_state_id"] = event.get("graph_state_id")
        if position < len(targets[group]) and targets[group][position] == event_step:
            capture(group, event_step, line_no)
            position += 1
        positions[group] = position
    for group, steps in targets.items():
        position = positions[group]
        while position < len(steps):
            capture(group, steps[position], None)
            position += 1
    return output, lines


def build_dataset(project_root: Path, output_dir: Path) -> Dict[str, Any]:
    project_root = project_root.resolve()
    output_dir = output_dir.resolve()
    design_dir = project_root / "eddc" / "paper" / "experiment_design" / "offline_xai_v1_2_1"
    identity_path = design_dir / "source_identity.json"
    protocol_path = design_dir / "02_evaluation_protocol.md"
    baseline_path = design_dir / "02_baseline_feasibility.md"
    for required in (identity_path, protocol_path, baseline_path):
        if not required.is_file():
            raise FileNotFoundError(f"required prior-stage artifact missing: {required}")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    namespace = str(identity["source_namespace"])
    source_dir = project_root / str(identity["source_relative"])
    expected_source = "runs/baseline/eddc_v1_2_1_main_10ep_500steps_seed123"
    if identity.get("source_relative") != expected_source or not source_dir.is_dir():
        raise ValueError("Stage 1 identity does not point to the designated source")
    if "PROTOCOL_FROZEN_USER_CONFIRMED" not in protocol_path.read_text(encoding="utf-8"):
        raise ValueError("Stage 2 protocol is not user-confirmed and frozen")
    if "BASELINE_PLAN_FROZEN_USER_CONFIRMED" not in baseline_path.read_text(encoding="utf-8"):
        raise ValueError("Stage 2 baseline plan is not user-confirmed and frozen")

    decision_path = source_dir / "llm_explanations.jsonl"
    candidates: List[Dict[str, Any]] = []
    for line_no, row in iter_jsonl(decision_path):
        candidates.append(_candidate_minimal(row, namespace, line_no))
    samples = select_samples(candidates)
    selected_meta = samples["main"] + samples["smoke"]
    selected = {tuple(row["key"]) for row in selected_meta}
    decisions, decision_lines = _collect_selected(decision_path, selected)
    actions, action_lines = _collect_selected(source_dir / "action_execution_trace.jsonl", selected)
    observations, observation_lines = _collect_selected(source_dir / "defender_observation_trace.jsonl", selected)
    calls, call_lines = _collect_calls(source_dir / "llm_io.jsonl", selected)
    graphs, graph_lines = _collect_graph_states(source_dir / "policy_graph_events.jsonl", selected)
    role_by_id = {str(row["record_id"]): str(row["sample_role"]) for row in selected_meta}
    intensive_ids = {str(row["record_id"]) for row in samples["intensive"]}
    records: List[Dict[str, Any]] = []
    native_rows: List[Dict[str, Any]] = []
    issue_counts: Counter = Counter()
    extraction_counts: Counter = Counter()
    main_issue_counts: Counter = Counter()
    main_extraction_counts: Counter = Counter()

    for meta in sorted(selected_meta, key=lambda row: (row["episode"], row["step"], row["agent"])):
        key = tuple(meta["key"])
        decision = decisions[key]
        action = actions[key]
        observation = observations[key]
        graph = graphs[key]
        record_calls = calls.get(key, [])
        rid = str(meta["record_id"])
        target = y_from_decision(decision)
        security = decision.get("security_report") if isinstance(decision.get("security_report"), Mapping) else {}
        redaction_probe = {
            "generator_context": security.get("generator_context"),
            "llm_task_payloads": [call.get("task_payload") for call in record_calls],
        }
        source_redaction_paths = _forbidden_paths(redaction_probe)
        policy_metadata = _safe_policy_metadata(decision)
        candidates_value = _candidate_actions(decision, record_calls)
        frozen_input = {
            "source_record_key": list(key),
            "observation": observation,
            "proposed_action": candidates_value["proposed"],
            "candidate_actions": candidates_value,
            "policy_metadata": policy_metadata,
            "policy_graph_state": graph,
            "last_action": decision.get("last_action"),
            "record_metadata": {
                "observation_tick_id": action.get("observation_tick_id"),
                "observation_source": action.get("observation_source"),
                "policy_graph_summary": action.get("policy_graph_summary"),
            },
        }
        explainer_input = {
            "record_id": rid,
            "x": frozen_input,
            "fixed_target_y": target,
            "task": "Explain this fixed EDDC controller decision without selecting another action.",
        }
        forbidden = _forbidden_paths(explainer_input)
        if forbidden:
            raise ValueError(f"leakage fields in explainer input for {rid}: {forbidden[:3]}")
        completeness_reasons = [
            "lossless_policy_tensor_not_recorded",
            "action_map_and_action_mask_provenance_not_recorded",
            "complete_candidate_action_set_not_recorded",
            "pipeline_host_profile_cache_not_losslessly_recorded",
            "historical_pipeline_source_hash_not_recorded",
        ]
        if not record_calls:
            completeness_reasons.append("no_llm_stage_payloads_for_deterministic_route")
        input_completeness = "PARTIAL"
        universe = build_evidence_universe(decision, observation, graph, record_calls)
        native_raw = _native_raw(decision)
        if decision.get("audit_executed") is True:
            adapted = adapt_explanation(
                method="eddc_native",
                raw_explanation=_native_reference_input(decision),
                universe=universe,
                record_step=key[1],
            )
        else:
            adapted = {
                "adapter_version": IMPLEMENTATION_VERSION,
                "method": "eddc_native",
                "status": NA,
                "extraction_completeness": "not_applicable",
                "reason": "deterministic_low_risk_route_did_not_execute_native_llm_explanation",
                "evidence_unit_ids": [],
                "unmapped_references": [],
                "future_reference_ids": [],
                "raw_preserved": _native_reference_input(decision),
                "correctness_claim": "NOT_ASSESSED",
            }
        issue_counts[adapted["status"]] += 1
        extraction_counts[adapted["extraction_completeness"]] += 1
        if role_by_id[rid] != "smoke":
            main_issue_counts[adapted["status"]] += 1
            main_extraction_counts[adapted["extraction_completeness"]] += 1
        source_locator = {
            "llm_explanations_line": decision_lines[key],
            "action_execution_trace_line": action_lines[key],
            "defender_observation_trace_line": observation_lines[key],
            "llm_io_lines": call_lines.get(key, []),
            "llm_call_ids": [row.get("call_index") for row in record_calls],
            "graph_event_line": graph_lines.get(key),
            "graph_state_id": graph.get("graph_state_id"),
        }
        row = {
            "schema_version": "offline-xai-frozen-record-v1",
            "record_id": rid,
            "sample_role": role_by_id[rid],
            "intensive": rid in intensive_ids,
            "source_namespace": namespace,
            "source_locator": source_locator,
            "episode": key[0],
            "step": key[1],
            "agent": key[2],
            "method_identity": {
                "method_version": METHOD_VERSION,
                "protocol_version": PROTOCOL_VERSION,
                "implementation_version": IMPLEMENTATION_VERSION,
                "historical_identity_status": identity.get("historical_identity", {}).get("status"),
                "run_manifest_sha256": namespace.rsplit("manifest-sha256:", 1)[-1],
                "historical_config_sha256": identity.get("historical_run_manifest", {}).get("config_hash"),
                "historical_prompt_sha256": identity.get("historical_run_manifest", {}).get("prompt_hashes"),
                "historical_action_semantics_sha256": identity.get("historical_run_manifest", {}).get("action_semantics_hash"),
                "current_pipeline_sha256_not_historical_proof": identity.get("current_protected_file_sha256", {}).get("eddc/eddc/pipeline.py"),
            },
            "frozen_f_input": frozen_input,
            "input_hash": sha256_value(frozen_input),
            "input_completeness": input_completeness,
            "input_limitations": completeness_reasons,
            "input_redactions": source_redaction_paths,
            "field_recovery": {
                "defender_observation": "DIRECT_LOG",
                "proposed_action": "DIRECT_LOG",
                "selected_y": "DIRECT_LOG_AND_DETERMINISTIC_NORMALIZATION",
                "actual_action_application": "DIRECT_LOG",
                "llm_stage_inputs_and_outputs": "DIRECT_LOG" if record_calls else NA,
                "bounded_evidence_history": "DIRECT_KILL_CHAIN_TASK_PAYLOAD" if record_calls else "MISSING",
                "policy_graph_state": "DETERMINISTIC_BASELINE_DELTA_RECONSTRUCTION",
                "pipeline_host_profile_cache": "PARTIAL_DERIVED_FIELDS_ONLY",
                "policy_tensor_action_map_action_mask": "MISSING",
                "complete_candidate_action_set": "MISSING",
            },
            "candidate_actions": candidates_value,
            "selected_y": target,
            "actual_action_application": {
                field: action.get(field)
                for field in (
                    "submitted_action", "executed_action", "applied_action", "execution_status",
                    "override_recommended", "override_applied", "application_reason",
                    "applied_action_source",
                )
            },
            "posthoc_explainer_input": explainer_input,
            "evidence_universe": universe,
            "native_explanation": native_raw,
            "native_execution_trace": _drop_label_leakage(record_calls),
            "native_adapted_explanation": adapted,
            "leakage_check": {"status": "PASS", "forbidden_paths": []},
        }
        records.append(row)
        native_rows.append({
            "schema_version": "offline-xai-method-result-v1",
            "record_id": rid,
            "episode": key[0],
            "step": key[1],
            "agent": key[2],
            "method": "eddc_native",
            "run_id": "historical_saved_output",
            "replicate": 1,
            "condition": {"kind": "historical_baseline"},
            "status": adapted["status"],
            "target_y": target,
            "observed_y": target,
            "input_hash": row["input_hash"],
            "universe": universe,
            "explanation": adapted,
            "cost": {
                "tokens": _sum_usage(record_calls, "total_tokens"),
                "attempts": len(record_calls) if record_calls else (0 if not decision.get("audit_executed") else None),
                "latency_sec": decision.get("llm_time_seconds"),
                "cost_class": "historical_sunk_cost",
            },
        })

    main_ids = {row["record_id"] for row in samples["main"]}
    smoke_ids = {row["record_id"] for row in samples["smoke"]}
    main_records = [row for row in records if row["record_id"] in main_ids]
    smoke_records = [row for row in records if row["record_id"] in smoke_ids]
    main_native = [row for row in native_rows if row["record_id"] in main_ids]
    ledger = []
    for row in candidates:
        rid = str(row["record_id"])
        if rid in smoke_ids:
            status, reason = "SELECTED_SMOKE", None
        elif rid in main_ids:
            status, reason = "SELECTED_MAIN", None
        else:
            status, reason = "NOT_SELECTED", "deterministic_frozen_hash_rank_or_route_quota"
        ledger.append({
            "record_id": rid,
            "episode": row["episode"],
            "step": row["step"],
            "agent": row["agent"],
            "audit_executed": row["audit_executed"],
            "execution_disposition": row["execution_disposition"],
            "sampling_status": status,
            "exclusion_reason": reason,
        })

    write_jsonl(output_dir / "main_records.jsonl", main_records)
    write_jsonl(output_dir / "smoke_records.jsonl", smoke_records)
    write_jsonl(output_dir / "intensive_record_ids.jsonl", [
        {k: row[k] for k in ("record_id", "episode", "step", "agent", "execution_disposition")}
        for row in samples["intensive"]
    ])
    write_jsonl(output_dir / "sampling_ledger.jsonl", ledger)
    write_jsonl(output_dir / "native_adapted_results.jsonl", main_native)
    output_files = [
        "main_records.jsonl", "smoke_records.jsonl", "intensive_record_ids.jsonl",
        "sampling_ledger.jsonl", "native_adapted_results.jsonl",
    ]
    expected_files = identity.get("source_files") or {}
    source_checks = {}
    for name in (
        "run_manifest.json", "llm_explanations.jsonl", "action_execution_trace.jsonl",
        "defender_observation_trace.jsonl", "llm_io.jsonl", "policy_graph_events.jsonl",
    ):
        actual = sha256_file(source_dir / name)
        expected = (expected_files.get(name) or {}).get("sha256")
        source_checks[name] = {"expected_sha256": expected, "actual_sha256": actual, "match": expected == actual}
    manifest = {
        "schema_version": "offline-xai-data-manifest-v1",
        "method_version": METHOD_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "implementation_version": IMPLEMENTATION_VERSION,
        "sampling_salt": SALT,
        "source_relative": expected_source,
        "source_namespace": namespace,
        "source_identity_sha256": sha256_file(identity_path),
        "protocol_sha256": sha256_file(protocol_path),
        "baseline_feasibility_sha256": sha256_file(baseline_path),
        "source_integrity": source_checks,
        "counts": {
            "source_candidates": len(candidates),
            "main": len(main_records),
            "main_deterministic": sum(row["sample_role"] == "main_deterministic" for row in main_records),
            "main_audited": sum(row["sample_role"] == "main_audited" for row in main_records),
            "intensive": len(samples["intensive"]),
            "smoke": len(smoke_records),
            "native_adaptation_status": dict(sorted(issue_counts.items())),
            "native_extraction_completeness": dict(sorted(extraction_counts.items())),
            "main_native_adaptation_status": dict(sorted(main_issue_counts.items())),
            "main_native_extraction_completeness": dict(sorted(main_extraction_counts.items())),
        },
        "input_completeness": "PARTIAL_FOR_ALL_SELECTED_RECORDS",
        "input_limitations": [
            "The designated source does not contain lossless policy tensors, action maps, or action masks.",
            "The historical pipeline source hash is not recorded.",
            "Saved input supports deterministic data preparation but does not prove full online/offline F equivalence.",
        ],
        "selection": {
            "main_rule": "20 deterministic plus 80 audited with frozen episode/route quotas and SHA-256 ranking",
            "intensive_rule": "30 route-balanced records selected only from formal audited records",
            "smoke_rule": "one audited original_approved record per episode, disjoint from formal records",
            "population_inference": "not probability sampling; no inclusion probabilities claimed",
        },
        "outputs": {},
        "operations": {
            "model_API_called": False,
            "SSH_called": False,
            "files_uploaded": False,
            "remote_process_started": False,
            "online_pipeline_called": False,
            "dynamic_experiment_rerun": False,
        },
    }
    write_json(output_dir / "data_manifest.json", manifest)
    for name in output_files:
        path = output_dir / name
        manifest["outputs"][name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    write_json(output_dir / "data_manifest.json", manifest)
    return manifest


def _sum_usage(calls: Sequence[Mapping[str, Any]], field: str) -> Optional[int]:
    values = []
    for call in calls:
        metadata = call.get("response_metadata")
        usage = metadata.get("usage") if isinstance(metadata, Mapping) else None
        value = usage.get(field) if isinstance(usage, Mapping) else None
        if isinstance(value, int):
            values.append(value)
    return sum(values) if values else None


def adjusted_overlap(left: Sequence[str], right: Sequence[str], universe: Sequence[str]) -> Dict[str, Any]:
    a_set, b_set, u_set = set(left), set(right), set(universe)
    if not u_set or not a_set or not b_set:
        return {"status": "EMPTY_EVIDENCE", "value": None}
    if not a_set <= u_set or not b_set <= u_set:
        return {"status": "INVALID_INPUT", "value": None}
    d, a, b = len(u_set), len(a_set), len(b_set)
    if d <= 1:
        return {"status": NA, "value": None, "reason": "universe_too_small"}
    if a >= d or b >= d:
        return {"status": "NONSELECTIVE_ALL_INPUT", "value": None}
    overlap = len(a_set & b_set)
    expected = a * b / d
    denominator = (a + b) / 2.0 - expected
    if denominator <= 0:
        return {"status": NA, "value": None, "reason": "nonpositive_denominator"}
    return {
        "status": VALID,
        "value": (overlap - expected) / denominator,
        "a": a,
        "b": b,
        "overlap": overlap,
        "universe_size": d,
        "jaccard": overlap / len(a_set | b_set),
    }


def validate_result_rows(rows: Sequence[Mapping[str, Any]], expected_ids: Sequence[str]) -> Dict[str, Any]:
    expected = set(expected_ids)
    seen = set()
    duplicate = []
    foreign = []
    for index, row in enumerate(rows):
        rid = str(row.get("record_id") or "")
        if rid not in expected:
            foreign.append({"index": index, "record_id": rid})
        identity = (
            rid,
            str(row.get("method")),
            str(row.get("run_id")),
            row.get("replicate"),
            canonical_json(row.get("condition")),
        )
        if identity in seen:
            duplicate.append({"index": index, "identity": list(identity[:-1]) + [identity[-1]]})
        seen.add(identity)
    present = {str(row.get("record_id")) for row in rows if str(row.get("record_id")) in expected}
    return {
        "status": "PASS" if not duplicate and not foreign else "FAIL",
        "duplicate": duplicate,
        "foreign": foreign,
        "missing_record_ids": sorted(expected - present),
    }


def _status_value(status: str, value: Optional[float], reason: Optional[str] = None) -> Dict[str, Any]:
    result = {"status": status, "value": value}
    if reason:
        result["reason"] = reason
    return result


def text_diagnostics(row: Mapping[str, Any]) -> Dict[str, Any]:
    universe = {str(unit.get("unit_id")): unit for unit in row.get("universe") or []}
    explanation = row.get("explanation") if isinstance(row.get("explanation"), Mapping) else {}
    references = list(dict.fromkeys(str(value) for value in explanation.get("evidence_unit_ids") or []))
    valid_references = [value for value in references if value in universe]
    nonexistent = [value for value in references if value not in universe]
    record_step = row.get("step")
    future = [
        value for value in valid_references
        if isinstance(record_step, int)
        and _unit_latest_step(universe[value]) is not None
        and _unit_latest_step(universe[value]) > record_step
    ]
    claims = explanation.get("claims") or []
    verifiable = 0
    contradictions = 0
    unverifiable = 0
    for claim in claims:
        if not isinstance(claim, Mapping):
            unverifiable += 1
            continue
        uid = str(claim.get("unit_id") or "")
        unit = universe.get(uid)
        if unit is None:
            unverifiable += 1
            continue
        verifiable += 1
        if "value_or_polarity" in claim and canonical_json(claim.get("value_or_polarity")) != canonical_json(unit.get("value_or_polarity")):
            contradictions += 1
    reference_total = len(references)
    claim_total = len(claims)
    return {
        "reference_match_rate": _status_value(VALID, len(valid_references) / reference_total) if reference_total else _status_value(NA, None, "no_explicit_references"),
        "verification_coverage": _status_value(VALID, verifiable / claim_total) if claim_total else _status_value(NA, None, "no_structured_fact_claims"),
        "contradiction_rate": _status_value(VALID, contradictions / verifiable) if verifiable else _status_value(NA, None, "no_verifiable_claims"),
        "unverifiable_rate": _status_value(VALID, unverifiable / claim_total) if claim_total else _status_value(NA, None, "no_structured_fact_claims"),
        "counts": {
            "references": reference_total,
            "matched_references": len(valid_references),
            "nonexistent_references": len(nonexistent),
            "future_references": len(future),
            "claims": claim_total,
            "verifiable_claims": verifiable,
            "contradictions": contradictions,
            "unverifiable_claims": unverifiable,
        },
        "invalid_reference_ids": nonexistent,
        "future_reference_ids": future,
    }


def _technical_valid(row: Mapping[str, Any]) -> bool:
    return row.get("status") == VALID and isinstance(row.get("observed_y"), Mapping)


def _evidence_ids(row: Mapping[str, Any]) -> List[str]:
    explanation = row.get("explanation") if isinstance(row.get("explanation"), Mapping) else {}
    return [str(value) for value in explanation.get("evidence_unit_ids") or []]


def _universe_ids(row: Mapping[str, Any]) -> List[str]:
    return [str(unit.get("unit_id")) for unit in row.get("universe") or [] if unit.get("perturbable") is not False]


def _group(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str], List[Mapping[str, Any]]]:
    output: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        output[(str(row.get("record_id")), str(row.get("method")))].append(row)
    return output


def _condition_kind(row: Mapping[str, Any]) -> str:
    condition = row.get("condition")
    return str(condition.get("kind")) if isinstance(condition, Mapping) else ""


def _metric_stability(group: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    baseline = sorted(
        [row for row in group if _condition_kind(row) == "baseline"],
        key=lambda row: int(row.get("replicate") or 0),
    )
    if len(baseline) < 2:
        return _status_value(NOT_MEASURED, None, "fewer_than_two_saved_baseline_replicates")
    pair_values = []
    pair_rows = []
    for index, left in enumerate(baseline):
        for right in baseline[index + 1:]:
            if not _technical_valid(left) or not _technical_valid(right):
                continue
            if not same_y(left.get("observed_y"), left.get("target_y")) or not same_y(right.get("observed_y"), right.get("target_y")):
                pair_rows.append({"status": "DECISION_CHANGED", "replicates": [left.get("replicate"), right.get("replicate")]})
                continue
            overlap = adjusted_overlap(_evidence_ids(left), _evidence_ids(right), _universe_ids(left))
            pair_rows.append(dict(overlap, replicates=[left.get("replicate"), right.get("replicate")]))
            if overlap["status"] == VALID:
                pair_values.append(overlap["value"])
    if not pair_values:
        return {"status": NA, "value": None, "reason": "no_valid_common_target_pairs", "pairs": pair_rows}
    return {"status": VALID, "value": statistics.fmean(pair_values), "pairs": pair_rows, "scored_pairs": len(pair_values)}


def _decision_repeat_diagnostics(group: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    baseline = sorted(
        [row for row in group if _condition_kind(row) == "baseline"],
        key=lambda row: int(row.get("replicate") or 0),
    )
    if not baseline:
        unavailable = _status_value(NOT_MEASURED, None, "no_saved_baseline_replicates")
        return {"target_retention": unavailable, "pairwise_agreement": unavailable, "common_target_condition_rate": unavailable}
    valid = [row for row in baseline if _technical_valid(row)]
    target_retention = (
        _status_value(VALID, statistics.fmean(1.0 if same_y(row.get("observed_y"), row.get("target_y")) else 0.0 for row in valid))
        if valid else _status_value(NOT_MEASURED, None, "no_technically_valid_baseline_replicates")
    )
    valid_pairs = []
    common_target_pairs = 0
    planned_pairs = 3 if len(baseline) == 3 else len(baseline) * (len(baseline) - 1) // 2
    for index, left in enumerate(baseline):
        for right in baseline[index + 1:]:
            if _technical_valid(left) and _technical_valid(right):
                valid_pairs.append(1.0 if same_y(left.get("observed_y"), right.get("observed_y")) else 0.0)
                if same_y(left.get("observed_y"), left.get("target_y")) and same_y(right.get("observed_y"), right.get("target_y")):
                    common_target_pairs += 1
    pairwise = _status_value(VALID, statistics.fmean(valid_pairs)) if valid_pairs else _status_value(NOT_MEASURED, None, "no_technically_valid_pairs")
    common = _status_value(VALID, common_target_pairs / planned_pairs) if planned_pairs else _status_value(NOT_MEASURED, None, "fewer_than_two_replicates")
    common["planned_pairs"] = planned_pairs
    common["valid_query_pairs"] = len(valid_pairs)
    return {"target_retention": target_retention, "pairwise_agreement": pairwise, "common_target_condition_rate": common}


def _metric_robustness(group: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    baseline = {row.get("replicate"): row for row in group if _condition_kind(row) == "baseline"}
    transformed = {row.get("replicate"): row for row in group if _condition_kind(row) == "r1"}
    common = sorted(set(baseline) & set(transformed), key=lambda value: int(value or 0))
    if not common:
        return _status_value(NOT_MEASURED, None, "no_saved_r1_pairs")
    values = []
    pairs = []
    for replicate in common:
        left, right = baseline[replicate], transformed[replicate]
        if not _technical_valid(left) or not _technical_valid(right):
            pairs.append({"replicate": replicate, "status": "TECHNICAL_FAILURE"})
            continue
        if not same_y(left.get("observed_y"), left.get("target_y")) or not same_y(right.get("observed_y"), right.get("target_y")):
            pairs.append({"replicate": replicate, "status": "DECISION_CHANGED"})
            continue
        overlap = adjusted_overlap(_evidence_ids(left), _evidence_ids(right), _universe_ids(left))
        pairs.append(dict(overlap, replicate=replicate))
        if overlap["status"] == VALID:
            values.append(overlap["value"])
    if values:
        result = {"status": VALID, "value": statistics.fmean(values), "pairs": pairs}
    else:
        result = {"status": NA, "value": None, "reason": "no_valid_r1_pairs", "pairs": pairs}
    technically_valid = [
        replicate for replicate in common
        if _technical_valid(baseline[replicate]) and _technical_valid(transformed[replicate])
    ]
    result["decision_change_rate"] = (
        _status_value(
            VALID,
            statistics.fmean(
                0.0 if same_y(baseline[replicate].get("observed_y"), transformed[replicate].get("observed_y")) else 1.0
                for replicate in technically_valid
            ),
        )
        if technically_valid else _status_value(NOT_MEASURED, None, "no_technically_valid_r1_pairs")
    )
    return result


def _change_rate(rows: Sequence[Mapping[str, Any]], target: Mapping[str, Any]) -> Optional[float]:
    if not rows or not all(_technical_valid(row) for row in rows):
        return None
    return statistics.fmean(0.0 if same_y(row.get("observed_y"), target) else 1.0 for row in rows)


def _metric_dependency(group: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    control = [row for row in group if _condition_kind(row) == "control"]
    evidence = [row for row in group if _condition_kind(row) == "evidence_delete"]
    random_rows = [row for row in group if _condition_kind(row) == "random_delete"]
    if not control and not evidence and not random_rows:
        return _status_value(NOT_MEASURED, None, "no_saved_intervention_results")
    if len(control) != 3 or len(evidence) != 3 or len(random_rows) != 9:
        return _status_value(NA, None, "incomplete_3_3_9_intervention_panel")
    all_rows = control + evidence + random_rows
    failures = Counter(str(row.get("status")) for row in all_rows if not _technical_valid(row))
    if failures:
        return {"status": "TECHNICAL_FAILURE", "value": None, "failure_counts": dict(failures)}
    target = control[0].get("target_y")
    q0 = _change_rate(control, target)
    q_s = _change_rate(evidence, target)
    q_b = _change_rate(random_rows, target)
    if None in (q0, q_s, q_b):
        return _status_value(NA, None, "invalid_intervention_outcomes")
    return {
        "status": VALID,
        "value": q_s - q_b,
        "q0": q0,
        "qS": q_s,
        "qB": q_b,
        "excess_S": q_s - q0,
        "excess_B": q_b - q0,
        "valid_counts": {"control": 3, "evidence_delete": 3, "random_delete": 9},
    }


def compute_metrics(rows: Sequence[Mapping[str, Any]], manifest_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    allowed_ids = [str(row["record_id"]) for row in manifest_records]
    expected_ids = [str(row["record_id"]) for row in manifest_records if row.get("intensive") is True]
    validation = validate_result_rows(rows, allowed_ids)
    records_by_id = {str(row["record_id"]): row for row in manifest_records}
    validation["target_mismatch"] = []
    validation["input_hash_mismatch"] = []
    for index, row in enumerate(rows):
        expected = records_by_id.get(str(row.get("record_id")))
        if expected is None:
            continue
        if isinstance(expected.get("selected_y"), Mapping) and not same_y(row.get("target_y"), expected.get("selected_y")):
            validation["target_mismatch"].append(index)
        if expected.get("input_hash") is not None and row.get("input_hash") != expected.get("input_hash"):
            validation["input_hash_mismatch"].append(index)
    if validation["target_mismatch"] or validation["input_hash_mismatch"]:
        validation["status"] = "FAIL"
    if validation["status"] == "FAIL":
        raise ValueError(f"result identity validation failed: {validation}")
    planned = set(expected_ids)
    grouped = _group([row for row in rows if str(row.get("record_id")) in planned])
    record_metrics = []
    for (rid, method), group in sorted(grouped.items()):
        first = group[0]
        statuses = Counter(str(row.get("status")) for row in group)
        costs = {}
        for field in ("tokens", "attempts", "latency_sec"):
            values = [row.get("cost", {}).get(field) for row in group if isinstance(row.get("cost"), Mapping)]
            numeric = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
            costs[field] = {"value": sum(numeric) if numeric else None, "known_count": len(numeric), "row_count": len(group)}
        diagnostics = [text_diagnostics(row) for row in group]
        record_metrics.append({
            "record_id": rid,
            "method": method,
            "episode": first.get("episode"),
            "planned": True,
            "applicable": any(row.get("status") != NA for row in group),
            "attempted": any(row.get("status") not in {NOT_MEASURED, "BUDGET_STOPPED"} for row in group),
            "valid": sum(row.get("status") == VALID for row in group),
            "conditioned": sum(_technical_valid(row) and same_y(row.get("observed_y"), row.get("target_y")) for row in group),
            "scored": None,
            "status_counts": dict(sorted(statuses.items())),
            "decision_repeat": _decision_repeat_diagnostics(group),
            "stability": _metric_stability(group),
            "robustness": _metric_robustness(group),
            "evidence_dependency": _metric_dependency(group),
            "text_diagnostics": diagnostics,
            "cost": costs,
        })
    summary = summarize_record_metrics(record_metrics, expected_ids)
    return {
        "schema_version": "offline-xai-metrics-v1",
        "protocol_version": PROTOCOL_VERSION,
        "implementation_version": IMPLEMENTATION_VERSION,
        "identity_validation": validation,
        "record_metrics": record_metrics,
        "summary": summary,
    }


def summarize_record_metrics(record_metrics: Sequence[Mapping[str, Any]], expected_ids: Sequence[str]) -> Dict[str, Any]:
    methods = sorted({str(row["method"]) for row in record_metrics})
    output = {"planned_intensive_records": len(set(expected_ids)), "methods": {}}
    for method in methods:
        rows = [row for row in record_metrics if row["method"] == method]
        metric_summary = {}
        for name in ("stability", "robustness", "evidence_dependency"):
            per_episode_values: Dict[int, List[float]] = defaultdict(list)
            for row in rows:
                if row[name]["status"] == VALID:
                    per_episode_values[int(row["episode"])].append(float(row[name]["value"]))
            episode_means = {str(episode): statistics.fmean(values) for episode, values in sorted(per_episode_values.items())}
            values = [value for episode_values in per_episode_values.values() for value in episode_values]
            status = VALID if episode_means else NOT_MEASURED
            metric_summary[name] = {
                "status": status,
                "value": statistics.fmean(episode_means.values()) if episode_means else None,
                "record_values": len(values),
                "independent_episodes": len(episode_means),
                "per_episode_equal_weight_inputs": episode_means,
            }
        status_counts = Counter()
        text_counts = Counter()
        cost_fields: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            status_counts.update(row["status_counts"])
            for diagnostic in row.get("text_diagnostics") or []:
                text_counts.update(diagnostic.get("counts") or {})
        for field in ("tokens", "attempts", "latency_sec"):
            known = [row["cost"][field]["value"] for row in rows if row["cost"][field]["value"] is not None]
            cost_fields[field] = {
                "sum": sum(known) if known else None,
                "records_with_known_sum": len(known),
                "records_present": len(rows),
            }
        output["methods"][method] = {
            "records_present": len({row["record_id"] for row in rows}),
            "status_counts": dict(sorted(status_counts.items())),
            "coverage": {
                "planned_records": len(set(expected_ids)),
                "records_present": len({row["record_id"] for row in rows}),
                "valid_output_rows": status_counts.get(VALID, 0),
                "technical_failure_rows": sum(status_counts.get(status, 0) for status in FAILURE_STATUSES),
            },
            "text_diagnostic_counts": dict(sorted(text_counts.items())),
            "cost": cost_fields,
            "metrics": metric_summary,
        }
    common_panel = {}
    for name in ("stability", "robustness", "evidence_dependency"):
        by_record: Dict[str, Dict[str, str]] = defaultdict(dict)
        for row in record_metrics:
            by_record[str(row["record_id"])][str(row["method"])] = str(row[name]["status"])
        common_ids = [rid for rid, statuses in by_record.items() if methods and set(statuses) == set(methods) and all(value == VALID for value in statuses.values())]
        common_panel[name] = {
            "status": VALID if common_ids else NOT_MEASURED,
            "common_valid_records": len(common_ids),
            "record_ids": sorted(common_ids),
        }
    output["common_panel_coverage"] = common_panel
    output["note"] = "Record means are descriptive only; episode-cluster inference requires real repeated/intervention results."
    return output


def run_metric_calculator(results_path: Path, records_path: Path, output_dir: Path) -> Dict[str, Any]:
    rows = [row for _, row in iter_jsonl(results_path)]
    manifest_records = [row for _, row in iter_jsonl(records_path)]
    payload = compute_metrics(rows, manifest_records)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "record_metrics.jsonl", payload.pop("record_metrics"))
    write_json(output_dir / "metrics_summary.json", payload)
    return payload
