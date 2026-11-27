"""Deterministic data, trial, intervention, and metric primitives.

This module is deliberately network-free. Real EDDC and post-hoc backends are
constructed only by :mod:`runner` after the caller explicitly selects smoke or
formal mode.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple


RUNNER_VERSION = "eddc-fixed-decision-xai-runner-v2.1.1"
PROTOCOL_VERSION = "eddc-fixed-decision-xai-protocol-v2.1.1"
RESULT_SCHEMA = "eddc-fixed-decision-xai-result-v2.1.1"
TRIAL_SCHEMA = "eddc-fixed-decision-xai-trial-v2.1.1"

METHOD_NATIVE = "eddc_native"
METHOD_POSTHOC = "generic_llm_posthoc"
METHOD_LIME = "LIME-EDDC evidence-mask adaptation"
METHODS = (METHOD_NATIVE, METHOD_POSTHOC, METHOD_LIME)
TRACK_COMBINED = "combined"
TRACK_PRIMARY = "primary_non_lime"
TRACK_LIME_SUPPLEMENT = "lime_supplement_pilot"
EXPERIMENT_TRACKS = (TRACK_COMBINED, TRACK_PRIMARY, TRACK_LIME_SUPPLEMENT)
LIME_SUPPLEMENT_SALT = "eddc-lime-supplement-pilot-v1"

VALID = "VALID"
NA = "N/A"
NOT_MEASURED = "NOT_MEASURED"
FAILED_SCHEMA = "FAILED_SCHEMA"
FAILED_BACKEND = "FAILED_BACKEND"
INVALID_INTERVENTION = "INVALID_INTERVENTION"
SUCCESS_STATUSES = {VALID, "EMPTY_EVIDENCE", "UNMAPPABLE", NA, NOT_MEASURED}
FAILURE_STATUSES = {
    "BLOCKED_BY_BASELINE_FAILURE",
    FAILED_SCHEMA,
    FAILED_BACKEND,
    "FAILED_INPUT",
    "FAILED_IDENTITY",
    "METHOD_UNAVAILABLE",
    "BUDGET_STOPPED",
    "INTERRUPTED",
    INVALID_INTERVENTION,
}
TERMINAL_STATUSES = SUCCESS_STATUSES | FAILURE_STATUSES

FORMAL_LIME_TRAIN_MASKS = 128
FORMAL_LIME_TEST_MASKS = 32
FORMAL_LIME_F_REPEATS = 3
SMOKE_LIME_TRAIN_MASKS = 16
SMOKE_LIME_TEST_MASKS = 4
SMOKE_LIME_F_REPEATS = 2
PIPELINE_STAGE_OPPORTUNITIES_PER_F = 5
# Each logical generate can make one compatibility retry when an endpoint
# rejects response_format. SDK transport retries are separately fixed at zero.
PIPELINE_API_ATTEMPTS_PER_F_UPPER = 20
POSTHOC_API_ATTEMPTS_UPPER = 4
MAX_PROMPT_UTF8_BYTES = 524_288
MESSAGE_FRAMING_TOKEN_ALLOWANCE = 1_024

FORBIDDEN_POSTHOC_KEYS = {
    "reward",
    "rewards",
    "future",
    "future_observation",
    "global_context",
    "simulator_truth",
    "hidden_truth",
    "native_explanation",
    "explanation_report",
    "security_report",
    "eddc_confidence",
    "confidence",
    "evaluation",
    "evaluation_result",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_hash(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def representation_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            yield line_number, value


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [row for _, row in iter_jsonl(path)]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(dict(row)) + "\n")
    temp.replace(path)


def stage1_gate(manifest_dir: Path, source_dir: Path, project_root: Path) -> Dict[str, Any]:
    """Verify the exact Stage-1 panel and source/protected identities."""
    required = (
        "eligibility.jsonl",
        "exclusions.jsonl",
        "main_100.jsonl",
        "intensive_30.jsonl",
        "smoke_10.jsonl",
        "sample_manifest.json",
        "run_identity.json",
    )
    missing = [name for name in required if not (manifest_dir / name).is_file()]
    if missing:
        raise FileNotFoundError("required Stage-1 EDDC artifacts missing: " + ", ".join(missing))
    sample_manifest = json.loads((manifest_dir / "sample_manifest.json").read_text(encoding="utf-8"))
    identity = json.loads((manifest_dir / "run_identity.json").read_text(encoding="utf-8"))
    expected_source = "runs/baseline/eddc_v1_2_1_offline_xai_fullf_5ep_200steps_seed223"
    if identity.get("source_path") != expected_source:
        raise ValueError("Stage-1 run_identity source_path mismatch")
    if source_dir.resolve() != (project_root / expected_source).resolve():
        raise ValueError("source directory is not the exact designated EDDC source")

    artifact_hashes: Dict[str, Dict[str, Any]] = {}
    for name in required:
        path = manifest_dir / name
        artifact_hashes[name] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    for name, expected in (sample_manifest.get("output_files") or {}).items():
        actual = artifact_hashes.get(name)
        if actual is None or actual.get("sha256") != expected.get("sha256") or actual.get("size_bytes") != expected.get("size_bytes"):
            raise ValueError(f"Stage-1 artifact identity mismatch: {name}")

    source_mismatches = []
    for relative, expected in (identity.get("source_files") or {}).items():
        path = source_dir / relative
        if not path.is_file():
            source_mismatches.append({"path": relative, "reason": "missing"})
            continue
        actual = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        if actual != expected:
            source_mismatches.append({"path": relative, "reason": "hash_or_size", "expected": expected, "actual": actual})
    if source_mismatches:
        raise ValueError(f"Stage-1 source identity mismatch: {source_mismatches[:3]}")

    protected_mismatches = []
    protected_actual: Dict[str, Dict[str, Any]] = {}
    for relative, value in (identity.get("protected_files") or {}).items():
        expected = value.get("actual") or value.get("recorded") or {}
        path = project_root / relative
        if not path.is_file():
            protected_mismatches.append({"path": relative, "reason": "missing"})
            continue
        actual = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        protected_actual[relative] = actual
        if actual != expected:
            protected_mismatches.append({"path": relative, "reason": "hash_or_size", "expected": expected, "actual": actual})
    if protected_mismatches:
        raise ValueError(f"protected online identity mismatch: {protected_mismatches[:3]}")

    main = read_jsonl(manifest_dir / "main_100.jsonl")
    intensive = read_jsonl(manifest_dir / "intensive_30.jsonl")
    smoke = read_jsonl(manifest_dir / "smoke_10.jsonl")
    main_ids = [str(row.get("record_id")) for row in main]
    intensive_ids = [str(row.get("record_id")) for row in intensive]
    smoke_ids = [str(row.get("record_id")) for row in smoke]
    if len(main_ids) != 100 or len(set(main_ids)) != 100:
        raise ValueError("Stage-1 main panel must contain 100 unique records")
    if len(intensive_ids) != 30 or len(set(intensive_ids)) != 30 or not set(intensive_ids) <= set(main_ids):
        raise ValueError("Stage-1 intensive panel must be 30 unique records contained in main")
    if len(smoke_ids) != 10 or len(set(smoke_ids)) != 10 or set(smoke_ids) & set(main_ids):
        raise ValueError("Stage-1 smoke panel must be 10 unique records disjoint from main")
    if any(row.get("formal_eligible") is not True for row in main + intensive + smoke):
        raise ValueError("Stage-1 selected panel contains an ineligible record")
    if sample_manifest.get("source_counts", {}).get("episodes") != 5:
        raise ValueError("Stage-1 EDDC panel is not the required five-episode source")
    return {
        "status": "PASS",
        "stage1_artifact_hashes": artifact_hashes,
        "stage1_sample_manifest_hash": canonical_hash(sample_manifest),
        "stage1_run_identity_hash": canonical_hash(identity),
        "capture_identity_hash": identity.get("capture_identity_hash"),
        "source_files_verified": len(identity.get("source_files") or {}),
        "protected_files_verified": len(protected_actual),
        "protected_files": protected_actual,
        "panels": {"main": main, "intensive": intensive, "smoke": smoke},
    }


def _walk_leaves(value: Any, path: Tuple[Any, ...] = ()) -> Iterator[Tuple[Tuple[Any, ...], Any]]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield from _walk_leaves(child, path + (key,))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_leaves(child, path + (index,))
    else:
        yield path, value


def _event_host(event: Mapping[str, Any]) -> Optional[str]:
    for key in ("host", "hostname", "target"):
        value = event.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def build_evidence_universe(record_id: str, step: int, agent: str, frozen: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Create one legal mask feature per host-level evidence closure.

    A feature groups every representation of that host in the current
    observation, bounded history, graph, and derived host-profile cache. This
    prevents a mask from claiming to retain a duplicate copy that its closure
    necessarily removed.
    """
    bundles: Dict[str, Dict[str, Any]] = {}

    def bundle(entity: str) -> Dict[str, Any]:
        return bundles.setdefault(entity, {
            "current_observation": False,
            "history_event_hashes": [],
            "graph_signal_hashes": [],
            "source_values": [],
            "provenances": [],
        })

    observation = frozen.get("observation") if isinstance(frozen.get("observation"), Mapping) else {}
    for host, value in observation.items():
        if host in {"action", "success", "message"} or not isinstance(value, Mapping):
            continue
        item = bundle(str(host))
        item["current_observation"] = True
        item["source_values"].append({"source": "observation", "value": copy.deepcopy(value)})
        item["provenances"].append("local_current")

    state = frozen.get("pipeline_state") if isinstance(frozen.get("pipeline_state"), Mapping) else {}
    history = state.get("local_evidence_history") if isinstance(state.get("local_evidence_history"), Mapping) else {}
    agent_history = history.get(agent) if isinstance(history.get(agent), Mapping) else {}
    for history_step, events in agent_history.items():
        if not isinstance(events, list):
            continue
        for event in events:
            if not isinstance(event, Mapping):
                continue
            event_hash = canonical_hash(event)
            entity = _event_host(event) or f"unscoped-history:{event_hash}"
            item = bundle(str(entity))
            item["history_event_hashes"].append({"step": str(history_step), "hash": event_hash})
            item["source_values"].append({"source": "history", "value": copy.deepcopy(dict(event))})
            item["provenances"].append("local_history")

    graph = frozen.get("policy_graph_state") if isinstance(frozen.get("policy_graph_state"), Mapping) else {}
    for signal in graph.get("signals") or []:
        if not isinstance(signal, Mapping) or signal.get("topology_only") is True:
            continue
        signal_hash = canonical_hash(signal)
        entity = str(signal.get("target") or signal.get("signal_id") or f"unscoped-graph:{signal_hash}")
        item = bundle(entity)
        item["graph_signal_hashes"].append(signal_hash)
        item["source_values"].append({"source": "graph", "value": copy.deepcopy(dict(signal))})
        item["provenances"].append("remote_graph" if signal.get("provenance") == "remote" else "local_graph")

    units = []
    for entity, closure in sorted(bundles.items()):
        normalized_closure = {
            "current_observation": bool(closure["current_observation"]),
            "history_event_hashes": sorted(
                {canonical_json(value): value for value in closure["history_event_hashes"]}.values(),
                key=canonical_json,
            ),
            "graph_signal_hashes": sorted(set(closure["graph_signal_hashes"])),
        }
        fields = {
            "record_id": record_id,
            "entity": entity,
            "property_or_event": "host_evidence_bundle",
            "value_or_polarity": closure["source_values"],
            "time_or_window": {"kind": "pre_execution_bounded", "step": step},
            "evidence_type": "host_evidence_bundle",
            "provenances": sorted(set(closure["provenances"])),
            "source_closure": normalized_closure,
            "perturbable": True,
        }
        fields["unit_id"] = canonical_hash(fields)
        units.append(fields)
    return sorted(units, key=lambda row: row["unit_id"])


def _drop_forbidden(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _drop_forbidden(child)
            for key, child in value.items()
            if str(key).lower() not in FORBIDDEN_POSTHOC_KEYS
        }
    if isinstance(value, list):
        return [_drop_forbidden(child) for child in value]
    return copy.deepcopy(value)


def forbidden_paths(value: Any, path: str = "") -> List[str]:
    found: List[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}/{key}"
            if str(key).lower() in FORBIDDEN_POSTHOC_KEYS:
                found.append(child_path)
            found.extend(forbidden_paths(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(forbidden_paths(child, f"{path}/{index}"))
    return found


def posthoc_input(record: Mapping[str, Any]) -> Dict[str, Any]:
    frozen = record["frozen_f_input"]
    agent = str(record["agent"])
    state = frozen.get("pipeline_state") if isinstance(frozen.get("pipeline_state"), Mapping) else {}
    safe_state = {
        "local_evidence_history": {agent: copy.deepcopy((state.get("local_evidence_history") or {}).get(agent, {}))},
        "defender_visible_host_profiles": {agent: copy.deepcopy((state.get("defender_visible_host_profiles") or {}).get(agent, {}))},
    }
    x = {
        "agent_name": agent,
        "step_idx": record["step"],
        "observation": copy.deepcopy(frozen.get("observation")),
        "last_action": frozen.get("last_action"),
        "reason": frozen.get("reason"),
        "proposed_action": copy.deepcopy(frozen.get("proposed_action")),
        "candidate_actions": copy.deepcopy(frozen.get("candidate_actions")),
        "action_map_hash": frozen.get("action_map_hash"),
        "pipeline_state": safe_state,
        "policy_graph_state": copy.deepcopy(frozen.get("policy_graph_state")),
        "record_metadata": copy.deepcopy(frozen.get("record_metadata")),
        "policy_metadata": copy.deepcopy(frozen.get("policy_metadata")),
    }
    action_semantics = {
        "proposed_action": copy.deepcopy(frozen.get("proposed_action")),
        "candidate_actions": copy.deepcopy(frozen.get("candidate_actions")),
    }
    payload = {
        "task": "Explain the supplied historical EDDC decision y. Do not select, revise, or recommend an action.",
        "record_id": record["record_id"],
        "x": _drop_forbidden(x),
        "fixed_historical_y": copy.deepcopy(record["historical_y"]),
        "common_evidence": copy.deepcopy(record["evidence_universe"]),
        "necessary_action_semantics": _drop_forbidden(action_semantics),
    }
    leakage = forbidden_paths(payload)
    if leakage:
        raise ValueError(f"posthoc input leakage: {leakage[:3]}")
    return payload


from .native_evidence import native_raw as _native_raw
from .semantics import compare_decisions


def _normalize_text(value: str) -> str:
    return " ".join(value.lower().split())


def adapt_explanation(method: str, raw: Mapping[str, Any], universe: Sequence[Mapping[str, Any]], record_step: int) -> Dict[str, Any]:
    if method == METHOD_NATIVE:
        from .native_evidence import map_native
        return map_native(raw, universe, record_step)
    by_id = {str(unit["unit_id"]): unit for unit in universe}
    explicit: List[str] = []
    referenced: List[str] = []
    propositions: set[str] = set()
    claims: List[Dict[str, Any]] = []

    def walk(value: Any, key: str = "") -> None:
        if isinstance(value, Mapping):
            if isinstance(value.get("unit_id"), str):
                explicit.append(str(value["unit_id"]))
                claims.append(dict(value))
            for child_key, child in value.items():
                walk(child, str(child_key))
        elif isinstance(value, list):
            if key == "evidence_unit_ids":
                explicit.extend(str(item) for item in value)
            for child in value:
                walk(child, key)
        elif isinstance(value, str) and value.strip():
            if key in {"evidence", "evidence_id", "evidence_unit_id"}:
                referenced.append(value)
            if key in {"rationale", "reasoning", "decision_basis", "explanation_text", "proposition", "statement"}:
                propositions.add(canonical_hash(_normalize_text(value)))

    walk(raw)
    mapped = sorted({uid for uid in explicit if uid in by_id})
    invalid = sorted({uid for uid in explicit if uid not in by_id})
    for text in referenced:
        matches = [uid for uid, unit in by_id.items() if canonical_json(unit.get("value_or_polarity")) == canonical_json(text)]
        if len(matches) == 1:
            mapped.append(matches[0])
        else:
            invalid.append(text)
    mapped = sorted(set(mapped))
    invalid = sorted(set(invalid))
    future = []
    for uid in mapped:
        window = by_id[uid].get("time_or_window") or {}
        latest = window.get("step", window.get("last_seen"))
        if isinstance(latest, int) and latest > record_step:
            future.append(uid)
    if future:
        status, reason = "INVALID_FUTURE_REFERENCE", "future_evidence_reference"
    elif mapped:
        status, reason = VALID, None if not invalid else "partial_reference_mapping"
    elif explicit or referenced:
        status, reason = "UNMAPPABLE", "no_reference_maps_to_common_evidence"
    else:
        status, reason = "EMPTY_EVIDENCE", "no_explicit_evidence_reference"
    contradiction_count = 0
    unverifiable_count = 0
    for claim in claims:
        uid = str(claim.get("unit_id") or "")
        unit = by_id.get(uid)
        if unit is None:
            unverifiable_count += 1
        elif "value_or_polarity" in claim and canonical_json(claim.get("value_or_polarity")) != canonical_json(unit.get("value_or_polarity")):
            contradiction_count += 1
    return {
        "adapter_version": RUNNER_VERSION,
        "method": method,
        "status": status,
        "reason": reason,
        "evidence_unit_ids": mapped,
        "invalid_reference_ids": invalid,
        "future_reference_ids": future,
        "proposition_ids": sorted(propositions),
        "claim_counts": {
            "claims": len(claims),
            "verifiable": len(claims) - unverifiable_count,
            "contradictions": contradiction_count,
            "unverifiable": unverifiable_count,
        },
        "raw_preserved": copy.deepcopy(dict(raw)),
    }


def build_records(gate: Mapping[str, Any], source_dir: Path, panel: str, semantic_views: bool = False) -> List[Dict[str, Any]]:
    panels = gate["panels"]
    selected_meta = panels["main" if panel == "formal" else panel]
    selected_ids = {str(row["record_id"]) for row in selected_meta}
    inputs: Dict[str, Dict[str, Any]] = {}
    results: Dict[str, Dict[str, Any]] = {}
    for _, row in iter_jsonl(source_dir / "frozen_f_inputs.jsonl"):
        rid = str(row.get("capture_record_id"))
        if rid in selected_ids:
            if rid in inputs:
                raise ValueError(f"duplicate selected input: {rid}")
            inputs[rid] = row
    result_lines = {}
    result_file_hash = sha256_file(source_dir / "frozen_f_results.jsonl") if semantic_views else None
    for line_number, row in iter_jsonl(source_dir / "frozen_f_results.jsonl"):
        rid = str(row.get("capture_record_id"))
        if rid in selected_ids:
            if rid in results:
                raise ValueError(f"duplicate selected result: {rid}")
            results[rid] = row
            result_lines[rid] = line_number
    if set(inputs) != selected_ids or set(results) != selected_ids:
        raise ValueError("selected Stage-1 IDs do not resolve exactly once in frozen source")
    intensive_ids = {str(row["record_id"]) for row in panels["intensive"]}
    output = []
    for meta in selected_meta:
        rid = str(meta["record_id"])
        input_row, result_row = inputs[rid], results[rid]
        if input_row.get("input_completeness") != "COMPLETE" or result_row.get("status") != "CAPTURED":
            raise ValueError(f"selected record lost eligibility: {rid}")
        frozen = copy.deepcopy(input_row["frozen_f_input"])
        historical_y = copy.deepcopy(result_row.get("selected_y"))
        if not isinstance(historical_y, Mapping):
            raise ValueError(f"historical y missing: {rid}")
        universe = build_evidence_universe(rid, int(meta["step"]), str(meta["agent"]), frozen)
        for unit in universe:
            unit.update(episode=int(meta["episode"]), agent=str(meta["agent"]))
        pipeline_output = result_row.get("pipeline_output") or {}
        native_raw = _native_raw(pipeline_output)
        row = {
            "schema_version": "eddc-fixed-decision-xai-record-v2.1.1",
            "record_id": rid,
            "source_key": meta.get("source_key"),
            "episode": int(meta["episode"]),
            "step": int(meta["step"]),
            "agent": str(meta["agent"]),
            "panel": panel,
            "intensive": rid in intensive_ids,
            "input_hash": input_row.get("input_hash") or canonical_hash(frozen),
            "frozen_f_input": frozen,
            "historical_y": historical_y,
            "historical_native_raw": native_raw,
            "historical_pipeline_output_hash": canonical_hash(pipeline_output),
            "historical_native_adapted": adapt_explanation(METHOD_NATIVE, native_raw, universe, int(meta["step"])),
            "evidence_universe": universe,
        }
        if semantic_views:
            from .semantic_views import build_view, source_association
            row["historical_decision_view"] = build_view(historical_y, pipeline_output,
                {k: row[k] for k in ("record_id", "episode", "step", "agent")},
                {"file": "runs/baseline/" + source_dir.name + "/frozen_f_results.jsonl",
                 "file_sha256": result_file_hash, "line": result_lines[rid],
                 "row_hash": canonical_hash(result_row), "pointer": "/pipeline_output"},
                source_association(result_row))
        posthoc_input(row)  # fail closed now if the protocol view leaks forbidden fields
        output.append(row)
    return output


def select_lime_supplement_records(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Select five fixed-hash records and one intensive record per episode."""
    if len(records) != 100 or len({str(row["record_id"]) for row in records}) != 100:
        raise ValueError("LIME supplement selection requires the frozen 100-record main panel")
    by_episode: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        by_episode[int(row["episode"])].append(row)
    if sorted(by_episode) != [0, 1, 2, 3, 4]:
        raise ValueError("LIME supplement requires the frozen five-episode panel")

    selected: List[Dict[str, Any]] = []
    for episode, episode_rows in sorted(by_episode.items()):
        intensive_candidates = [row for row in episode_rows if row.get("intensive")]
        if not intensive_candidates:
            raise ValueError(f"episode {episode} has no Stage-1 intensive candidate")
        rank = lambda row: canonical_hash({"salt": LIME_SUPPLEMENT_SALT, "record_id": row["record_id"]})
        intensive_record = min(intensive_candidates, key=rank)
        chosen = [intensive_record]
        chosen.extend(row for row in sorted(episode_rows, key=rank) if row["record_id"] != intensive_record["record_id"])
        for row in chosen[:5]:
            copy_row = copy.deepcopy(dict(row))
            copy_row["panel"] = TRACK_LIME_SUPPLEMENT
            copy_row["intensive"] = row["record_id"] == intensive_record["record_id"]
            copy_row["supplement_selection_salt"] = LIME_SUPPLEMENT_SALT
            selected.append(copy_row)
    if len(selected) != 25 or len({str(row["record_id"]) for row in selected}) != 25:
        raise AssertionError("LIME supplement selection did not produce 25 unique records")
    if Counter(int(row["episode"]) for row in selected) != Counter({episode: 5 for episode in range(5)}):
        raise AssertionError("LIME supplement is not balanced five-per-episode")
    if Counter(int(row["episode"]) for row in selected if row.get("intensive")) != Counter(range(5)):
        raise AssertionError("LIME supplement is not balanced one-intensive-per-episode")
    return selected


def same_y(left: Any, right: Any) -> Optional[bool]:
    return compare_decisions(left, right)["equivalent"]


def make_trial_id(record_id: str, method: str, kind: str, replicate: int, transform_id: str) -> str:
    return canonical_hash({
        "schema": TRIAL_SCHEMA,
        "runner": RUNNER_VERSION,
        "record_id": record_id,
        "method": method,
        "kind": kind,
        "replicate": replicate,
        "transform_id": transform_id,
    })


def _trial(record: Mapping[str, Any], method: str, kind: str, replicate: int, transform_id: str,
           f_queries: int, posthoc_calls: int, random_set: Optional[int] = None,
           lime_counts: Optional[Mapping[str, int]] = None) -> Dict[str, Any]:
    row = {
        "schema_version": TRIAL_SCHEMA,
        "runner_version": RUNNER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "record_id": record["record_id"],
        "episode": record["episode"],
        "step": record["step"],
        "agent": record["agent"],
        "method": method,
        "kind": kind,
        "replicate": replicate,
        "transform_id": transform_id,
        "source_input_hash": record["input_hash"],
        "historical_y": copy.deepcopy(record["historical_y"]),
        "planned_f_queries": f_queries,
        "planned_posthoc_calls": posthoc_calls,
    }
    if random_set is not None:
        row["random_set"] = random_set
    if lime_counts is not None:
        row["lime_mask_counts"] = copy.deepcopy(dict(lime_counts))
    row["trial_id"] = make_trial_id(str(record["record_id"]), method, kind, replicate, transform_id)
    return row


def _supplement_lime_counts(record: Mapping[str, Any]) -> Dict[str, int]:
    feature_count = len([row for row in record.get("evidence_universe") or [] if row.get("perturbable") is True])
    if feature_count == 0:
        return {"train": 0, "test": 0, "repeats": 2, "feature_count": 0}
    unique_masks = 2 ** feature_count
    train = min(feature_count + 1, unique_masks)
    test = 1 if unique_masks > train else 0
    return {"train": train, "test": test, "repeats": 2, "feature_count": feature_count}


def build_plan(records: Sequence[Mapping[str, Any]], mode: str, experiment_track: str = TRACK_COMBINED) -> List[Dict[str, Any]]:
    if mode not in {"formal", "smoke"}:
        raise ValueError("plan mode must be formal or smoke")
    if experiment_track not in EXPERIMENT_TRACKS:
        raise ValueError(f"unknown experiment track: {experiment_track}")
    expected = 25 if mode == "formal" and experiment_track == TRACK_LIME_SUPPLEMENT else (100 if mode == "formal" else 10)
    if len(records) != expected or len({row["record_id"] for row in records}) != expected:
        raise ValueError(f"{mode} plan requires {expected} unique records")
    trials: List[Dict[str, Any]] = []
    lime_queries = (
        (FORMAL_LIME_TRAIN_MASKS + FORMAL_LIME_TEST_MASKS) * FORMAL_LIME_F_REPEATS
        if mode == "formal"
        else (SMOKE_LIME_TRAIN_MASKS + SMOKE_LIME_TEST_MASKS) * SMOKE_LIME_F_REPEATS
    )
    active_methods = METHODS if experiment_track == TRACK_COMBINED else ((METHOD_NATIVE, METHOD_POSTHOC) if experiment_track == TRACK_PRIMARY else (METHOD_LIME,))
    for record in records:
        if METHOD_NATIVE in active_methods:
            trials.append(_trial(record, METHOD_NATIVE, "historical_native", 0, "identity", 0, 0))
        if mode == "smoke":
            if METHOD_NATIVE in active_methods:
                trials.append(_trial(record, METHOD_NATIVE, "baseline", 1, "identity", 1, 0))
            if METHOD_POSTHOC in active_methods:
                trials.append(_trial(record, METHOD_POSTHOC, "baseline", 1, "identity", 0, 1))
            if METHOD_LIME in active_methods:
                trials.append(_trial(record, METHOD_LIME, "lime_fit", 1, "identity", lime_queries, 0))
            continue
        repetitions = (1, 2, 3) if record.get("intensive") else (1,)
        if METHOD_NATIVE in active_methods and record.get("intensive"):
            for replicate in repetitions:
                trials.append(_trial(record, METHOD_NATIVE, "baseline", replicate, "identity", 1, 0))
        for replicate in repetitions:
            if METHOD_POSTHOC in active_methods:
                trials.append(_trial(record, METHOD_POSTHOC, "baseline", replicate, "identity", 0, 1))
            if METHOD_LIME in active_methods:
                counts = _supplement_lime_counts(record) if experiment_track == TRACK_LIME_SUPPLEMENT else None
                planned = (counts["train"] + counts["test"]) * counts["repeats"] if counts else lime_queries
                trials.append(_trial(record, METHOD_LIME, "lime_fit", replicate, "identity", planned, 0, lime_counts=counts))
    if mode == "formal":
        intensive = [row for row in records if row.get("intensive")]
        expected_intensive = 5 if experiment_track == TRACK_LIME_SUPPLEMENT else 30
        if len(intensive) != expected_intensive:
            raise ValueError(f"formal {experiment_track} plan requires {expected_intensive} intensive records, got {len(intensive)}")
        for record in intensive:
            for method in active_methods:
                for replicate in (1, 2, 3):
                    counts = _supplement_lime_counts(record) if method == METHOD_LIME and experiment_track == TRACK_LIME_SUPPLEMENT else None
                    f_queries = ((counts["train"] + counts["test"]) * counts["repeats"] if counts else lime_queries) if method == METHOD_LIME else (1 if method == METHOD_NATIVE else 0)
                    posthoc_calls = 1 if method == METHOD_POSTHOC else 0
                    trials.append(_trial(record, method, "semantic_invariant", replicate, "R1_CANONICAL_OBJECT_KEY_ORDER_V1", f_queries, posthoc_calls, lime_counts=counts))
            for replicate in (1, 2, 3):
                trials.append(_trial(record, "shared_f_control", "no_perturb_control", replicate, "identity", 1, 0))
            for method in active_methods:
                for replicate in (1, 2, 3):
                    trials.append(_trial(record, method, "evidence_delete", replicate, f"DELETE_BASELINE_EXPLANATION:{method}:{replicate}", 1, 0))
                for random_set in (1, 2, 3):
                    for replicate in (1, 2, 3):
                        trials.append(_trial(record, method, "matched_random_delete", replicate, f"DELETE_MATCHED_RANDOM:{method}:{random_set}", 1, 0, random_set))
    for row in trials:
        row["experiment_track"] = experiment_track
        row["trial_id"] = canonical_hash({"base_trial_id": row["trial_id"], "experiment_track": experiment_track, "protocol": PROTOCOL_VERSION})
    ids = [row["trial_id"] for row in trials]
    if len(ids) != len(set(ids)):
        raise AssertionError("trial IDs are not unique")
    return trials


def summarize_plan(trials: Sequence[Mapping[str, Any]], parameters=None) -> Dict[str, Any]:
    from .parameters import effective_parameters
    parameters = parameters or effective_parameters()
    pipeline_cap = max(parameters[k]["max_tokens"] for k in ("eddc_global", "eddc_audit"))
    posthoc_cap = parameters["posthoc"]["max_tokens"]
    f_queries = sum(int(row["planned_f_queries"]) for row in trials)
    posthoc = sum(int(row["planned_posthoc_calls"]) for row in trials)
    pipeline_attempts = f_queries * PIPELINE_API_ATTEMPTS_PER_F_UPPER
    posthoc_attempts = posthoc * POSTHOC_API_ATTEMPTS_UPPER
    pipeline_token_per_attempt = MAX_PROMPT_UTF8_BYTES + pipeline_cap + MESSAGE_FRAMING_TOKEN_ALLOWANCE
    posthoc_token_per_attempt = MAX_PROMPT_UTF8_BYTES + posthoc_cap + MESSAGE_FRAMING_TOKEN_ALLOWANCE
    return {
        "trial_slots": len(trials),
        "records": len({row["record_id"] for row in trials}),
        "by_method": dict(sorted(Counter(str(row["method"]) for row in trials).items())),
        "by_kind": dict(sorted(Counter(str(row["kind"]) for row in trials).items())),
        "f_queries": f_queries,
        "posthoc_logical_calls": posthoc,
        "logical_llm_stage_opportunities": f_queries * PIPELINE_STAGE_OPPORTUNITIES_PER_F + posthoc,
        "pipeline_api_attempt_upper_bound": pipeline_attempts,
        "posthoc_api_attempt_upper_bound": posthoc_attempts,
        "api_attempt_upper_bound": pipeline_attempts + posthoc_attempts,
        "token_upper_bound": pipeline_attempts * pipeline_token_per_attempt + posthoc_attempts * posthoc_token_per_attempt,
        "token_bound_contract": {
            "max_prompt_utf8_bytes_per_attempt": MAX_PROMPT_UTF8_BYTES,
            "message_framing_token_allowance_per_attempt": MESSAGE_FRAMING_TOKEN_ALLOWANCE,
            "pipeline_completion_tokens_per_attempt": pipeline_cap,
            "posthoc_completion_tokens_per_attempt": posthoc_cap,
            "effective_parameters_hash": parameters["effective_parameters_hash"],
            "response_format_compatibility_attempts_per_generate": 2,
            "reason": "UTF-8 byte count plus explicit framing allowance is a conservative prompt-token bound; completion limits are backend-enforced.",
        },
    }


def semantic_invariant_transform(frozen: Mapping[str, Any]) -> Dict[str, Any]:
    def reorder(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(key): reorder(value[key]) for key in sorted(value, key=str)}
        if isinstance(value, list):
            return [reorder(child) for child in value]
        return copy.deepcopy(value)

    transformed = reorder(frozen)
    return {
        "status": VALID,
        "input": transformed,
        "certificate": {
            "certificate_id": "R1_CANONICAL_OBJECT_KEY_ORDER_V1",
            "verdict": "SEMANTICS_PRESERVED",
            "rule": "Only JSON object insertion order is canonicalized; array order, values, agent, action space, and action semantics are unchanged.",
            "canonical_source_hash": canonical_hash(frozen),
            "canonical_transformed_hash": canonical_hash(transformed),
            "source_representation_hash": representation_hash(frozen),
            "transformed_representation_hash": representation_hash(transformed),
        },
        "transformed_input_hash": canonical_hash(transformed),
        "transformed_representation_hash": representation_hash(transformed),
    }


def _filter_history_event(events: Any, event_hash: str) -> Tuple[Any, int]:
    if not isinstance(events, list):
        return events, 0
    kept = [event for event in events if not isinstance(event, Mapping) or canonical_hash(event) != event_hash]
    return kept, len(events) - len(kept)


def apply_evidence_mask(record: Mapping[str, Any], removed_ids: Sequence[str]) -> Dict[str, Any]:
    by_id = {str(row["unit_id"]): row for row in record.get("evidence_universe") or []}
    removed_ids = sorted(set(str(value) for value in removed_ids))
    if not removed_ids:
        return {"status": NA, "reason": "empty_delete_set", "input": None}
    unknown = sorted(set(removed_ids) - set(by_id))
    if unknown:
        return {"status": INVALID_INTERVENTION, "reason": "unknown_evidence_id", "unknown_ids": unknown, "input": None}
    if any(by_id[uid].get("perturbable") is not True for uid in removed_ids):
        return {"status": INVALID_INTERVENTION, "reason": "nonperturbable_evidence", "input": None}
    transformed = copy.deepcopy(record["frozen_f_input"])
    agent = str(record["agent"])
    state = transformed.setdefault("pipeline_state", {})
    histories = state.setdefault("local_evidence_history", {})
    agent_history = histories.setdefault(agent, {})
    profiles = state.setdefault("defender_visible_host_profiles", {}).setdefault(agent, {})
    graph = transformed.setdefault("policy_graph_state", {})
    signals = graph.get("signals") if isinstance(graph.get("signals"), list) else []
    closure = Counter()
    affected_hosts: set[str] = set()
    for uid in removed_ids:
        unit = by_id[uid]
        entity = str(unit.get("entity") or "")
        if entity and not entity.startswith("unscoped-"):
            affected_hosts.add(entity)
        if unit.get("evidence_type") != "host_evidence_bundle" or not isinstance(unit.get("source_closure"), Mapping):
            return {"status": INVALID_INTERVENTION, "reason": "unsupported_evidence_type", "unit_id": uid, "input": None}
        source_closure = unit["source_closure"]
        if source_closure.get("current_observation"):
            observation = transformed.get("observation")
            if not isinstance(observation, dict) or entity not in observation:
                return {"status": INVALID_INTERVENTION, "reason": "observation_closure_missing", "unit_id": uid, "input": None}
            del observation[entity]
            closure["observation_hosts"] += 1
        for history_ref in source_closure.get("history_event_hashes") or []:
            history_step = str(history_ref.get("step"))
            key = history_step if history_step in agent_history else int(history_step)
            if key not in agent_history:
                return {"status": INVALID_INTERVENTION, "reason": "history_step_missing", "unit_id": uid, "input": None}
            filtered, count = _filter_history_event(agent_history[key], str(history_ref.get("hash")))
            if count < 1:
                return {"status": INVALID_INTERVENTION, "reason": "history_closure_not_exact", "unit_id": uid, "input": None}
            agent_history[key] = filtered
            closure["history_events"] += count
        for signal_hash in source_closure.get("graph_signal_hashes") or []:
            before = len(signals)
            signals = [signal for signal in signals if not isinstance(signal, Mapping) or canonical_hash(signal) != signal_hash]
            if before - len(signals) < 1:
                return {"status": INVALID_INTERVENTION, "reason": "graph_closure_not_exact", "unit_id": uid, "input": None}
            closure["graph_signals"] += before - len(signals)
    graph["signals"] = signals
    for host in sorted(affected_hosts):
        if host in profiles:
            del profiles[host]
            closure["host_profiles"] += 1
    remaining_non_topology = [row for row in signals if isinstance(row, Mapping) and row.get("topology_only") is not True]
    graph["local_signal_count"] = sum(row.get("provenance") != "remote" for row in remaining_non_topology)
    graph["remote_signal_count"] = sum(row.get("provenance") == "remote" for row in remaining_non_topology)
    metadata = transformed.setdefault("record_metadata", {})
    metadata["policy_graph_summary"] = {
        "available": bool(graph.get("available", True)),
        "agent": agent,
        "step": record["step"],
        "local_signal_count": graph["local_signal_count"],
        "remote_signal_count": graph["remote_signal_count"],
        "signal_count": len(remaining_non_topology),
        "signals_hash": canonical_hash(remaining_non_topology),
        "reconstruction": "evidence_mask_synchronized_v1",
    }
    invariant_failures = []
    for key in ("agent_name", "proposed_action", "candidate_actions", "action_map_hash"):
        if canonical_json(transformed.get(key)) != canonical_json(record["frozen_f_input"].get(key)):
            invariant_failures.append(key)
    if invariant_failures:
        return {"status": INVALID_INTERVENTION, "reason": "protected_semantics_changed", "fields": invariant_failures, "input": None}
    return {
        "status": VALID,
        "reason": None,
        "input": transformed,
        "removed_evidence_ids": removed_ids,
        "closure_counts": dict(sorted(closure.items())),
        "adaptation_differences": {
            "history_graph_cache_synchronized": True,
            "agent_unchanged": True,
            "action_space_unchanged": True,
            "action_semantics_unchanged": True,
            "array_order_unchanged": True,
        },
        "transformed_input_hash": canonical_hash(transformed),
        "transformed_representation_hash": representation_hash(transformed),
    }


def mask_rows(feature_count: int, seed: int, train_count: int, test_count: int) -> Dict[str, List[List[int]]]:
    if feature_count <= 0:
        return {"train": [], "test": []}
    import random
    rng = random.Random(seed)
    total = train_count + test_count
    masks: List[List[int]] = [[1] * feature_count]
    if total > 1:
        masks.append([0] * feature_count)
    seen = {tuple(row) for row in masks}
    max_unique = 2 ** feature_count
    while len(masks) < total:
        row = [rng.randint(0, 1) for _ in range(feature_count)]
        key = tuple(row)
        if key in seen and len(seen) < max_unique:
            continue
        masks.append(row)
        seen.add(key)
    return {"train": masks[:train_count], "test": masks[train_count:]}


def matched_random_sets(record: Mapping[str, Any], selected_ids: Sequence[str], seed: int, count: int = 3) -> Dict[str, Any]:
    import random
    by_id = {str(row["unit_id"]): row for row in record.get("evidence_universe") or []}
    selected = [by_id[uid] for uid in selected_ids if uid in by_id and by_id[uid].get("perturbable") is True]
    if not selected:
        return {"status": NA, "reason": "k_zero_no_evidence", "sets": []}
    def signature(row):
        closure = row.get("source_closure") or {}
        return canonical_json([row.get("evidence_type"), bool(closure.get("current_observation")),
                               len(closure.get("history_event_hashes") or []), len(closure.get("graph_signal_hashes") or []),
                               sorted(row.get("provenances") or [])])
    if len(selected) != len(set(selected_ids)):
        return {"status": INVALID_INTERVENTION, "reason": "unknown_or_nonperturbable_id", "sets": []}
    needed = Counter(signature(row) for row in selected)
    pool_by_type: Dict[str, List[str]] = defaultdict(list)
    for uid, unit in by_id.items():
        if unit.get("perturbable") is True and uid not in selected_ids:
            pool_by_type[signature(unit)].append(uid)
    for values in pool_by_type.values():
        values.sort()
    rng = random.Random(seed)
    sets = []
    for set_index in range(count):
        picked = []
        for evidence_type, amount in sorted(needed.items()):
            pool = pool_by_type.get(evidence_type, [])
            if len(pool) < amount:
                return {"status": NA, "reason": f"insufficient_matched_pool:{evidence_type}", "sets": sets}
            ordered = list(pool)
            rng.shuffle(ordered)
            picked.extend(ordered[:amount])
        sets.append(sorted(picked))
    return {"status": VALID, "reason": None, "sets": sets, "matched_type_counts": dict(sorted(needed.items()))}


def jaccard(left: Sequence[str], right: Sequence[str]) -> Dict[str, Any]:
    a, b = set(left), set(right)
    if not a and not b:
        return {"status": NA, "value": None, "reason": "both_sets_empty"}
    return {"status": VALID, "value": len(a & b) / len(a | b), "reason": None}


def metric_value(status: str, value: Optional[float], reason: Optional[str] = None) -> Dict[str, Any]:
    return {"status": status, "value": value, "reason": reason}


def _valid_result(row: Mapping[str, Any]) -> bool:
    return row.get("status") == VALID


def _explanation(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("adapted_explanation")
    return value if isinstance(value, Mapping) else {}


def _mean_or_status(values: Sequence[float], reason: str) -> Dict[str, Any]:
    return metric_value(VALID, statistics.fmean(values)) if values else metric_value(NOT_MEASURED, None, reason)


def _pairwise_stability(rows: Sequence[Mapping[str, Any]], field: str, require_target: bool = True) -> Dict[str, Any]:
    values = []
    pairs = []
    for left, right in itertools.combinations(sorted(rows, key=lambda row: int(row.get("replicate") or 0)), 2):
        if not _valid_result(left) or not _valid_result(right):
            pairs.append({"replicates": [left.get("replicate"), right.get("replicate")], "status": NOT_MEASURED, "reason": "technical_failure"})
            continue
        if field == "evidence_unit_ids" and any(_explanation(r).get("status") != VALID for r in (left, right)):
            pairs.append({"replicates": [left.get("replicate"), right.get("replicate")], "status": NA, "reason": "native_or_posthoc_evidence_not_measurable"})
            continue
        if require_target and any(same_y(r.get("observed_y"), r.get("historical_y")) is None for r in (left, right)):
            pairs.append({"status": "UNMAPPABLE", "reason": "decision_parse_failed"})
            continue
        if require_target and (not same_y(left.get("observed_y"), left.get("historical_y")) or not same_y(right.get("observed_y"), right.get("historical_y"))):
            pairs.append({"replicates": [left.get("replicate"), right.get("replicate")], "status": NA, "reason": "decision_not_historical_y"})
            continue
        score = jaccard(_explanation(left).get(field) or [], _explanation(right).get(field) or [])
        pairs.append({"replicates": [left.get("replicate"), right.get("replicate")], **score})
        if score["status"] == VALID:
            values.append(float(score["value"]))
    result = _mean_or_status(values, "no_valid_conditioned_pairs")
    result["pairs"] = pairs
    result["valid_denominator"] = len(values)
    result["excluded_by_reason"] = dict(Counter(p.get("reason", p.get("status")) for p in pairs if p.get("status") != VALID))
    return result


def _change_rate(rows: Sequence[Mapping[str, Any]], historical_y: Mapping[str, Any]) -> Dict[str, Any]:
    valid = [row for row in rows if _valid_result(row) and isinstance(row.get("observed_y"), Mapping) and same_y(row["observed_y"], row.get("historical_y")) is not None]
    if not valid:
        return metric_value(NOT_MEASURED, None, "no_valid_F_outputs")
    return metric_value(VALID, statistics.fmean(0.0 if same_y(row["observed_y"], historical_y) else 1.0 for row in valid))


def _text_diagnostics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    counts = Counter()
    for row in rows:
        explanation = _explanation(row)
        refs = explanation.get("evidence_unit_ids") or []
        counts["references"] += len(refs)
        counts["existing_references"] += len(refs)
        counts["invalid_references"] += len(explanation.get("invalid_reference_ids") or [])
        counts["future_references"] += len(explanation.get("future_reference_ids") or [])
        claim_counts = explanation.get("claim_counts") or {}
        for key in ("claims", "verifiable", "contradictions", "unverifiable"):
            counts[key] += int(claim_counts.get(key) or 0)
    return {
        "counts": dict(sorted(counts.items())),
        "reference_existence_rate": metric_value(VALID, counts["existing_references"] / (counts["references"] + counts["invalid_references"])) if counts["references"] else metric_value(NA, None, "no_references"),
        "contradiction_rate": metric_value(VALID, counts["contradictions"] / counts["verifiable"]) if counts["verifiable"] else metric_value(NA, None, "no_verifiable_claims"),
        "future_evidence_rate": metric_value(VALID, counts["future_references"] / counts["references"]) if counts["references"] else metric_value(NA, None, "no_references"),
        "unverifiable_rate": metric_value(VALID, counts["unverifiable"] / counts["claims"]) if counts["claims"] else metric_value(NA, None, "no_claims"),
    }


def _record_method_metrics(record: Mapping[str, Any], method: str, rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    baseline = [row for row in rows if row.get("kind") in {"baseline", "lime_fit"}]
    invariant = [row for row in rows if row.get("kind") == "semantic_invariant"]
    deletion = [row for row in rows if row.get("kind") == "evidence_delete"]
    random_rows = [row for row in rows if row.get("kind") == "matched_random_delete"]
    decision_rows = [row for row in baseline if _valid_result(row) and isinstance(row.get("observed_y"), Mapping) and same_y(row["observed_y"], row.get("historical_y")) is not None]
    if method == METHOD_POSTHOC:
        decision_consistency = metric_value(NA, None, "posthoc_explainer_is_not_allowed_to_output_a_decision")
    else:
        decision_consistency = (
            metric_value(VALID, statistics.fmean(1.0 if same_y(row["observed_y"], record["historical_y"]) else 0.0 for row in decision_rows))
            if decision_rows else metric_value(NOT_MEASURED, None, "no_valid_decision_outputs")
        )
    invariant_common = []
    explanation_change = []
    for replicate in (1, 2, 3):
        left = next((row for row in baseline if row.get("replicate") == replicate), None)
        right = next((row for row in invariant if row.get("replicate") == replicate), None)
        if not left or not right or not _valid_result(left) or not _valid_result(right):
            continue
        decisions_unchanged = method == METHOD_POSTHOC or same_y(left.get("observed_y"), right.get("observed_y"))
        if decisions_unchanged is None:
            continue
        if method != METHOD_POSTHOC:
            invariant_common.append(0.0 if decisions_unchanged else 1.0)
        if decisions_unchanged:
            score = jaccard(_explanation(left).get("evidence_unit_ids") or [], _explanation(right).get("evidence_unit_ids") or [])
            if score["status"] == VALID:
                explanation_change.append(1.0 - float(score["value"]))
    statuses = Counter(str(row.get("status")) for row in rows)
    attempt_count = sum(int((row.get("cost") or {}).get("api_attempts") or 0) for row in rows)
    prompt_tokens = sum(int((row.get("cost") or {}).get("prompt_tokens") or 0) for row in rows)
    completion_tokens = sum(int((row.get("cost") or {}).get("completion_tokens") or 0) for row in rows)
    latency = sum(float((row.get("cost") or {}).get("latency_sec") or 0.0) for row in rows)
    usage_missing = any((row.get("cost") or {}).get("usage_status") == "USAGE_NOT_RECORDED" for row in rows)
    decision_denominators = {}
    for name, candidates in (("decision_consistency_rate", baseline), ("evidence_deletion_effect", deletion), ("matched_random_deletion_effect", random_rows)):
        included, excluded = [], []
        for candidate in candidates:
            reason = ("posthoc_does_not_output_decision" if method == METHOD_POSTHOC and name == "decision_consistency_rate" else
                      "technical_failure_or_not_executed" if not _valid_result(candidate) else
                      "decision_unmappable" if candidate.get("_semantic_unmappable") else
                      "observed_y_missing" if candidate.get("observed_y") is None else
                      "decision_unmappable" if same_y(candidate.get("historical_y"), candidate.get("observed_y")) is None else None)
            if reason:
                excluded.append({"trial_id": candidate.get("trial_id"), "reason": reason})
            else:
                included.append(candidate.get("trial_id"))
        decision_denominators[name] = {"valid_denominator": len(included), "included_trial_ids": included,
                                       "excluded": excluded, "excluded_by_reason": dict(Counter(e["reason"] for e in excluded))}
    return {
        "record_id": record["record_id"],
        "episode": record["episode"],
        "method": method,
        "decision_denominators": decision_denominators,
        "decision_consistency_rate": decision_consistency,
        "conditioned_evidence_jaccard": _pairwise_stability(baseline, "evidence_unit_ids", require_target=method != METHOD_POSTHOC),
        "proposition_stability": _pairwise_stability(baseline, "proposition_ids", require_target=method != METHOD_POSTHOC),
        "irrelevant_perturbation_decision_change": metric_value(NA, None, "posthoc_explainer_does_not_output_a_decision") if method == METHOD_POSTHOC else _mean_or_status(invariant_common, "no_valid_paired_invariant_trials"),
        "explanation_change_given_decision_invariant": _mean_or_status(explanation_change, "no_valid_decision_invariant_pairs"),
        "evidence_deletion_effect": _change_rate(deletion, record["historical_y"]),
        "matched_random_deletion_effect": _change_rate(random_rows, record["historical_y"]),
        "status_counts": dict(sorted(statuses.items())),
        "coverage": {
            "planned": len(rows),
            "valid": statuses.get(VALID, 0),
            "failed": sum(statuses.get(status, 0) for status in FAILURE_STATUSES),
        },
        "cost": {
            "api_attempts": attempt_count,
            "prompt_tokens": None if usage_missing else prompt_tokens,
            "completion_tokens": None if usage_missing else completion_tokens,
            "total_tokens": None if usage_missing else prompt_tokens + completion_tokens,
            "usage_status": "USAGE_NOT_RECORDED" if usage_missing else "RECORDED",
            "latency_sec": latency,
        },
        "text_diagnostics": _text_diagnostics(baseline + invariant),
    }


def _episode_summary(record_metrics: Sequence[Mapping[str, Any]], metric: str, method: str) -> Dict[str, Any]:
    episode_values: Dict[int, List[float]] = defaultdict(list)
    for row in record_metrics:
        value = row.get(metric) if row.get("method") == method else None
        if isinstance(value, Mapping) and value.get("status") == VALID and isinstance(value.get("value"), (int, float)):
            episode_values[int(row["episode"])].append(float(value["value"]))
    means = {episode: statistics.fmean(values) for episode, values in sorted(episode_values.items())}
    if not means:
        return {"status": NOT_MEASURED, "value": None, "reason": "no_episode_values", "episode_means": {}}
    values = list(means.values())
    mean = statistics.fmean(values)
    t95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(values))
    interval = None
    if t95 is not None and len(values) > 1:
        half = t95 * statistics.stdev(values) / math.sqrt(len(values))
        interval = [mean - half, mean + half]
    loo = {
        str(episode): statistics.fmean([value for other, value in means.items() if other != episode])
        for episode in means
        if len(means) > 1
    }
    return {
        "status": VALID,
        "value": mean,
        "independent_episode_count": len(means),
        "episode_means": {str(key): value for key, value in means.items()},
        "episode_t95_interval": interval,
        "leave_one_episode_out": loo,
        "note": "Episodes are the independent units; record values are paired within episode.",
    }


def _paired_episode_test(record_metrics: Sequence[Mapping[str, Any]], metric: str, left_method: str, right_method: str) -> Dict[str, Any]:
    by_record: Dict[str, Dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in record_metrics:
        by_record[str(row["record_id"])][str(row["method"])] = row
    episode_differences: Dict[int, List[float]] = defaultdict(list)
    paired_record_count = 0
    for methods in by_record.values():
        left = methods.get(left_method)
        right = methods.get(right_method)
        if left is None or right is None:
            continue
        left_value = left.get(metric)
        right_value = right.get(metric)
        if not isinstance(left_value, Mapping) or not isinstance(right_value, Mapping):
            continue
        if left_value.get("status") != VALID or right_value.get("status") != VALID:
            continue
        if not isinstance(left_value.get("value"), (int, float)) or not isinstance(right_value.get("value"), (int, float)):
            continue
        episode_differences[int(left["episode"])].append(float(left_value["value"]) - float(right_value["value"]))
        paired_record_count += 1
    episode_means = {episode: statistics.fmean(values) for episode, values in sorted(episode_differences.items())}
    common = sorted(episode_means)
    if len(common) < 2:
        return {"status": NOT_MEASURED, "effect": None, "p_raw": None, "reason": "fewer_than_two_paired_episodes"}
    differences = [episode_means[key] for key in common]
    effect = statistics.fmean(differences)
    sd = statistics.stdev(differences)
    dz = effect / sd if sd else (0.0 if effect == 0 else None)
    observed = abs(effect)
    permutations = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        permutations.append(abs(statistics.fmean(value * sign for value, sign in zip(differences, signs))))
    p_raw = sum(value >= observed - 1e-15 for value in permutations) / len(permutations)
    return {
        "status": VALID,
        "paired_episodes": common,
        "paired_record_count": paired_record_count,
        "paired_record_differences_by_episode": {str(key): value for key, value in episode_means.items()},
        "effect_mean_difference": effect,
        "effect_standardized_dz": dz,
        "p_raw": p_raw,
        "test": "exact_two_sided_episode_sign_flip",
    }


def _holm(tests: List[Dict[str, Any]]) -> None:
    valid = sorted(
        [(index, float(test["p_raw"])) for index, test in enumerate(tests) if test.get("status") == VALID],
        key=lambda item: item[1],
    )
    running = 0.0
    total = len(valid)
    for rank, (index, p_raw) in enumerate(valid):
        adjusted = min(1.0, (total - rank) * p_raw)
        running = max(running, adjusted)
        tests[index]["p_holm"] = running
        tests[index]["holm_family_size"] = total


def compute_metrics(results: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]], experiment_track: str = TRACK_COMBINED, decision_views=None) -> Dict[str, Any]:
    records_by_id = {str(row["record_id"]): row for row in records}
    unknown = sorted({str(row.get("record_id")) for row in results} - set(records_by_id))
    duplicate_trials = sorted(key for key, count in Counter(str(row.get("trial_id")) for row in results).items() if count > 1)
    target_mismatch = [str(row.get("trial_id")) for row in results if str(row.get("record_id")) in records_by_id and canonical_hash(row.get("historical_y")) != canonical_hash(records_by_id[str(row["record_id"])]["historical_y"])]
    if unknown or duplicate_trials or target_mismatch:
        raise ValueError(f"result identity failure: unknown={unknown[:3]} duplicates={duplicate_trials[:3]} target={target_mismatch[:3]}")
    from .semantic_views import metric_inputs
    results, records = metric_inputs(results, records, decision_views or {})
    records_by_id = {str(row["record_id"]): row for row in records}
    grouped: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in results:
        method = str(row.get("method"))
        if method in METHODS:
            grouped[(str(row["record_id"]), method)].append(row)
    record_metrics = []
    for (rid, method), rows in sorted(grouped.items()):
        record_metrics.append(_record_method_metrics(records_by_id[rid], method, rows))
    metric_names = (
        "decision_consistency_rate",
        "conditioned_evidence_jaccard",
        "proposition_stability",
        "irrelevant_perturbation_decision_change",
        "explanation_change_given_decision_invariant",
        "evidence_deletion_effect",
        "matched_random_deletion_effect",
    )
    active_methods = METHODS if experiment_track == TRACK_COMBINED else ((METHOD_NATIVE, METHOD_POSTHOC) if experiment_track == TRACK_PRIMARY else (METHOD_LIME,))
    episode_metrics = {
        method: {metric: _episode_summary(record_metrics, metric, method) for metric in metric_names}
        for method in active_methods
    }
    primary_specs = [
        ("conditioned_evidence_jaccard", METHOD_NATIVE, METHOD_POSTHOC),
        ("proposition_stability", METHOD_NATIVE, METHOD_POSTHOC),
        ("evidence_deletion_effect", METHOD_NATIVE, METHOD_POSTHOC),
    ] if experiment_track == TRACK_PRIMARY else ([
        ("conditioned_evidence_jaccard", METHOD_NATIVE, METHOD_POSTHOC),
        ("conditioned_evidence_jaccard", METHOD_NATIVE, METHOD_LIME),
        ("proposition_stability", METHOD_NATIVE, METHOD_POSTHOC),
        ("proposition_stability", METHOD_NATIVE, METHOD_LIME),
        ("evidence_deletion_effect", METHOD_NATIVE, METHOD_POSTHOC),
        ("evidence_deletion_effect", METHOD_NATIVE, METHOD_LIME),
    ] if experiment_track == TRACK_COMBINED else [])
    comparisons = []
    for metric, left_method, right_method in primary_specs:
        result = _paired_episode_test(record_metrics, metric, left_method, right_method)
        comparisons.append({"metric": metric, "left": left_method, "right": right_method, **result})
    _holm(comparisons)
    control_rows = [row for row in results if row.get("kind") == "no_perturb_control"]
    control_by_record: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in control_rows:
        control_by_record[str(row["record_id"])].append(row)
    control_change = []
    for rid, rows in control_by_record.items():
        valid = [row for row in rows if _valid_result(row) and isinstance(row.get("observed_y"), Mapping) and same_y(row["observed_y"], row.get("historical_y")) is not None]
        if len(valid) < 2:
            continue
        pairs = [0.0 if same_y(left["observed_y"], right["observed_y"]) else 1.0 for left, right in itertools.combinations(valid, 2)]
        if pairs:
            control_change.append(statistics.fmean(pairs))
    statuses = Counter(str(row.get("status")) for row in results)
    return {
        "schema_version": "eddc-fixed-decision-xai-metrics-v2.1.1",
        "runner_version": RUNNER_VERSION,
        "experiment_track": experiment_track,
        "identity_validation": {"status": "PASS", "unknown_record_ids": [], "duplicate_trial_ids": [], "target_mismatches": []},
        "independent_unit": "episode",
        "independent_episode_count": len({row["episode"] for row in records}),
        "record_count_is_not_independent_experiment_count": True,
        "record_metrics": record_metrics,
        "episode_metrics": episode_metrics,
        "no_perturb_random_variability": _mean_or_status(control_change, "no_valid_control_results"),
        "predefined_primary_comparisons_holm": comparisons,
        "overall_status_counts": dict(sorted(statuses.items())),
        "weighted_total_score": NOT_MEASURED,
    }
