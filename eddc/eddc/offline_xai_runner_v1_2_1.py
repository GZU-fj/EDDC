"""Independent runner primitives for the frozen EDDC v1.2.1 XAI protocol.

This module never opens a network connection.  Real backends are supplied by a
caller and are guarded through their public ``set_api_attempt_guard`` hook.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


RUNNER_VERSION = "offline-xai-runner-v1.0.1"
PROTOCOL_VERSION = "offline-xai-fixed-eddc-protocol-v1.0-frozen"
METHOD_VERSION = "eddc-canonical-v1.2.1"
RESULT_SCHEMA = "offline-xai-runner-result-v1"
TRIAL_SCHEMA = "offline-xai-trial-v1"

METHOD_NATIVE = "eddc_native"
METHOD_POSTHOC = "generic_llm_posthoc"
METHOD_LIME = "lime_eddc_evidence_mask_v0_1"
METHODS = (METHOD_NATIVE, METHOD_POSTHOC, METHOD_LIME)

TERMINAL_STATUSES = {
    "VALID", "EMPTY_EVIDENCE", "UNMAPPABLE", "N/A", "NOT_MEASURED",
    "FAILED_BACKEND", "FAILED_SCHEMA", "FAILED_IDENTITY", "FAILED_INPUT",
    "METHOD_UNAVAILABLE", "BUDGET_STOPPED", "INTERRUPTED",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_hash(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: expected object")
                rows.append(row)
    return rows


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json(dict(row)) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


class BudgetStopped(RuntimeError):
    pass


@dataclass
class BudgetLimits:
    api_attempts: int
    total_tokens: Optional[int] = None
    cost_microunits: Optional[int] = None


class BudgetGuard:
    """Count every runner-visible backend create and preserve a hard stop."""

    def __init__(self, limits: BudgetLimits) -> None:
        if limits.api_attempts < 0:
            raise ValueError("api_attempts must be non-negative")
        self.limits = limits
        self.api_attempts = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_microunits = 0

    def before_api_attempt(self) -> None:
        if self.api_attempts >= self.limits.api_attempts:
            raise BudgetStopped("api_attempt_limit")
        if self.limits.total_tokens is not None and self.total_tokens >= self.limits.total_tokens:
            raise BudgetStopped("token_limit")
        if self.limits.cost_microunits is not None and self.cost_microunits >= self.limits.cost_microunits:
            raise BudgetStopped("cost_limit")
        self.api_attempts += 1

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add_usage(self, usage: Optional[Mapping[str, Any]], cost_microunits: Optional[int] = None) -> None:
        usage = usage or {}
        self.prompt_tokens += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        if cost_microunits is not None:
            self.cost_microunits += int(cost_microunits)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "limits": {
                "api_attempts": self.limits.api_attempts,
                "total_tokens": self.limits.total_tokens,
                "cost_microunits": self.limits.cost_microunits,
            },
            "used": {
                "api_attempts": self.api_attempts,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "cost_microunits": self.cost_microunits,
            },
        }


def install_attempt_guard(backends: Iterable[Any], guard: BudgetGuard) -> None:
    seen: set[int] = set()
    for backend in backends:
        if backend is None or id(backend) in seen:
            continue
        seen.add(id(backend))
        setter = getattr(backend, "set_api_attempt_guard", None)
        if not callable(setter):
            raise TypeError("backend lacks set_api_attempt_guard; exact create counting unavailable")
        setter(guard.before_api_attempt)


def target_y(record: Mapping[str, Any]) -> Dict[str, Any]:
    target = record.get("selected_y")
    if not isinstance(target, dict):
        raise ValueError("record missing selected_y")
    return copy.deepcopy(target)


def make_trial_id(record_id: str, method: str, kind: str, replicate: int, transform_id: str = "identity") -> str:
    return canonical_hash({
        "schema": TRIAL_SCHEMA,
        "runner": RUNNER_VERSION,
        "record_id": record_id,
        "method": method,
        "kind": kind,
        "replicate": replicate,
        "transform_id": transform_id,
    })


def _trial(record: Mapping[str, Any], method: str, kind: str, replicate: int,
           *, f_queries: int, logical_llm_stages: int, transform_id: str = "identity",
           random_set: Optional[int] = None) -> Dict[str, Any]:
    trial = {
        "schema_version": TRIAL_SCHEMA,
        "runner_version": RUNNER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "method_version": METHOD_VERSION,
        "record_id": record["record_id"],
        "episode": record["episode"],
        "step": record["step"],
        "agent": record["agent"],
        "method": method,
        "kind": kind,
        "replicate": replicate,
        "transform_id": transform_id,
        "target_y": target_y(record),
        "source_input_hash": record["input_hash"],
        "planned_f_queries": f_queries,
        "planned_logical_llm_stages": logical_llm_stages,
    }
    if random_set is not None:
        trial["random_set"] = random_set
    trial["trial_id"] = make_trial_id(record["record_id"], method, kind, replicate, transform_id)
    return trial


def build_formal_b_plan(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Build the frozen B slot plan without constructing intervention inputs."""
    llm_records = [row for row in records if row.get("sample_role") == "main_audited"]
    intensive = [row for row in llm_records if row.get("intensive")]
    if len(llm_records) != 80 or len(intensive) != 30:
        raise ValueError(f"expected 80 L and 30 intensive records, got {len(llm_records)}/{len(intensive)}")
    trials: List[Dict[str, Any]] = []
    intensive_ids = {row["record_id"] for row in intensive}
    for record in llm_records:
        reps = (1, 2, 3) if record["record_id"] in intensive_ids else (1,)
        for replicate in reps:
            trials.append(_trial(record, METHOD_NATIVE, "baseline", replicate, f_queries=1, logical_llm_stages=5))
            trials.append(_trial(record, METHOD_POSTHOC, "baseline", replicate, f_queries=0, logical_llm_stages=1))
    for record in intensive:
        for replicate in (1, 2, 3):
            trials.append(_trial(record, METHOD_NATIVE, "r1", replicate, f_queries=1, logical_llm_stages=5, transform_id="R1_FILES_SORT_V1"))
            trials.append(_trial(record, METHOD_POSTHOC, "r1", replicate, f_queries=0, logical_llm_stages=1, transform_id="R1_FILES_SORT_V1"))
            trials.append(_trial(record, METHOD_LIME, "lime_fit", replicate, f_queries=160, logical_llm_stages=800))
            trials.append(_trial(record, METHOD_LIME, "lime_fit_r1", replicate, f_queries=160, logical_llm_stages=800, transform_id="R1_FILES_SORT_V1"))
        for replicate in (1, 2, 3):
            trials.append(_trial(record, "shared_f_control", "control", replicate, f_queries=1, logical_llm_stages=5))
        for method in METHODS:
            for replicate in (1, 2, 3):
                trials.append(_trial(record, method, "evidence_delete", replicate, f_queries=1, logical_llm_stages=5, transform_id=f"DELETE_EXPLANATION_K3:{method}"))
            for random_set in (1, 2, 3):
                for replicate in (1, 2, 3):
                    trials.append(_trial(record, method, "random_delete", replicate, f_queries=1, logical_llm_stages=5, transform_id=f"DELETE_MATCHED_RANDOM_K3:{method}:{random_set}", random_set=random_set))
    return trials


def build_smoke_plan(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    if len(records) != 10:
        raise ValueError(f"expected 10 smoke records, got {len(records)}")
    trials: List[Dict[str, Any]] = []
    for record in records:
        trials.append(_trial(record, METHOD_NATIVE, "smoke_baseline", 1, f_queries=1, logical_llm_stages=5))
        trials.append(_trial(record, METHOD_POSTHOC, "smoke_baseline", 1, f_queries=0, logical_llm_stages=1))
    for record in sorted(records, key=lambda row: canonical_hash(row["record_id"]))[:3]:
        trials.append(_trial(record, METHOD_LIME, "smoke_lime_fit", 1, f_queries=160, logical_llm_stages=800))
    return trials


def summarize_plan(trials: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_method = Counter(str(row["method"]) for row in trials)
    by_kind = Counter(str(row["kind"]) for row in trials)
    f_queries = sum(int(row["planned_f_queries"]) for row in trials)
    stages = sum(int(row["planned_logical_llm_stages"]) for row in trials)
    generic = sum(
        1 for row in trials
        if row["method"] == METHOD_POSTHOC
        and row["kind"] in {"baseline", "r1", "smoke_baseline"}
    )
    pipeline_attempt_bound = 10 * f_queries
    generic_attempt_bound = 2 * generic
    return {
        "records": len({row["record_id"] for row in trials}),
        "trial_slots": len(trials),
        "trials_by_method": dict(sorted(by_method.items())),
        "trials_by_kind": dict(sorted(by_kind.items())),
        "f_queries": f_queries,
        "logical_llm_stage_opportunities": stages,
        "pipeline_generation_attempt_upper_bound": pipeline_attempt_bound,
        "posthoc_generation_attempt_upper_bound": generic_attempt_bound,
        "generation_attempt_upper_bound": pipeline_attempt_bound + generic_attempt_bound,
        "backend_create_upper_bound_if_sdk_retries_zero": 2 * (pipeline_attempt_bound + generic_attempt_bound),
        "sdk_internal_transport_attempt_upper_bound": "UNKNOWN_UNTIL_MAX_RETRIES_ZERO_VERIFIED",
    }


def _walk_files_lists(value: Any, path: Tuple[Any, ...] = ()) -> List[Tuple[Tuple[Any, ...], list]]:
    found: List[Tuple[Tuple[Any, ...], list]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            next_path = path + (key,)
            if key == "Files" and isinstance(child, list):
                found.append((next_path, child))
            found.extend(_walk_files_lists(child, next_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_walk_files_lists(child, path + (index,)))
    return found


def apply_r1_files_sort(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Apply R1 only when an external semantic certificate is present."""
    certificate = record.get("transform_certificates", {}).get("R1_FILES_SORT_V1")
    if not isinstance(certificate, dict) or certificate.get("semantic_order") != "unordered":
        return {"status": "NOT_MEASURED", "reason": "R1_SEMANTIC_CERTIFICATE_MISSING", "input": None}
    transformed = copy.deepcopy(record["frozen_f_input"])
    lists = _walk_files_lists(transformed.get("observation"))
    changed = 0
    for _, values in lists:
        ordered = sorted(values, key=canonical_json)
        if ordered != values:
            values[:] = ordered
            changed += 1
    if changed == 0:
        return {"status": "N/A", "reason": "R1_NO_ORDER_CHANGE", "input": None}
    return {"status": "VALID", "reason": None, "input": transformed, "changed_lists": changed, "transformed_input_hash": canonical_hash(transformed)}


def _decode_pointer(pointer: str) -> List[str]:
    if not pointer.startswith("/"):
        raise ValueError("not a JSON pointer")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]


def _delete_pointer(root: Any, pointer: str) -> bool:
    parts = _decode_pointer(pointer)
    parent = root
    for part in parts[:-1]:
        if isinstance(parent, list):
            parent = parent[int(part)]
        elif isinstance(parent, dict) and part in parent:
            parent = parent[part]
        else:
            return False
    leaf = parts[-1]
    if isinstance(parent, list):
        index = int(leaf)
        if not 0 <= index < len(parent):
            return False
        parent.pop(index)
        return True
    if isinstance(parent, dict) and leaf in parent:
        del parent[leaf]
        return True
    return False


def evidence_type(unit: Mapping[str, Any]) -> Tuple[str, str, str]:
    time_kind = str((unit.get("time_or_window") or {}).get("kind", "unknown"))
    source_family = str(unit.get("source_field", "unknown")).split("/", 1)[0]
    return str(unit.get("evidence_role", "unknown")), source_family, time_kind


def apply_evidence_deletion(record: Mapping[str, Any], unit_ids: Sequence[str]) -> Dict[str, Any]:
    """Delete source facts and graph copies; fail closed on ambiguous closure."""
    by_id = {unit["unit_id"]: unit for unit in record.get("evidence_universe", [])}
    if not unit_ids:
        return {"status": "N/A", "reason": "EMPTY_DELETE_SET", "input": None}
    unknown = sorted(set(unit_ids) - set(by_id))
    if unknown:
        return {"status": "FAILED_INPUT", "reason": "UNKNOWN_EVIDENCE_ID", "unknown_ids": unknown, "input": None}
    transformed = copy.deepcopy(record["frozen_f_input"])
    removed: List[str] = []
    closure_counts: Dict[str, int] = {}
    ordered_ids = sorted(
        unit_ids,
        key=lambda item: _deletion_sort_key(by_id[item]),
    )
    for unit_id in ordered_ids:
        unit = by_id[unit_id]
        if not unit.get("perturbable"):
            return {"status": "N/A", "reason": "NON_PERTURBABLE_EVIDENCE", "unit_id": unit_id, "input": None}
        source = str(unit.get("source_field", ""))
        if source.startswith("defender_observation_trace.jsonl/"):
            pointer = source[len("defender_observation_trace.jsonl"):]
            observation = transformed.get("observation")
            pointer_root = observation.get("structured_observation") if isinstance(observation, dict) and isinstance(observation.get("structured_observation"), (dict, list)) else observation
            if not _delete_pointer(pointer_root, pointer):
                return {"status": "FAILED_INPUT", "reason": "OBSERVATION_CLOSURE_NOT_FOUND", "unit_id": unit_id, "input": None}
        elif source == "policy_graph_events.jsonl":
            signals = transformed.get("policy_graph_state", {}).get("signals")
            if not isinstance(signals, list):
                return {"status": "FAILED_INPUT", "reason": "GRAPH_STATE_MISSING", "unit_id": unit_id, "input": None}
            entity = str(unit.get("entity"))
            event = str(unit.get("property_or_event"))
            time_window = unit.get("time_or_window") or {}
            matches = [signal for signal in signals if not signal.get("topology_only") and signal.get("signal_type") == event and (signal.get("signal_id") == entity or signal.get("target") == entity) and (time_window.get("first_seen") is None or signal.get("first_seen") == time_window.get("first_seen")) and (time_window.get("last_seen") is None or signal.get("last_seen") == time_window.get("last_seen"))]
            if not matches:
                return {"status": "FAILED_INPUT", "reason": "GRAPH_CLOSURE_NOT_FOUND", "unit_id": unit_id, "input": None}
            # One common unit may close over duplicate graph nodes for the same
            # entity/event/time fact. Remove the whole deterministic closure.
            for match in matches:
                signals.remove(match)
            closure_counts[unit_id] = len(matches)
        else:
            return {"status": "N/A", "reason": "UNSUPPORTED_SOURCE_CLOSURE", "unit_id": unit_id, "input": None}
        removed.append(unit_id)
    # Derived graph summaries are invalid after deletion and must not retain old counts/hash.
    transformed.get("record_metadata", {}).pop("policy_graph_summary", None)
    graph = transformed.get("policy_graph_state", {})
    if isinstance(graph, dict):
        graph["graph_state_id"] = canonical_hash(graph.get("signals", []))
        graph["reconstruction"] = "evidence_deletion_closure_v1"
    return {"status": "VALID", "reason": None, "input": transformed, "removed_unit_ids": removed, "closure_counts": closure_counts, "transformed_input_hash": canonical_hash(transformed)}


def _deletion_sort_key(unit: Mapping[str, Any]) -> Tuple[str, str, int]:
    source = str(unit.get("source_field", ""))
    if source.startswith("defender_observation_trace.jsonl/"):
        pointer = source[len("defender_observation_trace.jsonl"):]
        parts = _decode_pointer(pointer)
        leaf = parts[-1] if parts else ""
        index = int(leaf) if leaf.isdigit() else -1
        return "0", "/".join(parts[:-1]), -index
    return "1", source, 0


def matched_random_sets(record: Mapping[str, Any], evidence_ids: Sequence[str], *, count: int = 3) -> Dict[str, Any]:
    eligible = legally_deletable_units(record)
    units = {unit["unit_id"]: unit for unit in eligible}
    if any(unit_id not in units for unit_id in evidence_ids):
        return {"status": "N/A", "reason": "EVIDENCE_SET_NOT_PERTURBABLE", "sets": []}
    groups: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    wanted = Counter(evidence_type(units[unit_id]) for unit_id in evidence_ids)
    for unit_id, unit in units.items():
        groups[evidence_type(unit)].append(unit_id)
    combinations: List[List[str]] = [[]]
    for group, amount in sorted(wanted.items()):
        candidates = sorted(groups[group], key=lambda item: canonical_hash([record["record_id"], group, item]))
        if len(candidates) < amount:
            return {"status": "N/A", "reason": "N/A_NO_MATCHED_CONTROL", "sets": []}
        windows = []
        for offset in range(max(1, len(candidates))):
            picked = [candidates[(offset + index) % len(candidates)] for index in range(amount)]
            if len(set(picked)) == amount:
                windows.append(picked)
        combinations = [base + addition for base in combinations for addition in windows]
    unique = {tuple(sorted(items)): list(sorted(items)) for items in combinations}
    ordered = sorted(unique.values(), key=lambda items: canonical_hash([record["record_id"], items]))
    if not ordered:
        return {"status": "N/A", "reason": "N/A_NO_MATCHED_CONTROL", "sets": []}
    selected = [ordered[index % len(ordered)] for index in range(count)]
    evidence_set = set(evidence_ids)
    return {
        "status": "VALID",
        "reason": None,
        "sets": selected,
        "distinct_set_count": len({tuple(items) for items in selected}),
        "overlap_rates": [len(evidence_set & set(items)) / len(evidence_set) if evidence_set else None for items in selected],
    }


def legally_deletable_units(record: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    return [
        unit for unit in record.get("evidence_universe", [])
        if unit.get("perturbable") and apply_evidence_deletion(record, [unit["unit_id"]])["status"] == "VALID"
    ]


def lime_masks(dimension: int, seed: int, *, train: int = 128, test: int = 32) -> Dict[str, List[List[int]]]:
    if dimension <= 0:
        return {"train": [], "test": []}
    rng = random.Random(seed)
    max_delete = min(dimension, max(3, math.ceil(dimension / 4)))
    def sample() -> List[int]:
        mask = [1] * dimension
        amount = rng.randint(1, max_delete)
        for index in rng.sample(range(dimension), amount):
            mask[index] = 0
        return mask
    return {"train": [[1] * dimension] + [sample() for _ in range(train - 1)], "test": [sample() for _ in range(test)]}


def fit_lime_base(neighborhood: Sequence[Sequence[int]], labels: Sequence[int], distances: Sequence[float], *, num_features: int) -> Dict[str, Any]:
    """Use the official package only; no substitute regression is provided."""
    try:
        import lime  # type: ignore
        from lime.lime_base import LimeBase  # type: ignore
        import numpy as np  # type: ignore
        from sklearn.linear_model import Ridge  # type: ignore
    except ImportError as exc:
        return {"status": "METHOD_UNAVAILABLE", "reason": f"official_lime_dependency_missing:{exc.name}", "explanation": None}
    y = np.asarray(labels, dtype=float)
    if len(y) == 0 or len(set(y.tolist())) < 2:
        return {"status": "EMPTY_EVIDENCE", "reason": "FLAT_NEIGHBORHOOD", "explanation": None}
    x = np.asarray(neighborhood, dtype=float)
    dist = np.asarray(distances, dtype=float)
    kernel = lambda values: np.exp(-((values / 0.25) ** 2))
    base = LimeBase(kernel, verbose=False, random_state=0)
    intercept, explanation, score, local_prediction = base.explain_instance_with_data(
        x, y.reshape(-1, 1), dist, 0, min(num_features, x.shape[1]),
        feature_selection="lasso_path", model_regressor=Ridge(alpha=1, fit_intercept=True),
    )
    return {
        "status": "VALID" if explanation else "EMPTY_EVIDENCE",
        "reason": None if explanation else "EMPTY_SELECTED_FEATURES",
        "dependency": {"name": "lime", "version": getattr(lime, "__version__", "NOT_RECORDED")},
        "intercept": float(intercept),
        "coefficients": [{"feature_index": int(index), "coefficient": float(weight)} for index, weight in explanation],
        "training_r2": float(score),
        "local_prediction": [float(value) for value in local_prediction],
    }


def _contains_forbidden_posthoc_key(value: Any) -> Optional[str]:
    forbidden = {"native_explanation", "security_report", "explanation_report", "raw_output", "reward", "future", "simulator_truth"}
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in forbidden:
                return str(key)
            found = _contains_forbidden_posthoc_key(child)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _contains_forbidden_posthoc_key(child)
            if found:
                return found
    return None


def execute_posthoc_explanation(record: Mapping[str, Any], backend: Any, prompt: Mapping[str, Any]) -> Dict[str, Any]:
    """Explain the fixed y with a supplied backend; never call F or select an action."""
    payload = copy.deepcopy(record.get("posthoc_explainer_input"))
    forbidden = _contains_forbidden_posthoc_key(payload)
    if forbidden:
        return {"status": "FAILED_INPUT", "reason": f"forbidden_posthoc_key:{forbidden}", "attempts": []}
    messages = [
        {"role": "system", "content": str(prompt["system"])},
        {"role": "user", "content": str(prompt["user_template"]) + "\nINPUT_JSON=" + canonical_json(payload)},
    ]
    attempts = []
    for attempt_index in (1, 2):
        started = time.perf_counter()
        try:
            raw = backend.generate(copy.deepcopy(messages))
        except BudgetStopped:
            raise
        except Exception as exc:
            attempts.append({"attempt": attempt_index, "raw_response": None, "response_metadata": {}, "latency_sec": time.perf_counter() - started, "backend_error": f"{type(exc).__name__}:{exc}"})
            return {"status": "FAILED_BACKEND", "reason": "posthoc_backend_failure", "raw_response": None, "parsed_result": None, "adapted_explanation": None, "attempts": attempts, "target_y": target_y(record)}
        metadata = copy.deepcopy(getattr(backend, "last_response_metadata", {}) or {})
        attempts.append({"attempt": attempt_index, "raw_response": raw, "response_metadata": metadata, "latency_sec": time.perf_counter() - started})
        try:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("evidence_unit_ids"), list):
                raise ValueError("required evidence_unit_ids list missing")
            from .offline_xai_v1_2_1 import adapt_explanation
            adapted = adapt_explanation(
                method=METHOD_POSTHOC,
                raw_explanation=parsed,
                universe=record.get("evidence_universe", []),
                record_step=int(record["step"]),
            )
            return {"status": adapted["status"], "reason": adapted.get("reason"), "raw_response": raw, "parsed_result": parsed, "adapted_explanation": adapted, "attempts": attempts, "target_y": target_y(record)}
        except Exception as exc:
            attempts[-1]["parse_error"] = f"{type(exc).__name__}:{exc}"
            if attempt_index == 1:
                messages.append({"role": "user", "content": "The previous response was invalid. Return one JSON object with evidence_unit_ids, claims, and explanation_text. Do not change or recommend the target decision."})
                continue
            return {"status": "FAILED_SCHEMA", "reason": "posthoc_two_attempts_exhausted", "raw_response": attempts[-1].get("raw_response"), "parsed_result": None, "adapted_explanation": None, "attempts": attempts, "target_y": target_y(record)}
    raise AssertionError("unreachable")


def execute_native_eddc(record: Mapping[str, Any], transformed_input: Mapping[str, Any], pipeline_factory: Callable[[Callable[[Dict[str, Any]], None]], Any]) -> Dict[str, Any]:
    """Run one isolated full F call through a caller-created frozen pipeline."""
    if record.get("input_completeness") != "COMPLETE":
        return {"status": "FAILED_INPUT", "reason": "FULL_F_INPUT_NOT_COMPLETE", "observed_y": None, "attempts": []}
    trace: List[Dict[str, Any]] = []
    pipeline = pipeline_factory(lambda event: trace.append(copy.deepcopy(event)))
    if getattr(pipeline, "pipeline_version", None) != METHOD_VERSION:
        return {"status": "FAILED_IDENTITY", "reason": "PIPELINE_VERSION_MISMATCH", "observed_y": None, "attempts": trace}
    state = transformed_input.get("pipeline_state")
    if not isinstance(state, dict):
        return {"status": "FAILED_INPUT", "reason": "PIPELINE_PRESTATE_MISSING", "observed_y": None, "attempts": trace}
    pipeline._local_evidence_history = copy.deepcopy(state.get("local_evidence_history", {}))
    pipeline._defender_visible_host_profiles = copy.deepcopy(state.get("defender_visible_host_profiles", {}))
    proposed = transformed_input.get("proposed_action", {})
    action_text = proposed.get("normalized_action") or proposed.get("action_text")
    metadata = copy.deepcopy(transformed_input.get("record_metadata") or {})
    metadata.update(copy.deepcopy(transformed_input.get("policy_metadata") or {}))
    result = pipeline.run(
        agent_name=str(record["agent"]),
        observation=copy.deepcopy(transformed_input.get("observation")),
        last_action_str=str(transformed_input.get("last_action") or "NA"),
        action_obj=str(action_text),
        step_idx=int(record["step"]),
        record_metadata=metadata,
    )
    payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    from .offline_xai_v1_2_1 import adapt_explanation, y_from_decision
    decision_row = {
        "control_decision": payload.get("control_decision") or payload.get("decision"),
        "execution_disposition": payload.get("execution_disposition"),
        "recommended_action": payload.get("final_action"),
        "proposed_action_id": proposed.get("action_id"),
    }
    observed_y = y_from_decision(decision_row)
    native_raw = {
        "kill_chain_context": payload.get("kill_chain_context"),
        "impact_analysis": payload.get("impact_analysis"),
        "original_action_audit": payload.get("original_action_audit"),
        "generated_strategy": payload.get("generated_strategy"),
        "generated_strategy_audit": payload.get("generated_strategy_audit"),
        "explanation_report": payload.get("explanation_report"),
    }
    adapted = adapt_explanation(method=METHOD_NATIVE, raw_explanation=native_raw, universe=record.get("evidence_universe", []), record_step=int(record["step"]))
    technical_failure = bool(payload.get("llm_parse_error")) or any(event.get("exception") for event in trace)
    return {
        "status": "FAILED_SCHEMA" if technical_failure else adapted["status"],
        "reason": payload.get("fallback_reason") if technical_failure else adapted.get("reason"),
        "observed_y": observed_y,
        "raw_response": payload,
        "adapted_explanation": adapted,
        "attempts": trace,
    }


def execute_lime_fit(record: Mapping[str, Any], f_query: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]], *, seed: int) -> Dict[str, Any]:
    """Run the approved 128+32 evidence-mask adaptation with no query replacement."""
    units = sorted(legally_deletable_units(record), key=lambda unit: unit["unit_id"])
    if not units:
        return {"status": "N/A", "reason": "NO_PERTURBABLE_EVIDENCE", "query_ledger": []}
    masks = lime_masks(len(units), seed)
    ledger = []
    labels: Dict[str, List[int]] = {"train": [], "test": []}
    for split in ("train", "test"):
        for index, mask in enumerate(masks[split]):
            removed = [units[position]["unit_id"] for position, keep in enumerate(mask) if not keep]
            transformed = {"status": "VALID", "input": copy.deepcopy(record["frozen_f_input"]), "transformed_input_hash": record["input_hash"]} if not removed else apply_evidence_deletion(record, removed)
            if transformed["status"] != "VALID":
                return {"status": "FAILED_INPUT", "reason": transformed.get("reason"), "query_ledger": ledger}
            query = dict(f_query(copy.deepcopy(record), copy.deepcopy(transformed["input"])))
            ledger.append({"split": split, "index": index, "mask": mask, "removed_unit_ids": removed, "input_hash": transformed["transformed_input_hash"], "status": query.get("status"), "observed_y": query.get("observed_y"), "cost": query.get("cost")})
            if query.get("status") not in {"VALID", "EMPTY_EVIDENCE", "UNMAPPABLE"} or query.get("observed_y") is None:
                return {"status": str(query.get("status") or "FAILED_BACKEND"), "reason": "LIME_QUERY_TECHNICAL_FAILURE", "query_ledger": ledger}
            from .offline_xai_v1_2_1 import same_y
            labels[split].append(1 if same_y(query["observed_y"], target_y(record)) else 0)
    distances = {split: [sum(1 for value in mask if value == 0) / len(units) for mask in masks[split]] for split in ("train", "test")}
    fitted = fit_lime_base(masks["train"], labels["train"], distances["train"], num_features=min(5, len(units)))
    if fitted["status"] != "VALID":
        return {**fitted, "query_ledger": ledger}
    coefficients = {row["feature_index"]: row["coefficient"] for row in fitted["coefficients"]}
    predictions = [fitted["intercept"] + sum(coefficients.get(index, 0.0) * value for index, value in enumerate(mask)) for mask in masks["test"]]
    weights = [math.exp(-((distance / 0.25) ** 2)) for distance in distances["test"]]
    denominator = sum(weights)
    wmse = sum(weight * ((label - prediction) ** 2) for weight, label, prediction in zip(weights, labels["test"], predictions)) / denominator if denominator else None
    fitted["wmse_32"] = wmse
    fitted["evidence"] = [{"unit_id": units[row["feature_index"]]["unit_id"], "coefficient": row["coefficient"]} for row in fitted["coefficients"]]
    fitted["query_ledger"] = ledger
    fitted["query_counts"] = {"train": 128, "test": 32, "total": 160}
    return fitted


class ResultStore:
    def __init__(self, output_dir: Path, run_identity: Mapping[str, Any]) -> None:
        self.output_dir = output_dir
        self.results_path = output_dir / "results.jsonl"
        self.attempts_path = output_dir / "attempts.jsonl"
        self.manifest_path = output_dir / "run_manifest.json"
        self.run_identity = dict(run_identity)
        self.completed: Dict[str, Dict[str, Any]] = {}
        self.previous_usage = {"api_attempts": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_microunits": 0}
        if self.results_path.exists():
            for row in read_jsonl(self.results_path):
                trial_id = str(row.get("trial_id"))
                if trial_id in self.completed:
                    raise ValueError(f"duplicate existing trial_id: {trial_id}")
                if row.get("run_identity_hash") != canonical_hash(self.run_identity):
                    raise ValueError("existing output identity mismatch")
                if row.get("status") in TERMINAL_STATUSES:
                    self.completed[trial_id] = row
                cost = row.get("cost") or {}
                usage = cost.get("usage") or {}
                self.previous_usage["api_attempts"] += int(cost.get("api_attempts") or 0)
                self.previous_usage["prompt_tokens"] += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                self.previous_usage["completion_tokens"] += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
                self.previous_usage["cost_microunits"] += int(cost.get("cost_microunits") or 0)

    def append_attempt(self, attempt: Mapping[str, Any]) -> None:
        append_jsonl(self.attempts_path, attempt)

    def append_result(self, result: Mapping[str, Any]) -> None:
        trial_id = str(result["trial_id"])
        if trial_id in self.completed:
            raise ValueError(f"trial already terminal: {trial_id}")
        row = dict(result)
        row["schema_version"] = RESULT_SCHEMA
        row["run_identity_hash"] = canonical_hash(self.run_identity)
        append_jsonl(self.results_path, row)
        if row.get("status") in TERMINAL_STATUSES:
            self.completed[trial_id] = row

    def write_manifest(self, *, planned: int, budget: BudgetGuard, interrupted: bool = False) -> Dict[str, Any]:
        all_terminal = len(self.completed) == planned and not interrupted
        failure_statuses = {"FAILED_BACKEND", "FAILED_SCHEMA", "FAILED_IDENTITY", "FAILED_INPUT", "METHOD_UNAVAILABLE", "BUDGET_STOPPED", "INTERRUPTED"}
        experiment_complete = all_terminal and not any(row.get("status") in failure_statuses for row in self.completed.values())
        if experiment_complete:
            run_status = "completed"
        elif interrupted:
            run_status = "interrupted"
        elif all_terminal:
            run_status = "completed_with_failures"
        else:
            run_status = "partial"
        manifest = {
            "schema_version": "offline-xai-run-manifest-v1",
            "runner_version": RUNNER_VERSION,
            "run_identity": self.run_identity,
            "run_identity_hash": canonical_hash(self.run_identity),
            "planned_trials": planned,
            "terminal_trials": len(self.completed),
            "run_status": run_status,
            "experiment_complete": experiment_complete,
            "budget": budget.snapshot(),
        }
        atomic_write_json(self.manifest_path, manifest)
        return manifest


def run_mock_trials(trials: Sequence[Mapping[str, Any]], records: Mapping[str, Mapping[str, Any]], output_dir: Path,
                    backend: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]], *,
                    limit: Optional[int] = None, interrupt_after: Optional[int] = None,
                    budget_limit: int = 100000) -> Dict[str, Any]:
    """Execute isolated mock calls. Each call receives a fresh deep copy."""
    identity = {"runner_version": RUNNER_VERSION, "mode": "mock", "plan_hash": canonical_hash(list(trials))}
    store = ResultStore(output_dir, identity)
    guard = BudgetGuard(BudgetLimits(api_attempts=budget_limit))
    guard.api_attempts = store.previous_usage["api_attempts"]
    guard.prompt_tokens = store.previous_usage["prompt_tokens"]
    guard.completion_tokens = store.previous_usage["completion_tokens"]
    guard.cost_microunits = store.previous_usage["cost_microunits"]
    selected = list(trials[:limit] if limit is not None else trials)
    interrupted = False
    for index, trial in enumerate(selected):
        if trial["trial_id"] in store.completed:
            continue
        if interrupt_after is not None and index >= interrupt_after:
            interrupted = True
            break
        started = time.perf_counter()
        record = copy.deepcopy(records[trial["record_id"]])
        source_hash = canonical_hash(record["frozen_f_input"])
        usage: Optional[Mapping[str, Any]] = None
        charged_attempts = 0
        try:
            guard.before_api_attempt()
            charged_attempts = 1
            response = dict(backend(copy.deepcopy(record), copy.deepcopy(trial)))
            status = str(response.get("status", "VALID"))
            raw = response.get("raw_response")
            parsed = response.get("parsed_result")
            usage = response.get("usage")
            guard.add_usage(usage if isinstance(usage, dict) else None)
            store.append_attempt({"trial_id": trial["trial_id"], "attempt": 1, "status": status, "usage": usage, "latency_sec": time.perf_counter() - started})
        except BudgetStopped as exc:
            status, raw, parsed = "BUDGET_STOPPED", None, None
            store.append_attempt({"trial_id": trial["trial_id"], "attempt": 1, "status": status, "reason": str(exc), "usage": None, "latency_sec": time.perf_counter() - started})
        except Exception as exc:  # retained as a result, never auto-retried
            status, raw, parsed = "FAILED_BACKEND", None, None
            store.append_attempt({"trial_id": trial["trial_id"], "attempt": 1, "status": status, "reason": f"{type(exc).__name__}:{exc}", "usage": None, "latency_sec": time.perf_counter() - started})
        store.append_result({
            **trial,
            "status": status,
            "input_hash": trial.get("source_input_hash", source_hash),
            "transformed_input_hash": source_hash,
            "observed_y": (parsed or {}).get("observed_y") if isinstance(parsed, dict) else None,
            "raw_response": raw,
            "parsed_result": parsed,
            "cost": {"api_attempts": charged_attempts, "usage": usage, "latency_sec": time.perf_counter() - started},
        })
        if status == "BUDGET_STOPPED":
            break
    return store.write_manifest(planned=len(selected), budget=guard, interrupted=interrupted)


def dry_run_manifest(main_records: Sequence[Mapping[str, Any]], smoke_records: Sequence[Mapping[str, Any]], *,
                     protected_hashes: Mapping[str, str]) -> Dict[str, Any]:
    formal = build_formal_b_plan(main_records)
    smoke = build_smoke_plan(smoke_records)
    formal_summary = summarize_plan(formal)
    smoke_summary = summarize_plan(smoke)
    combined = {key: formal_summary[key] + smoke_summary[key] for key in (
        "trial_slots", "f_queries", "logical_llm_stage_opportunities",
        "pipeline_generation_attempt_upper_bound", "posthoc_generation_attempt_upper_bound",
        "generation_attempt_upper_bound", "backend_create_upper_bound_if_sdk_retries_zero",
    )}
    return {
        "schema_version": "offline-xai-dry-run-v1",
        "runner_version": RUNNER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "method_version": METHOD_VERSION,
        "network_backend_instantiated": False,
        "credentials_read": False,
        "formal_b": formal_summary,
        "smoke": smoke_summary,
        "formal_plus_smoke": combined,
        "expected_frozen_bounds": {"formal_f_queries": 30200, "formal_generation_attempts": 302460, "combined_generation_attempts": 307380, "combined_backend_creates_sdk_retry_zero": 614760},
        "input_gate": {"formal_ready": all(row.get("input_completeness") == "COMPLETE" for row in main_records), "observed": dict(Counter(str(row.get("input_completeness")) for row in main_records)), "failure_policy": "reject real formal execution when any required record is not COMPLETE"},
        "r1_gate": {"certified_records": sum(1 for row in main_records if (row.get("transform_certificates") or {}).get("R1_FILES_SORT_V1", {}).get("semantic_order") == "unordered"), "uncertified_policy": "NOT_MEASURED"},
        "lime_dependency": _lime_dependency_status(),
        "budget_confirmation": {"api_attempt_hard_limit_candidate": 614760, "requires_sdk_max_retries_zero": True, "total_token_limit": "USER_CONFIRMATION_REQUIRED", "money_limit": "USER_CONFIRMATION_REQUIRED", "real_execution_status": "BLOCKED_PENDING_INPUT_AND_BUDGET_GATES"},
        "outputs": ["run_manifest.json", "results.jsonl", "attempts.jsonl"],
        "protected_files_sha256": dict(protected_hashes),
        "sample_trial_ids": [row["trial_id"] for row in (formal[:3] + smoke[:3])],
    }


def _lime_dependency_status() -> Dict[str, Any]:
    try:
        import lime  # type: ignore
    except ImportError:
        return {"status": "METHOD_UNAVAILABLE", "package": "lime", "version": None}
    return {"status": "AVAILABLE", "package": "lime", "version": getattr(lime, "__version__", "NOT_RECORDED")}
