"""Shared contracts only. No pipeline, simulator, backend or model imports.

This input is a new normalized view, not a copy of a Full-F payload. A source
adapter must establish visibility and provenance before constructing it.
"""
from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from typing import Any, Mapping


VERSION = "frozen-verifiability-v1"
STATUSES = frozenset({
    "VALID", "METHOD_FAILURE", "N/A", "NOT_MEASURED", "UNMAPPABLE",
    "INVALID_INTERVENTION",
})
ACTION_TARGETS = {
    "Analyse": "host", "Remove": "host", "Restore": "host",
    "DeployDecoy": "host", "BlockTrafficZone": "subnet",
    "AllowTrafficZone": "subnet", "Monitor": None, "Sleep": None,
}
# Monitor and Sleep intentionally remain distinct tokens. No simulator alias
# or observed action-effect equivalence is inferred by this contract.
INPUT_KEYS = frozenset({
    "schema_version", "sample_id", "episode_id", "agent_id", "decision_step",
    "visible", "proposed_action", "action_catalog", "action_mask",
    "projection_status", "projection_reason", "input_hash",
})
VISIBLE_KEYS = frozenset({"facts", "history"})
FACT_KEYS = frozenset({"entity", "predicate", "value", "observed_step"})
FACT_PREDICATES = frozenset({
    "host.hostname", "process.pid", "process.name", "process.username",
    "file.name", "file.path", "file.signed", "session.agent",
    "session.type", "session.username", "interface.ip", "interface.subnet",
    "observation.status", "observation.mission_phase", "communication.bits",
})


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _exact_fields(value: Any, keys: frozenset, name: str) -> None:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{name}: fields must equal {sorted(keys)}")


def _text(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: nonempty text required")


def _integer(value: Any, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name}: nonnegative integer required")


def validate_action(action: Any) -> None:
    _exact_fields(action, frozenset({"type", "target_type", "target"}), "action")
    kind = action["type"]
    if not isinstance(kind, str) or kind not in ACTION_TARGETS:
        raise ValueError("unsupported action token; do not guess an alias")
    target_type = ACTION_TARGETS[kind]
    if action["target_type"] != target_type:
        raise ValueError("action target type mismatch")
    if target_type is None:
        if action["target"] is not None:
            raise ValueError("targetless action cannot have a target")
    else:
        _text(action["target"], "action.target")


def _validate_fact(fact: Any, upper_step: int) -> None:
    _exact_fields(fact, FACT_KEYS, "visible fact")
    _text(fact["entity"], "fact.entity")
    if fact["predicate"] not in FACT_PREDICATES:
        raise ValueError("non-whitelisted fact predicate")
    _integer(fact["observed_step"], "fact.observed_step")
    if fact["observed_step"] > upper_step:
        raise ValueError("future observation in method input")
    value = fact["value"]
    if fact["predicate"] == "communication.bits":
        if not isinstance(value, list) or len(value) != 8 or any(
            type(bit) is not int or bit not in (0, 1) for bit in value
        ):
            raise ValueError("communication must be an eight-bit visible message")
    elif value is not None and type(value) not in (str, int, float, bool):
        raise ValueError("nested raw payload is forbidden in visible facts")
    if type(value) is float and not math.isfinite(value):
        raise ValueError("non-finite fact value")


def validate_input(row: Any) -> None:
    _exact_fields(row, INPUT_KEYS, "method input")
    if row["schema_version"] != VERSION:
        raise ValueError("input schema mismatch")
    for key in ("sample_id", "episode_id", "agent_id"):
        _text(row[key], key)
    _integer(row["decision_step"], "decision_step")
    if row["projection_status"] not in {"VALID", "NOT_MEASURED", "UNMAPPABLE"}:
        raise ValueError("invalid projection status")
    if row["projection_status"] != "VALID":
        _text(row["projection_reason"], "projection_reason")
    elif row["projection_reason"] is not None:
        raise ValueError("valid projection must not have a failure reason")
    visible = row["visible"]
    _exact_fields(visible, VISIBLE_KEYS, "visible")
    if not isinstance(visible["facts"], list) or not isinstance(visible["history"], list):
        raise ValueError("facts and history must be lists")
    for fact in visible["facts"]:
        _validate_fact(fact, row["decision_step"])
    previous_step = -1
    for item in visible["history"]:
        _exact_fields(item, frozenset({"step", "facts"}), "history item")
        _integer(item["step"], "history.step")
        if not previous_step < item["step"] < row["decision_step"]:
            raise ValueError("history must be strictly ordered before decision")
        if not isinstance(item["facts"], list):
            raise ValueError("history facts must be a list")
        for fact in item["facts"]:
            _validate_fact(fact, item["step"])
        previous_step = item["step"]
    if row["proposed_action"] is not None:
        validate_action(row["proposed_action"])
    catalog = row["action_catalog"]
    if not isinstance(catalog, list):
        raise ValueError("action_catalog must be an ordered list")
    for action in catalog:
        if action is not None:
            validate_action(action)
    # None preserves an original ID whose target was not captured. Duplicate
    # textual actions are also retained; legality needs a unique ID mapping.
    mask = row["action_mask"]
    if mask is not None and (
        not isinstance(mask, list) or len(mask) != len(catalog)
        or any(type(bit) is not bool for bit in mask)
    ):
        raise ValueError("mask must be null or a Boolean list aligned to catalog")
    body = {key: value for key, value in row.items() if key != "input_hash"}
    if row["input_hash"] != digest(body):
        raise ValueError("method input hash mismatch")


def freeze_input(body: Mapping[str, Any]) -> dict:
    row = deepcopy(dict(body))
    if "input_hash" in row:
        raise ValueError("freeze_input requires an unhashed input body")
    row["input_hash"] = digest(row)
    validate_input(row)
    return row


def result_envelope(row: dict, *, method_id: str, method_identity: dict,
                    status: str, reason: str | None, native_output: Any,
                    final_action: dict | None, source: dict,
                    cost: dict | None = None) -> dict:
    """Keep native output intact; unknown usage/latency/price stays null."""
    validate_input(row)
    _text(method_id, "method_id")
    if status not in STATUSES:
        raise ValueError("unregistered result status")
    if status != "VALID":
        _text(reason, "result.reason")
    elif reason is not None or native_output is None:
        raise ValueError("VALID requires native output and no failure reason")
    if final_action is not None:
        validate_action(final_action)
    identity_keys = {"source_paper", "implementation_version", "code_hash",
                     "adaptation_level", "evaluation_target"}
    if not isinstance(method_identity, dict) or set(method_identity) != identity_keys:
        raise ValueError("method identity must explicitly describe adaptation")
    for key in identity_keys:
        _text(method_identity[key], f"method_identity.{key}")
    if method_identity["adaptation_level"] not in {
        "original_reproduction", "core_mechanism_adaptation",
        "inspired_custom", "metric_diagnostic", "native_record_evaluation",
    }:
        raise ValueError("unknown adaptation level")
    # Declaring original_reproduction is not proof; adapter provenance must
    # establish that claim. This common contract does not certify a method.
    if not isinstance(source, dict) or not source:
        raise ValueError("result provenance must not be empty")
    counts = {key: None for key in (
        "logical_requests", "transport_attempts", "successful_responses",
        "policy_forwards", "input_tokens", "cached_input_tokens", "output_tokens",
        "latency_seconds", "amount", "currency",
    )}
    if cost is not None:
        if not isinstance(cost, dict) or set(cost) - set(counts):
            raise ValueError("unknown cost fields")
        counts.update(cost)
    for key, value in counts.items():
        if value is None:
            continue
        if key == "currency":
            _text(value, key)
        elif key in {"amount", "latency_seconds"}:
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {key}")
        else:
            _integer(value, key)
    if counts["amount"] is not None and counts["currency"] is None:
        raise ValueError("amount requires currency")
    cached, total = counts["cached_input_tokens"], counts["input_tokens"]
    if cached is not None and total is not None and cached > total:
        raise ValueError("cached input exceeds total input")
    output = {
        "schema_version": VERSION, "sample_id": row["sample_id"],
        "episode_id": row["episode_id"], "input_hash": row["input_hash"],
        "method_id": method_id, "method_identity": deepcopy(method_identity),
        "status": status, "reason": reason, "native_output": deepcopy(native_output),
        "final_action": deepcopy(final_action), "action_applied": False,
        "source": deepcopy(source), "cost": counts,
    }
    output["result_hash"] = digest(output)
    return output
