"""Exact reversible graph aliasing, applied only to the post-hoc view."""
import copy
from .core import canonical_hash, canonical_json

RULE_VERSION = "posthoc-identical-graph-reference-v2.1"
REFERENCE = {"$ref": "#/x/policy_graph_state", "reference_rule": RULE_VERSION}


def transform(payload, record):
    before = copy.deepcopy(payload)
    after = copy.deepcopy(payload)
    x = after.get("x") or {}
    metadata = x.get("record_metadata")
    graph = x.get("policy_graph_state")
    tracker = metadata.get("policy_graph_tracker") if isinstance(metadata, dict) else None
    # Canonical bytes distinguish True/1, 1/1.0, array order, and every field.
    equal = isinstance(graph, dict) and isinstance(tracker, dict) and canonical_json(graph) == canonical_json(tracker)
    reason = "EXACT_CANONICAL_EQUALITY" if equal else ("DIFFERENT_OBJECTS" if isinstance(graph, dict) and isinstance(tracker, dict) else "MISSING_OR_NON_OBJECT")
    if equal:
        metadata["policy_graph_tracker"] = copy.deepcopy(REFERENCE)
    restored = restore(after) if equal else copy.deepcopy(after)
    if canonical_json(restored) != canonical_json(before):
        raise AssertionError("graph reference roundtrip mismatch")
    certificate = {"rule_version": RULE_VERSION, "status": "DEDUPLICATED" if equal else "UNCHANGED", "reason": reason,
                   **{k: record.get(k) for k in ("record_id", "episode", "step", "agent")},
                   "before_hash": canonical_hash(before), "after_hash": canonical_hash(after),
                   "before_utf8_bytes": len(canonical_json(before).encode("utf-8")),
                   "after_utf8_bytes": len(canonical_json(after).encode("utf-8")),
                   "graph_hash": canonical_hash(graph), "tracker_hash": canonical_hash(tracker),
                   "restored_hash": canonical_hash(restored), "information_equivalence": "EXACT_ROUNDTRIP",
                   "frozen_f_input_hash": canonical_hash(record["frozen_f_input"]),
                   "historical_y_hash": canonical_hash(record["historical_y"]),
                   "common_evidence_hash": canonical_hash(before["common_evidence"]),
                   "common_evidence_after_hash": canonical_hash(after["common_evidence"]),
                   "evidence_unit_ids": [u["unit_id"] for u in before["common_evidence"]]}
    return after, certificate


def restore(payload):
    out = copy.deepcopy(payload)
    x = out.get("x") or {}
    metadata = x.get("record_metadata")
    if isinstance(metadata, dict) and metadata.get("policy_graph_tracker") == REFERENCE:
        metadata["policy_graph_tracker"] = copy.deepcopy(x["policy_graph_state"])
    return out
