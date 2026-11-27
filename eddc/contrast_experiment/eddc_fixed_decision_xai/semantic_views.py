"""Evaluation-only views of recorded decisions; never a model input adapter."""
import copy
import hashlib
import json
from collections import Counter
from collections.abc import Mapping

from .semantics import normalize_decision, compare_decisions, action_semantics

RULE_VERSION = "recorded-decision-semantic-view-v2.1.1"
ASSOCIATION_FIELDS = ("record_id", "episode", "step", "agent")


def digest(value):
    return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_view(raw_y, payload, association, source, source_association):
    """Read existing fields only. Dual-report agreement is required for recovery."""
    payload = payload if isinstance(payload, Mapping) else {}
    raw_y = copy.deepcopy(raw_y)
    out = {"rule_version": RULE_VERSION, "association": copy.deepcopy(association),
           "source_association": copy.deepcopy(source_association), "source": copy.deepcopy(source),
           "raw_y_hash": digest(raw_y), "payload_hash": digest(payload),
           "status": "UNMAPPABLE", "reason": None, "decision": None, "field_sources": {}}
    errors = []
    if any(association.get(k) is None or association.get(k) != source_association.get(k) for k in ASSOCIATION_FIELDS):
        errors.append("SOURCE_ASSOCIATION_MISMATCH")
    if not isinstance(raw_y, Mapping):
        errors.append("RAW_Y_NOT_OBJECT")
        raw_y = {}
    decision = copy.deepcopy(dict(raw_y))
    reports = [payload.get(k) for k in ("explanation_report", "security_report")]
    reports = [v if isinstance(v, Mapping) else {} for v in reports]
    disposition = raw_y.get("execution_disposition")
    present = isinstance(disposition, str) and bool(disposition.strip())
    if not present:
        values = [r.get("execution_disposition") for r in reports]
        if not all(isinstance(v, str) and v.strip() for v in values):
            errors.append("DUAL_REPORT_FIELD_MISSING")
        elif values[0] != values[1]:
            errors.append("SOURCE_FIELD_CONFLICT")
        else:
            disposition = values[0]
            decision["execution_disposition"] = disposition
            out["field_sources"]["execution_disposition"] = ["/pipeline_output/explanation_report/execution_disposition", "/pipeline_output/security_report/execution_disposition"]
    else:
        out["field_sources"]["execution_disposition"] = ["/selected_y/execution_disposition"]
    for container in [payload, *reports]:
        value = container.get("execution_disposition")
        if value is not None and value != "" and value != disposition:
            errors.append("SOURCE_FIELD_CONFLICT")
        value = container.get("control_decision", container.get("decision") if container is payload else None)
        if value is not None and value != "" and value != raw_y.get("control_decision"):
            errors.append("CONTROL_DECISION_CONFLICT")
    # An actual source payload must attest control and final action; tests without
    # provenance do not enter this adapter through the legacy runner path.
    source_control = payload.get("control_decision") or payload.get("decision")
    if not source_control or not payload.get("final_action"):
        errors.append("SOURCE_DECISION_FIELDS_MISSING")
    elif action_semantics(payload["final_action"]) != action_semantics(raw_y.get("controller_action_token")):
        errors.append("ACTION_CONFLICT")
    if not present and any(r.get("control_decision") != raw_y.get("control_decision") for r in reports):
        errors.append("DUAL_REPORT_CONTROL_MISSING_OR_CONFLICT")
    out["field_sources"].update(control_decision=["/selected_y/control_decision", "/pipeline_output/decision"],
                                controller_action_token=["/selected_y/controller_action_token", "/pipeline_output/final_action"])
    # canonical is a historical serialization, not a second semantic authority.
    decision.pop("canonical", None)
    if normalize_decision(decision) is None:
        errors.append("DECISION_PARSE_FAILED")
    out["recorded_execution_disposition"] = disposition if isinstance(disposition, str) and disposition else None
    out["execution_disposition_verified"] = bool(out["recorded_execution_disposition"]) and not any(
        e in errors for e in ("SOURCE_ASSOCIATION_MISMATCH", "DUAL_REPORT_FIELD_MISSING", "SOURCE_FIELD_CONFLICT", "CONTROL_DECISION_CONFLICT", "DUAL_REPORT_CONTROL_MISSING_OR_CONFLICT"))
    out["reasons"] = sorted(set(errors))
    out["reason"] = out["reasons"][0] if errors else "RECORDED_FIELDS_VERIFIED"
    if not errors:
        out.update(status="MAPPED", decision=decision)
    out["certificate"] = {"raw_y_unchanged": True, "association_verified": "SOURCE_ASSOCIATION_MISMATCH" not in errors,
                          "evaluation_only": True, "inference_used": False}
    out["view_hash"] = digest(out)
    return out


def valid_hash(view):
    return isinstance(view, dict) and view.get("view_hash") == digest({k: v for k, v in view.items() if k != "view_hash"})


def resolved_y(raw_y, view=None):
    if view is None:
        return raw_y  # legacy API: its strict comparator still returns UNMAPPABLE
    if not valid_hash(view) or view.get("raw_y_hash") != digest(raw_y) or view.get("status") != "MAPPED":
        return None
    return view["decision"]


def compare(raw_left, raw_right, left_view=None, right_view=None):
    return compare_decisions(resolved_y(raw_left, left_view), resolved_y(raw_right, right_view))


def readiness(records):
    counts = Counter((r.get("historical_decision_view") or {}).get("status", "MISSING") for r in records)
    return {"rule_version": RULE_VERSION, "status": "READY" if records and counts.get("MAPPED") == len(records) else "DECISION_PROTOCOL_BLOCKED",
            "records": len(records), "counts": dict(counts),
            "execution_disposition_verified_records": sum(bool((r.get("historical_decision_view") or {}).get("execution_disposition_verified")) for r in records),
            "views_hash": digest([r.get("historical_decision_view") for r in records])}


def source_association(row):
    # Capture IDs carry the exact source episode/step/agent association.
    import re
    rid = str(row.get("capture_record_id", ""))
    match = re.search(r":episode=(\d+);step=(\d+);agent=([^;]+)$", rid)
    return {"record_id": rid, "episode": int(match[1]) if match else None,
            "step": int(match[2]) if match else None, "agent": match[3] if match else None}


def metric_inputs(results, records, views):
    """Ephemeral evaluation copies; raw saved y and model inputs are untouched."""
    rr, rows = copy.deepcopy(records), copy.deepcopy(results)
    for r in rr:
        if "historical_decision_view" in r:
            r["historical_y"] = resolved_y(r["historical_y"], r["historical_decision_view"])
    for row in rows:
        row["_semantic_unmappable"] = any(row.get(key) is not None and row.get(ref) and
            views.get(row[ref], {}).get("status") != "MAPPED" for key, ref in
            (("historical_y", "historical_decision_view_hash"), ("observed_y", "observed_decision_view_hash")))
        for key, ref in (("historical_y", "historical_decision_view_hash"), ("observed_y", "observed_decision_view_hash")):
            if row.get(ref):
                row[key] = resolved_y(row.get(key), views.get(row[ref], {}))
    return rows, rr


def capture_observed(raw_y, payload, association, output):
    envelope = {"association": association, "selected_y": raw_y, "pipeline_output": payload}
    data = (json.dumps(envelope, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    file_hash = hashlib.sha256(data).hexdigest()
    relative = "decision_sources/" + file_hash + ".json"
    path = output / relative
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("decision source hash collision")
    else:
        with path.open("xb") as handle:
            handle.write(data)
    return build_view(raw_y, payload, association,
                      {"file": relative, "file_sha256": file_hash, "line": 1,
                       "row_hash": digest(envelope), "pointer": "/pipeline_output"}, association)
