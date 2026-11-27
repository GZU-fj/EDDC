"""Source-bound, evaluation-only recovery. No model or environment execution."""
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from . import core, semantic_views as legacy
from .semantics import action_semantics, normalize_decision

RULE_VERSION = "recorded-decision-provenance-v2.1.2"
ASSOCIATION_FIELDS = legacy.ASSOCIATION_FIELDS
digest = core.canonical_hash
valid_hash = legacy.valid_hash
compare = legacy.compare


def _assoc(row):
    return {k: row.get(k) for k in ASSOCIATION_FIELDS}


def _same_known_action(value, complete):
    """A bare type may lack endpoints, but every recorded component must agree."""
    parsed, target = action_semantics(value), action_semantics(complete)
    return bool(parsed.get("action_type") == target.get("action_type") and
                all(not parsed.get(k) or parsed[k] == target.get(k) for k in ("source", "target", "hostname")))


def build_view(raw_y, payload, association, source, source_association, proof=None):
    base = legacy.build_view(raw_y, payload, association, source, source_association)
    out = copy.deepcopy(base)
    out.pop("view_hash", None)
    out["rule_version"] = RULE_VERSION
    out["input_proof"] = copy.deepcopy(proof)
    errors = set(base["reasons"])
    checks = {}
    proof = proof or {}
    frozen = proof.get("f_input") or {}
    proposal = frozen.get("proposed_action") or {}
    full = proposal.get("normalized_action")
    reports = [payload.get(k) or {} for k in ("explanation_report", "security_report")]
    checks["input_bound"] = (proof.get("association") == association and
                             proof.get("f_input_hash") == digest(frozen))
    if not checks["input_bound"]:
        errors.add("INPUT_PROOF_MISSING_OR_MISMATCH")
    mode = proof.get("mode")
    if mode == "historical":
        checks["source_identity_verified"] = proof.get("source_identity_verified") is True
        if not checks["source_identity_verified"]:
            errors.add("SOURCE_IDENTITY_MISMATCH")
    elif mode == "observed":
        checks["trial_bound"] = bool(proof.get("trial_id"))
        if not checks["trial_bound"]:
            errors.add("TRIAL_INPUT_BINDING_MISSING")
    else:
        errors.add("PROOF_MODE_INVALID")
    # Existing fully specified outputs keep their own decision authority.
    recovery_needed = base["status"] != "MAPPED" and "DECISION_PARSE_FAILED" in errors
    recovered = False
    if recovery_needed:
        disposition = base.get("recorded_execution_disposition")
        checks["retained_original"] = all(
            r.get("control_decision") == "approve" and
            r.get("execution_disposition") == disposition and
            r.get("constraint_enforced") is False for r in reports
        ) and disposition in {"original_approved", "preserve_original"} and raw_y.get("control_decision") == "approve"
        token = {"kind": "COMMAND", "normalized_action": full}
        decision = {**copy.deepcopy(raw_y), "execution_disposition": disposition, "controller_action_token": token}
        decision.pop("canonical", None)
        checks["complete_input_action"] = normalize_decision(decision) is not None
        # The security report records original_action; explanation_report may not.
        # Missing redundant fields are not invented. Both disposition/control
        # attestations remain mandatory and all present action fields are checked.
        checks["security_original_attested"] = action_semantics(reports[1].get("original_action")) == action_semantics(full) and bool(full)
        values = [raw_y.get("controller_action_token"), payload.get("original_action"), payload.get("final_action")]
        for report in reports:
            values.extend(report[k] for k in ("original_action", "final_action") if report.get(k) is not None)
        checks["recorded_action_components_agree"] = all(_same_known_action(v, full) for v in values)
        ids = [proposal.get("action_id")]
        for key in ("policy_metadata", "record_metadata"):
            if "action_id" in (frozen.get(key) or {}): ids.append(frozen[key]["action_id"])
        checks["input_action_ids_agree"] = ids[0] is not None and len({str(v) for v in ids}) == 1
        if mode == "historical":
            trace = proof.get("execution_record") or {}
            checks["unique_trace"] = proof.get("execution_record_count") == 1
            checks["trace_association"] = all(trace.get(k) == association[k] for k in ("episode", "step", "agent"))
            checks["trace_retains_original"] = (trace.get("override_applied") is False and
                trace.get("recommended_decision") == "approve" and
                trace.get("application_reason") in {"original_approved", "preserve_original", "approve_original_after_no_valid_replacement"})
            checks["trace_action_ids_agree"] = all(str(trace.get(k)) == str(proposal.get("action_id"))
                for k in ("proposed_action_id", "applied_action", "submitted_action"))
            checks["trace_recommendation_agrees"] = _same_known_action(trace.get("recommended_action"), full)
        for key, passed in checks.items():
            if not passed: errors.add("PROVENANCE_" + key.upper())
        if all(checks.values()) and not (errors - {"DECISION_PARSE_FAILED", "ACTION_CONFLICT"}):
            errors.clear()
            out.update(status="MAPPED", decision=decision)
            out["field_sources"]["controller_action_token"] = ["input_proof:/f_input/proposed_action/normalized_action", "/pipeline_output/security_report/original_action"]
            recovered = True
    out["reasons"] = sorted(errors)
    out["reason"] = out["reasons"][0] if errors else ("PROVEN_RETAINED_ORIGINAL_ACTION" if recovered else "RECORDED_FIELDS_VERIFIED")
    if errors: out.update(status="UNMAPPABLE", decision=None)
    out["certificate"].update(action_recovered=recovered, checks=checks,
        proof_hash=digest(proof), action_id=proposal.get("action_id"),
        raw_y_unchanged=True, evaluation_only=True, inference_used=False)
    out["view_hash"] = digest(out)
    return out


def readiness(records):
    result = legacy.readiness(records)
    result["rule_version"] = RULE_VERSION
    return result


class HistoricalSources:
    """Stream source files once; retain only selected rows and trace fields."""
    def __init__(self, root, source, ids):
        self.root, self.source = Path(root).resolve(), Path(source).resolve()
        self.hashes, self.inputs, self.results, self.traces = {}, {}, {}, defaultdict(list)
        self.capture = json.loads((self.source / "capture_manifest.json").read_text(encoding="utf-8"))
        if digest(self.capture["identity"]).split(":")[-1] != self.capture.get("identity_hash"):
            raise ValueError("CAPTURE_IDENTITY_HASH_MISMATCH")
        self.hashes["capture_manifest.json"] = core.sha256_file(self.source / "capture_manifest.json")
        self.hashes["run_manifest.json"] = core.sha256_file(self.source / "run_manifest.json")
        for filename, index in (("frozen_f_inputs.jsonl", self.inputs), ("frozen_f_results.jsonl", self.results)):
            self.hashes[filename] = core.sha256_file(self.source / filename)
            for n, row in core.iter_jsonl(self.source / filename):
                rid = row.get("capture_record_id")
                if rid in ids:
                    if rid in index: raise ValueError("DUPLICATE_SOURCE_RECORD")
                    index[rid] = (n, row)
            if set(index) != set(ids): raise ValueError("MISSING_SOURCE_RECORD")
        self.hashes["action_execution_trace.jsonl"] = core.sha256_file(self.source / "action_execution_trace.jsonl")
        keys = {(r["episode"], r["step"], r["agent"]) for _, r in self.inputs.values()}
        for n, row in core.iter_jsonl(self.source / "action_execution_trace.jsonl"):
            key = (row.get("episode"), row.get("step"), row.get("agent"))
            if key in keys: self.traces[key].append((n, row))

    def descriptor(self, name, n, row, pointer):
        return {"file": (self.source / name).relative_to(self.root).as_posix(),
                "file_sha256": self.hashes[name], "line": n, "row_hash": digest(row), "pointer": pointer}

    def view(self, record):
        rid, assoc = record["record_id"], _assoc(record)
        ni, input_row = self.inputs[rid]; no, output_row = self.results[rid]
        traces = self.traces[(assoc["episode"], assoc["step"], assoc["agent"])]
        if len(traces) != 1: raise ValueError("MISSING_OR_DUPLICATE_EXECUTION_RECORD")
        nt, trace = traces[0]
        suffix = "episode={episode};step={step};agent={agent}".format(**assoc)
        identity_ok = (input_row.get("run_identity_hash") == self.capture["identity_hash"] and
            all(input_row.get(k) == assoc[k] for k in ("episode", "step", "agent")) and
            all(r.get("source_key") == suffix and r.get("capture_record_id") == rid for r in (input_row, output_row)) and
            rid.endswith(":" + suffix) and digest(input_row["frozen_f_input"]).split(":")[-1] == input_row["input_hash"] and
            input_row["input_hash"] == record["input_hash"] and input_row["frozen_f_input"] == record["frozen_f_input"] and
            output_row["selected_y"] == record["historical_y"])
        if not identity_ok: raise ValueError("SOURCE_IDENTITY_OR_INPUT_HASH_MISMATCH")
        trace_fields = ("episode", "step", "agent", "proposed_action_id", "applied_action", "submitted_action",
                        "recommended_decision", "recommended_action", "override_applied", "application_reason")
        proof = {"mode": "historical", "association": assoc, "source_identity_verified": True,
            "source_namespace": rid.rsplit(":", 1)[0], "capture_identity_hash": self.capture["identity_hash"],
            "f_input": copy.deepcopy(record["frozen_f_input"]), "f_input_hash": digest(record["frozen_f_input"]),
            "execution_record_count": len(traces), "execution_record": {k:trace.get(k) for k in trace_fields},
            "sources": [self.descriptor("frozen_f_inputs.jsonl", ni, input_row, "/frozen_f_input"),
                        self.descriptor("frozen_f_results.jsonl", no, output_row, "/pipeline_output"),
                        self.descriptor("action_execution_trace.jsonl", nt, trace, "")],
            "manifest_hashes": {name:self.hashes[name] for name in ("capture_manifest.json", "run_manifest.json")}}
        return build_view(record["historical_y"], output_row["pipeline_output"], assoc,
            self.descriptor("frozen_f_results.jsonl", no, output_row, "/pipeline_output"), legacy.source_association(output_row), proof)


def build_records(gate, source, panel, sources=None):
    rows = core.build_records(gate, source, panel, semantic_views=True)
    sources = sources or HistoricalSources(Path(source).resolve().parents[2], source, {r["record_id"] for r in rows})
    for row in rows:
        row["schema_version"] = "eddc-fixed-decision-xai-record-v2.1.2"
        row["historical_decision_view"] = sources.view(row)
    return rows


def capture_observed(raw_y, payload, association, output, f_input, trial_id):
    proof = {"mode": "observed", "association": copy.deepcopy(association), "trial_id": trial_id,
             "f_input": copy.deepcopy(f_input), "f_input_hash": digest(f_input)}
    envelope = {"association": association, "selected_y": raw_y, "pipeline_output": payload, "input_proof": proof}
    data = (core.canonical_json(envelope) + "\n").encode("utf-8")
    file_hash = hashlib.sha256(data).hexdigest()
    relative = "decision_sources/" + file_hash + ".json"
    path = output / relative
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        if path.read_bytes() != data: raise ValueError("SOURCE_HASH_COLLISION")
    else:
        with path.open("xb") as handle: handle.write(data)
    return build_view(raw_y, payload, association, {"file":relative,"file_sha256":file_hash,
        "line":1,"row_hash":digest(envelope),"pointer":"/pipeline_output"}, association, proof)
