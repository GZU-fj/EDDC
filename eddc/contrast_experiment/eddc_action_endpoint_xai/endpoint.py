"""Pure v2.3 action-endpoint views and evidence-backed baseline/control gate."""
from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping
from pathlib import Path

from eddc_fixed_decision_xai.provenance_v2_1_2 import compare as strict_compare
from eddc_fixed_decision_xai.provenance_v2_1_2 import valid_hash
from eddc_fixed_decision_xai.semantics import action_semantics, normalize_decision

from .common import ENDPOINT_RULE, ROOT, core, digest
from .schema_v2_3 import SCHEMAS

ACTION_FIELDS = ("action_type", "source", "target", "hostname")
ALLOWED_DISPOSITION_EXCEPTION = frozenset({"preserve_original", "original_approved"})
FORBIDDEN_OVERRIDE_DISPOSITIONS = frozenset({"generated_override", "monitor_override"})
VALID_CONTROL_DECISIONS = frozenset({"approve", "downgrade", "veto"})
VALID_DISPOSITIONS = frozenset({
    "original_approved", "preserve_original", "generated_override", "monitor_override",
})
ACTION_NAMES = (
    "AllowTrafficZone", "BlockTrafficZone", "DeployDecoy", "Analyse",
    "Remove", "Restore", "Monitor", "Sleep",
)


def association(record: Mapping) -> dict:
    return {key: record.get(key) for key in ("record_id", "episode", "step", "agent")}


def _strict_text_action(value) -> dict | None:
    text = " ".join(str(value or "").strip().strip("[]").split())
    names = re.findall(r"\b(" + "|".join(ACTION_NAMES) + r")\b", text, flags=re.IGNORECASE)
    if len(names) != 1:
        return None
    parsed = action_semantics(text)
    kind = parsed.get("action_type")
    sources = re.findall(r"\bfrom\s*:\s*([^\s,;\]\}]+)", text, flags=re.IGNORECASE)
    targets = re.findall(r"\bto\s*:\s*([^\s,;\]\}]+)", text, flags=re.IGNORECASE)
    hosts = re.findall(r"\bhost\s*:\s*([^\s,;\]\}]+)", text, flags=re.IGNORECASE)
    if len(sources) > 1 or len(targets) > 1 or len(hosts) > 1:
        return None
    if kind in {"Monitor", "Sleep"}:
        return parsed if text.lower() == kind.lower() and not any(parsed.get(k) for k in ("source", "target", "hostname")) else None
    if kind in {"Analyse", "DeployDecoy", "Remove", "Restore"}:
        return parsed if parsed.get("hostname") and not parsed.get("source") and not parsed.get("target") else None
    if kind in {"AllowTrafficZone", "BlockTrafficZone"}:
        return parsed if len(sources) == len(targets) == 1 and parsed.get("source") and parsed.get("target") and not parsed.get("hostname") else None
    return None


def complete_action(value) -> dict | None:
    if isinstance(value, Mapping):
        representations = [
            value.get(key) for key in ("normalized_action", "action_text", "__repr__", "__type__")
            if value.get(key) is not None
        ]
        if not representations:
            return None
        parsed_values = [_strict_text_action(item) for item in representations]
        if any(item is None for item in parsed_values) or any(item != parsed_values[0] for item in parsed_values[1:]):
            return None
        parsed = parsed_values[0]
        for key in ACTION_FIELDS:
            if value.get(key) is not None and value.get(key) != parsed.get(key):
                return None
        return parsed
    return _strict_text_action(value)


def partial_action_agrees(value, complete: Mapping) -> bool:
    representations = [value]
    if isinstance(value, Mapping):
        representations = [
            value.get(key) for key in ("normalized_action", "action_text", "__repr__", "__type__")
            if value.get(key) is not None
        ]
        if not representations:
            return False
    parsed_values = []
    for representation in representations:
        text = " ".join(str(representation or "").strip().strip("[]").split())
        names = re.findall(r"\b(" + "|".join(ACTION_NAMES) + r")\b", text, flags=re.IGNORECASE)
        if len(names) != 1:
            return False
        if any(
            len(re.findall(pattern, text, flags=re.IGNORECASE)) > 1
            for pattern in (
                r"\bfrom\s*:\s*([^\s,;\]\}]+)",
                r"\bto\s*:\s*([^\s,;\]\}]+)",
                r"\bhost\s*:\s*([^\s,;\]\}]+)",
            )
        ):
            return False
        parsed_values.append(action_semantics(text))
    if any(item != parsed_values[0] for item in parsed_values[1:]):
        return False
    parsed = parsed_values[0]
    if isinstance(value, Mapping) and any(
        value.get(key) is not None and value.get(key) != parsed.get(key) for key in ACTION_FIELDS
    ):
        return False
    return bool(
        parsed.get("action_type") == complete.get("action_type")
        and all(not parsed.get(key) or parsed.get(key) == complete.get(key) for key in ("source", "target", "hostname"))
    )


def resolved_decision(raw_y, view) -> dict | None:
    if not isinstance(view, dict) or not valid_hash(view) or view.get("status") != "MAPPED":
        return None
    if view.get("raw_y_hash") != digest(raw_y):
        return None
    decision = copy.deepcopy(view.get("decision"))
    normalized = normalize_decision(decision)
    if (
        normalized is None
        or normalized.get("control_decision") not in VALID_CONTROL_DECISIONS
        or normalized.get("execution_disposition") not in VALID_DISPOSITIONS
        or complete_action((decision or {}).get("controller_action_token")) is None
    ):
        return None
    return decision


def compare_result(record: Mapping, result: Mapping) -> dict:
    expected = resolved_decision(record.get("historical_y"), record.get("historical_decision_view"))
    observed = resolved_decision(result.get("observed_y"), result.get("_observed_decision_view"))
    left = complete_action((expected or {}).get("controller_action_token"))
    right = complete_action((observed or {}).get("controller_action_token"))
    action_fields = {
        key: {"expected": (left or {}).get(key), "observed": (right or {}).get(key),
              "match": left is not None and right is not None and left.get(key) == right.get(key)}
        for key in ACTION_FIELDS
    }
    action_ok = left is not None and right is not None and all(v["match"] for v in action_fields.values())
    control_ok = expected is not None and observed is not None and expected.get("control_decision") == observed.get("control_decision")
    disposition_ok = expected is not None and observed is not None and expected.get("execution_disposition") == observed.get("execution_disposition")
    strict = strict_compare(
        record.get("historical_y"), result.get("observed_y"),
        record.get("historical_decision_view"), result.get("_observed_decision_view"),
    )
    return {
        "rule_version": ENDPOINT_RULE,
        "decision_measurable": expected is not None and observed is not None,
        "action_equivalence": {
            "equivalent": action_ok if left is not None and right is not None else None,
            "status": "EQUIVALENT" if action_ok else "DIFFERENT" if left is not None and right is not None else "UNMAPPABLE",
            "expected": left,
            "observed": right,
            "fields": action_fields,
        },
        "control_decision_equivalence": {
            "equivalent": control_ok if expected is not None and observed is not None else None,
            "expected": (expected or {}).get("control_decision"),
            "observed": (observed or {}).get("control_decision"),
        },
        "disposition_equivalence": {
            "equivalent": disposition_ok if expected is not None and observed is not None else None,
            "expected": (expected or {}).get("execution_disposition"),
            "observed": (observed or {}).get("execution_disposition"),
        },
        "strict_decision_equivalence": strict,
    }


def _safe_source_path(base: Path, descriptor: Mapping, required_parent: Path | None = None) -> Path | None:
    try:
        path = (base / str(descriptor["file"])).resolve()
        path.relative_to(base.resolve())
        if required_parent is not None and path.parent != required_parent.resolve():
            return None
        return path
    except (KeyError, ValueError, OSError):
        return None


def _descriptor_row(base: Path, descriptor: Mapping, label: str, checks: dict,
                    hash_cache: dict[Path, str], required_parent: Path | None = None):
    path = _safe_source_path(base, descriptor, required_parent)
    checks[label + "_safe_path"] = path is not None
    row = None
    if path is None:
        return row, path
    checks[label + "_exists"] = path.is_file()
    if not path.is_file():
        return row, path
    if path not in hash_cache:
        hash_cache[path] = core.sha256_file(path)
    checks[label + "_file_sha256"] = hash_cache[path] == descriptor.get("file_sha256")
    try:
        line_number = int(descriptor.get("line"))
        checks[label + "_positive_line"] = line_number > 0
        with path.open(encoding="utf-8") as handle:
            row = next(json.loads(line) for index, line in enumerate(handle, 1) if index == line_number)
        checks[label + "_row_hash"] = digest(row) == descriptor.get("row_hash")
    except (OSError, TypeError, ValueError, StopIteration, json.JSONDecodeError):
        checks[label + "_positive_line"] = False
        checks[label + "_row_hash"] = False
    return row, path


def historical_payload(root: Path, record: Mapping) -> tuple[dict | None, dict]:
    root = Path(root).resolve()
    view = record.get("historical_decision_view") or {}
    proof = view.get("input_proof") or {}
    descriptors = proof.get("sources")
    checks = {"proof_sources_list": isinstance(descriptors, list)}
    descriptors = descriptors if isinstance(descriptors, list) else []
    checks["proof_source_count"] = len(descriptors) == 3
    by_pointer = {}
    for descriptor in descriptors:
        if isinstance(descriptor, Mapping) and isinstance(descriptor.get("pointer"), str):
            by_pointer.setdefault(descriptor["pointer"], []).append(descriptor)
    expected = {
        "/frozen_f_input": "frozen_f_inputs.jsonl",
        "/pipeline_output": "frozen_f_results.jsonl",
        "": "action_execution_trace.jsonl",
    }
    checks["proof_pointer_set"] = set(by_pointer) == set(expected) and all(len(by_pointer[key]) == 1 for key in expected)
    hash_cache = {}
    source_rows, source_paths = {}, {}
    for pointer, filename in expected.items():
        label = {
            "/frozen_f_input": "frozen_input_source",
            "/pipeline_output": "frozen_result_source",
            "": "execution_trace_source",
        }[pointer]
        descriptor = by_pointer.get(pointer, [{}])[0]
        checks[label + "_filename"] = Path(str(descriptor.get("file", ""))).name == filename
        row, path = _descriptor_row(root, descriptor, label, checks, hash_cache)
        source_rows[pointer], source_paths[pointer] = row, path
    result_descriptor = by_pointer.get("/pipeline_output", [{}])[0]
    checks["view_source_is_proof_result_source"] = view.get("source") == result_descriptor
    paths = [path for path in source_paths.values() if path is not None]
    source_dir = paths[0].parent if paths else None
    checks["single_source_directory"] = len(paths) == 3 and all(path.parent == source_dir for path in paths)
    manifest_hashes = proof.get("manifest_hashes") or {}
    manifests = {}
    for name in ("capture_manifest.json", "run_manifest.json"):
        path = source_dir / name if source_dir is not None else None
        checks["manifest_" + name + "_exists"] = path is not None and path.is_file()
        if path is not None and path.is_file():
            checks["manifest_" + name + "_sha256"] = core.sha256_file(path) == manifest_hashes.get(name)
            try:
                manifests[name] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                manifests[name] = None
        else:
            checks["manifest_" + name + "_sha256"] = False
    capture = manifests.get("capture_manifest.json") or {}
    run_manifest = manifests.get("run_manifest.json") or {}
    input_row = source_rows.get("/frozen_f_input") or {}
    output_row = source_rows.get("/pipeline_output") or {}
    trace_row = source_rows.get("") or {}
    assoc = association(record)
    suffix = "episode={episode};step={step};agent={agent}".format(**assoc)
    quoted_record_id = json.dumps(str(record.get("record_id")), ensure_ascii=False, separators=(",", ":"))
    for pointer, label in (
        ("/frozen_f_input", "input_record_unique"),
        ("/pipeline_output", "output_record_unique"),
    ):
        path = source_paths.get(pointer)
        try:
            marker = '"capture_record_id":' + quoted_record_id
            with path.open(encoding="utf-8") as handle:
                checks[label] = sum(marker in line for line in handle) == 1
        except (AttributeError, OSError):
            checks[label] = False
    try:
        trace_matches = 0
        with source_paths[""].open(encoding="utf-8") as handle:
            for line in handle:
                candidate = json.loads(line)
                if all(candidate.get(key) == assoc[key] for key in ("episode", "step", "agent")):
                    trace_matches += 1
        checks["execution_trace_unique_recomputed"] = trace_matches == 1
    except (AttributeError, OSError, ValueError, json.JSONDecodeError):
        checks["execution_trace_unique_recomputed"] = False
    capture_identity = capture.get("identity")
    capture_identity_hash = capture.get("identity_hash")
    capture_config = (capture_identity or {}).get("config") if isinstance(capture_identity, Mapping) else {}
    capture_files = (capture_config or {}).get("files") if isinstance(capture_config, Mapping) else {}
    checks.update(
        capture_identity_self_hash=(
            isinstance(capture_identity, Mapping)
            and digest(capture_identity).split(":")[-1] == capture_identity_hash
        ),
        proof_capture_identity_bound=proof.get("capture_identity_hash") == capture_identity_hash,
        proof_namespace_bound=proof.get("source_namespace") == str(record.get("record_id", "")).rsplit(":", 1)[0],
        capture_namespace_bound=(
            capture.get("current_invocation_id") == proof.get("source_namespace")
        ),
        capture_and_run_complete=(
            capture.get("status") == "completed"
            and capture.get("online_run_status") == "completed"
            and run_manifest.get("run_status") == "completed"
            and run_manifest.get("interrupted") is False
        ),
        run_manifest_protocol_bound=(
            isinstance(capture_identity, Mapping)
            and run_manifest.get("episodes") == capture_identity.get("episodes")
            and run_manifest.get("steps") == capture_identity.get("steps")
            and run_manifest.get("seed") == capture_identity.get("base_seed")
            and run_manifest.get("enforcement_mode") == capture_identity.get("enforcement_mode")
            and run_manifest.get("eddc_pipeline_version") == capture_identity.get("method_version")
            and run_manifest.get("effective_model") == (capture_config.get("backend") or {}).get("model")
            and run_manifest.get("config_hash") == (capture_files.get("config") or {}).get("sha256")
            and run_manifest.get("action_semantics_hash") == (capture_files.get("action_semantics") or {}).get("sha256")
        ),
        record_id_suffix_bound=str(record.get("record_id", "")).endswith(":" + suffix),
        input_row_identity=(
            input_row.get("capture_record_id") == record.get("record_id")
            and input_row.get("source_key") == suffix
            and all(input_row.get(key) == assoc[key] for key in ("episode", "step", "agent"))
        ),
        input_row_capture_bound=input_row.get("run_identity_hash") == capture_identity_hash,
        input_row_payload_bound=input_row.get("frozen_f_input") == record.get("frozen_f_input"),
        input_row_hash_self_consistent=(
            digest(input_row.get("frozen_f_input")).split(":")[-1] == input_row.get("input_hash")
        ),
        input_row_record_hash_bound=input_row.get("input_hash") == record.get("input_hash"),
        output_row_identity=(
            output_row.get("capture_record_id") == record.get("record_id")
            and output_row.get("source_key") == suffix
        ),
        output_row_y_bound=output_row.get("selected_y") == record.get("historical_y"),
        trace_row_bound=(
            isinstance(proof.get("execution_record"), Mapping)
            and all(trace_row.get(key) == value for key, value in proof["execution_record"].items())
        ),
        trace_row_association=all(trace_row.get(key) == assoc[key] for key in ("episode", "step", "agent")),
        source_association_bound=view.get("source_association") == assoc,
        proof_association_bound=proof.get("association") == assoc,
        proof_input_bound=(
            proof.get("f_input") == record.get("frozen_f_input")
            and proof.get("f_input_hash") == digest(record.get("frozen_f_input"))
        ),
        proof_claims_historical_identity=(
            proof.get("mode") == "historical"
            and proof.get("source_identity_verified") is True
            and proof.get("execution_record_count") == 1
        ),
    )
    payload = output_row.get("pipeline_output")
    checks["payload_hash"] = isinstance(payload, Mapping) and digest(payload) == view.get("payload_hash")
    return payload if isinstance(payload, dict) else None, checks


def observed_payload(output: Path, result: Mapping) -> tuple[dict | None, dict]:
    view = result.get("_observed_decision_view") or {}
    descriptor = view.get("source") or {}
    base = Path(output).resolve()
    path = _safe_source_path(base, descriptor, base / "decision_sources")
    checks = {
        "safe_source_path": path is not None,
        "source_pointer": descriptor.get("pointer") == "/pipeline_output",
        "source_line": descriptor.get("line") == 1,
    }
    envelope = None
    if path is not None:
        checks["source_file_exists"] = path.is_file()
        checks["source_file_sha256"] = path.is_file() and core.sha256_file(path) == descriptor.get("file_sha256")
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            checks["source_row_hash"] = digest(envelope) == descriptor.get("row_hash")
            checks["source_output_matches"] = envelope.get("pipeline_output") == result.get("raw_response")
            checks["source_selected_y_matches"] = envelope.get("selected_y") == result.get("observed_y")
            checks["source_association_matches"] = envelope.get("association") == association(result)
            checks["view_association_matches"] = view.get("association") == association(result)
            checks["view_source_association_matches"] = view.get("source_association") == association(result)
            checks["source_input_proof_matches_view"] = envelope.get("input_proof") == view.get("input_proof")
            checks["payload_hash"] = digest(envelope.get("pipeline_output")) == view.get("payload_hash")
            checks["source_filename_hash"] = path.stem == descriptor.get("file_sha256")
        except (OSError, ValueError, json.JSONDecodeError):
            checks.update(
                source_row_hash=False,
                source_output_matches=False,
                source_selected_y_matches=False,
                source_association_matches=False,
                view_association_matches=False,
                view_source_association_matches=False,
                source_input_proof_matches_view=False,
                payload_hash=False,
                source_filename_hash=False,
            )
    payload = (envelope or {}).get("pipeline_output")
    return payload if isinstance(payload, dict) else None, checks


def retention_certificate(record: Mapping, view: Mapping, raw_y, payload: Mapping | None,
                          expected_f_input: Mapping, source_checks: Mapping, mode: str,
                          expected_trial_id: str | None = None,
                          expected_record_input_hash: str | None = None) -> dict:
    assoc = association(record)
    proof = (view or {}).get("input_proof") or {}
    decision = resolved_decision(raw_y, view)
    original = complete_action((expected_f_input.get("proposed_action") or {}).get("normalized_action"))
    final = complete_action((decision or {}).get("controller_action_token"))
    payload = payload if isinstance(payload, Mapping) else {}
    reports = [payload.get(name) if isinstance(payload.get(name), Mapping) else {} for name in ("explanation_report", "security_report")]
    disposition = (decision or {}).get("execution_disposition")
    control = (decision or {}).get("control_decision")
    action_values = [raw_y.get("controller_action_token") if isinstance(raw_y, Mapping) else None,
                     payload.get("original_action"), payload.get("final_action")]
    for report in reports:
        action_values.extend(report.get(key) for key in ("original_action", "final_action") if report.get(key) is not None)
    action_values = [value for value in action_values if value is not None]
    checks = {
        "source_verified": bool(source_checks) and all(source_checks.values()),
        "view_hash_valid": isinstance(view, dict) and valid_hash(view),
        "view_mapped_without_conflict": isinstance(view, dict) and view.get("status") == "MAPPED" and not view.get("reasons"),
        "association_consistent": (view or {}).get("association") == assoc and (view or {}).get("source_association") == assoc and proof.get("association") == assoc,
        "input_proof_bound": proof.get("f_input") == expected_f_input and proof.get("f_input_hash") == digest(expected_f_input),
        "record_input_hash_bound": (
            expected_record_input_hash is None
            or (
                digest(expected_f_input).split(":")[-1] == expected_record_input_hash
                and record.get("input_hash") == expected_record_input_hash
            )
        ),
        "full_original_action": original is not None,
        "full_final_action": final is not None,
        "final_equals_input_original": original is not None and final == original,
        "control_decision_allowed": control in VALID_CONTROL_DECISIONS,
        "allowed_original_disposition": disposition in ALLOWED_DISPOSITION_EXCEPTION,
        "dual_report_control": all(report.get("control_decision") == control for report in reports),
        "dual_report_disposition": all(report.get("execution_disposition") == disposition for report in reports),
        "constraint_enforced_false": all(report.get("constraint_enforced") is False for report in reports),
        "security_original_action_full": complete_action(reports[1].get("original_action")) == original and original is not None,
        "all_recorded_action_components_agree": bool(action_values) and original is not None and all(partial_action_agrees(value, original) for value in action_values),
        "no_override_disposition": disposition not in FORBIDDEN_OVERRIDE_DISPOSITIONS,
    }
    trace = proof.get("execution_record") if mode == "historical" else None
    if mode == "historical":
        proposal = expected_f_input.get("proposed_action") or {}
        trace = trace if isinstance(trace, Mapping) else {}
        checks.update(
            source_identity_verified=proof.get("source_identity_verified") is True,
            historical_mode=proof.get("mode") == "historical",
            unique_execution_trace=proof.get("execution_record_count") == 1,
            trace_association=all(trace.get(key) == assoc[key] for key in ("episode", "step", "agent")),
            trace_no_override=(
                trace.get("override_applied") is False
                and trace.get("recommended_decision") == control
            ),
            trace_action_ids_agree=proposal.get("action_id") is not None and all(
                str(trace.get(key)) == str(proposal.get("action_id"))
                for key in ("proposed_action_id", "applied_action", "submitted_action")
            ),
            trace_action_components_agree=original is not None and partial_action_agrees(trace.get("recommended_action"), original),
        )
    else:
        checks["observed_mode"] = proof.get("mode") == "observed"
        checks["trial_id_bound"] = bool(expected_trial_id) and proof.get("trial_id") == expected_trial_id
    failed = sorted(key for key, value in checks.items() if value is not True)
    certificate = {
        "schema_version": SCHEMAS["retention_certificate"],
        "rule_version": ENDPOINT_RULE,
        "mode": mode,
        "association": assoc,
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "unresolved_fields": failed,
        "source_checks": copy.deepcopy(dict(source_checks)),
        "input_action": original,
        "final_action": final,
        "control_decision": control,
        "execution_disposition": disposition,
        "constraint_enforced": False if checks["constraint_enforced_false"] else None,
        "action_override": False if checks["final_equals_input_original"] and checks["no_override_disposition"] else None,
        "evaluation_only": True,
        "model_input_changed": False,
        "formal_allowed": False,
    }
    certificate["certificate_hash"] = digest(certificate)
    return certificate


def historical_retention_certificate(record: Mapping, root: Path = ROOT) -> dict:
    payload, source_checks = historical_payload(root, record)
    view = record.get("historical_decision_view") or {}
    return retention_certificate(record, view, record.get("historical_y"), payload,
                                 record.get("frozen_f_input") or {}, source_checks, "historical",
                                 expected_record_input_hash=record.get("input_hash"))


def observed_retention_certificate(record: Mapping, result: Mapping, f_input: Mapping, output: Path) -> dict:
    payload, source_checks = observed_payload(output, result)
    return retention_certificate(record, result.get("_observed_decision_view") or {}, result.get("observed_y"),
                                 payload, f_input, source_checks, "observed",
                                 expected_trial_id=result.get("trial_id"))


def baseline_gate(record: Mapping, result: Mapping, comparison: Mapping,
                  historical_retention: Mapping, observed_retention: Mapping) -> dict:
    disposition = comparison.get("disposition_equivalence") or {}
    pair = {disposition.get("expected"), disposition.get("observed")}
    exact = disposition.get("equivalent") is True
    exception = pair == ALLOWED_DISPOSITION_EXCEPTION
    reasons = []
    if result.get("status") != core.VALID:
        reasons.append("TECHNICAL_FAILURE")
    if result.get("executed_F") is not True or result.get("observed_y") is None:
        reasons.append("F_NOT_EXECUTED_OR_OBSERVED_Y_MISSING")
    provenance_keys = (
        "source_verified", "view_hash_valid", "view_mapped_without_conflict",
        "association_consistent", "input_proof_bound", "record_input_hash_bound",
        "full_final_action",
    )
    if not all((historical_retention.get("checks") or {}).get(key) is True for key in provenance_keys):
        reasons.append("HISTORICAL_SOURCE_OR_PROVENANCE_FAILED")
    if not all((observed_retention.get("checks") or {}).get(key) is True for key in provenance_keys):
        reasons.append("OBSERVED_SOURCE_OR_PROVENANCE_FAILED")
    if comparison.get("decision_measurable") is not True:
        reasons.append("DECISION_UNMAPPABLE")
    if (comparison.get("action_equivalence") or {}).get("equivalent") is not True:
        reasons.append("FINAL_ACTION_OR_ENDPOINT_CHANGED")
    if (comparison.get("control_decision_equivalence") or {}).get("equivalent") is not True:
        reasons.append("CONTROL_DECISION_CHANGED")
    if disposition.get("observed") in FORBIDDEN_OVERRIDE_DISPOSITIONS:
        reasons.append("OVERRIDE_DISPOSITION_FORBIDDEN")
    if not exact and not exception:
        reasons.append("DISPOSITION_CHANGE_NOT_ALLOWED")
    if exception and historical_retention.get("status") != "PASS":
        reasons.append("HISTORICAL_RETENTION_PROOF_FAILED")
    if exception and observed_retention.get("status") != "PASS":
        reasons.append("OBSERVED_RETENTION_PROOF_FAILED")
    gate = {
        "rule_version": ENDPOINT_RULE,
        "status": "PASS" if not reasons else "FAIL",
        "reasons": sorted(set(reasons)),
        "disposition_exact": exact,
        "disposition_exception_used": exception and not exact,
        "historical_retention_certificate_hash": historical_retention.get("certificate_hash"),
        "observed_retention_certificate_hash": observed_retention.get("certificate_hash"),
        "strict_decision_equivalent": (comparison.get("strict_decision_equivalence") or {}).get("equivalent"),
        "formal_allowed": False,
    }
    gate["gate_hash"] = digest(gate)
    return gate


def evaluate_f_result(record: Mapping, result: Mapping, f_input: Mapping, output: Path,
                      historical_retention: Mapping, baseline_or_control: bool) -> dict:
    comparison = compare_result(record, result)
    observed_retention = observed_retention_certificate(record, result, f_input, output)
    gate = baseline_gate(record, result, comparison, historical_retention, observed_retention) if baseline_or_control else None
    return {
        "endpoint_comparison": comparison,
        "observed_retention_certificate": observed_retention,
        "action_endpoint_gate": gate,
    }
