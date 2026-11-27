"""Strict, read-only reconstruction of the failed v2.2 real smoke.

The copies inside the old smoke are compared with a fresh reconstruction from
the frozen Stage-1 sources. No model backend is instantiated by this module.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from eddc_fixed_decision_xai.semantics import action_semantics
from eddc_fixed_decision_xai.telemetry import summarize_attempts
from eddc_native_reference_xai import common as v22_common
from eddc_native_reference_xai import engine as v22_engine
from eddc_native_reference_xai import validation as v22_validation

from . import references
from .common import ROOT, core, digest, file_hashes, load, read_objects

OLD_SMOKE = Path("runs/contrast_experiment/eddc_v1_2_1_native_reference_xai_smoke_v2_2")
OLD_PREFLIGHT = Path("runs/contrast_experiment/eddc_v1_2_1_native_reference_xai_backend_preflight_v2_2")
SOURCE = Path("runs/baseline/eddc_v1_2_1_offline_xai_fullf_5ep_200steps_seed223")
MANIFESTS = Path("runs/contrast_experiment/data_manifests_v1/eddc")
TRACE_FIELDS = (
    "episode", "step", "agent", "proposed_action_id", "applied_action",
    "submitted_action", "recommended_decision", "recommended_action",
    "override_applied", "application_reason",
)


def _v22_binding(root: Path) -> dict:
    """Byte-equivalent v2.2 binding resolved wholly beneath the supplied root."""
    old_here = root / "eddc/contrast_experiment/eddc_native_reference_xai"
    protocol_path = root / v22_common.legacy.CONFIG.relative_to(v22_common.legacy.ROOT)
    protocol = load(protocol_path)
    implementation = sorted([
        *old_here.glob("*.py"), old_here / "field_roles.json",
        root / v22_common.SCRIPT,
    ])
    return {
        "version": v22_common.VERSION,
        "track": v22_common.TRACK,
        "rule": v22_common.RULE,
        "original_backend": v22_common.legacy.backend_binding(root, protocol),
        "implementation_hashes": {
            path.relative_to(root).as_posix(): core.sha256_file(path)
            for path in implementation
        },
        "protocol": {
            "random_controls": 3,
            "unperturbed_controls": 2,
            "historical_native_regenerated": False,
            "formal_allowed": False,
        },
    }


def _snapshot(root: Path, smoke: Path, preflight: Path) -> dict[str, str]:
    """Hash old run trees and every frozen file directly consumed here."""
    hashes: dict[str, str] = {}
    for label, directory in (("old_smoke", smoke), ("old_preflight", preflight),
                             ("stage1", root / MANIFESTS)):
        for name, value in file_hashes(directory).items():
            hashes[f"{label}/{name}"] = value
    for name in ("capture_manifest.json", "run_manifest.json", "frozen_f_inputs.jsonl",
                 "frozen_f_results.jsonl", "action_execution_trace.jsonl", "llm_io.jsonl"):
        path = root / SOURCE / name
        if not path.is_file():
            raise ValueError("MISSING_HISTORICAL_SOURCE")
        hashes[f"historical_source/{name}"] = core.sha256_file(path)
    return dict(sorted(hashes.items()))


def _safe(base: Path, relative: object) -> Path | None:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        return None
    base = base.resolve()
    path = (base / relative).resolve()
    return path if path == base or base in path.parents else None


def _pointer(value: object, pointer: object) -> object:
    if pointer in (None, ""):
        return value
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("INVALID_JSON_POINTER")
    for encoded in pointer[1:].split("/"):
        part = encoded.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def _descriptor(base: Path, descriptor: dict, cache: dict) -> tuple[dict | None, dict]:
    checks = dict(object=isinstance(descriptor, dict), safe_path=False, file_exists=False,
                  file_hash=False, positive_line=False, row_object=False, row_hash=False,
                  pointer=False)
    if not checks["object"]:
        return None, checks
    path = _safe(base, descriptor.get("file"))
    checks["safe_path"] = path is not None
    if path is None:
        return None, checks
    checks["file_exists"] = path.is_file()
    if not path.is_file():
        return None, checks
    actual_hash = cache.setdefault(("sha", path), core.sha256_file(path))
    checks["file_hash"] = descriptor.get("file_sha256") == actual_hash
    line = descriptor.get("line")
    checks["positive_line"] = isinstance(line, int) and not isinstance(line, bool) and line > 0
    if not checks["positive_line"]:
        return None, checks
    row_key = ("row", path, line)
    if row_key not in cache:
        cache[row_key] = next((row for number, row in core.iter_jsonl(path)
                               if number == line), None)
    row = cache[row_key]
    checks["row_object"] = isinstance(row, dict)
    if not checks["row_object"]:
        return None, checks
    checks["row_hash"] = descriptor.get("row_hash") == digest(row)
    try:
        _pointer(row, descriptor.get("pointer"))
        checks["pointer"] = True
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    return row, checks


def _association(record: dict) -> dict:
    return {key: record.get(key) for key in ("record_id", "episode", "step", "agent")}


def _historical_proof(root: Path, record: dict) -> tuple[dict, dict]:
    association = _association(record)
    view = record.get("historical_decision_view") or {}
    proof = view.get("input_proof") or {}
    certificate = view.get("certificate") or {}
    sources = proof.get("sources") if isinstance(proof.get("sources"), list) else []
    cache, rows, source_checks = {}, {}, []
    counts = Counter()
    for source in sources:
        row, checks = _descriptor(root, source, cache)
        name = Path(source.get("file", "")).name if isinstance(source, dict) else "INVALID"
        counts[name] += 1
        source_checks.append({"descriptor": copy.deepcopy(source), "checks": checks,
                              "status": "PASS" if all(checks.values()) else "FAIL"})
        if row is not None and all(checks.values()):
            rows[name] = row
    input_row = rows.get("frozen_f_inputs.jsonl") or {}
    result_row = rows.get("frozen_f_results.jsonl") or {}
    trace_row = rows.get("action_execution_trace.jsonl") or {}
    result_descriptor = next((source for source in sources
                              if Path(source.get("file", "")).name == "frozen_f_results.jsonl"), None)
    input_descriptor = next((source for source in sources
                             if Path(source.get("file", "")).name == "frozen_f_inputs.jsonl"), None)
    input_path = _safe(root, input_descriptor.get("file")) if input_descriptor else None
    source_dir = input_path.parent if input_path is not None else None

    manifest_checks = dict(source_dir=(source_dir == (root / SOURCE).resolve()),
                           capture_exists=False, run_exists=False, capture_hash=False,
                           run_hash=False, capture_identity=False, proof_identity=False,
                           capture_completed=False, run_completed=False)
    capture = {}
    if source_dir is not None:
        capture_path, run_path = source_dir / "capture_manifest.json", source_dir / "run_manifest.json"
        manifest_checks["capture_exists"], manifest_checks["run_exists"] = capture_path.is_file(), run_path.is_file()
        if capture_path.is_file():
            capture = load(capture_path)
            manifest_checks["capture_hash"] = ((proof.get("manifest_hashes") or {}).get("capture_manifest.json")
                                                == core.sha256_file(capture_path))
            manifest_checks["capture_identity"] = (digest(capture.get("identity")).split(":")[-1]
                                                    == capture.get("identity_hash"))
            manifest_checks["proof_identity"] = capture.get("identity_hash") == proof.get("capture_identity_hash")
            manifest_checks["capture_completed"] = (capture.get("status") == "completed"
                                                     and capture.get("online_run_status") == "completed")
        if run_path.is_file():
            run = load(run_path)
            manifest_checks["run_hash"] = ((proof.get("manifest_hashes") or {}).get("run_manifest.json")
                                            == core.sha256_file(run_path))
            manifest_checks["run_completed"] = run.get("run_status") == "completed"

    trace_matches = []
    trace_path = source_dir / "action_execution_trace.jsonl" if source_dir is not None else None
    if trace_path is not None and trace_path.is_file():
        trace_matches = [row for _, row in core.iter_jsonl(trace_path)
                         if all(row.get(key) == association[key]
                                for key in ("episode", "step", "agent"))]
    frozen = record.get("frozen_f_input")
    suffix = "episode={episode};step={step};agent={agent}".format(**association)
    expected_trace = {key: trace_row.get(key) for key in TRACE_FIELDS}
    checks = {
        "historical_mode": proof.get("mode") == "historical",
        "association": proof.get("association") == association == view.get("association"),
        "identity_claim": proof.get("source_identity_verified") is True,
        "namespace": proof.get("source_namespace") == str(record.get("record_id", "")).rsplit(":", 1)[0],
        "source_roles": counts == Counter({"frozen_f_inputs.jsonl": 1,
                                            "frozen_f_results.jsonl": 1,
                                            "action_execution_trace.jsonl": 1}),
        "descriptors": len(source_checks) == 3 and all(item["status"] == "PASS" for item in source_checks),
        "view_source": view.get("source") == result_descriptor,
        "frozen_input": input_row.get("frozen_f_input") == frozen == proof.get("f_input"),
        "input_hash": (input_row.get("input_hash") == record.get("input_hash")
                       == digest(frozen).split(":")[-1]
                       and proof.get("f_input_hash") == digest(frozen)),
        "input_identity": input_row.get("run_identity_hash") == proof.get("capture_identity_hash"),
        "input_association": all(input_row.get(key) == association[key]
                                 for key in ("episode", "step", "agent")),
        "input_key": input_row.get("source_key") == suffix and input_row.get("capture_record_id") == record.get("record_id"),
        "result_key": result_row.get("source_key") == suffix and result_row.get("capture_record_id") == record.get("record_id"),
        "historical_y": result_row.get("selected_y") == record.get("historical_y"),
        "historical_payload": all(
            result_row.get("pipeline_output", {}).get(key) == value
            for key, value in (record.get("historical_native_raw") or {}).items()
            if key != "_native_route"
        ),
        "result_pointer": bool(result_descriptor)
            and _pointer(result_row, result_descriptor.get("pointer")) == result_row.get("pipeline_output"),
        "unique_trace": len(trace_matches) == 1 == proof.get("execution_record_count"),
        "trace_source": len(trace_matches) == 1 and trace_matches[0] == trace_row,
        "trace_proof": proof.get("execution_record") == expected_trace,
        "proof_hash": certificate.get("proof_hash") == digest(proof),
        "mapped": view.get("status") == "MAPPED" and not (view.get("reasons") or []),
        "certificate_input": (certificate.get("checks") or {}).get("input_bound") is True,
        "certificate_source": (certificate.get("checks") or {}).get("source_identity_verified") is True,
        "manifests": all(manifest_checks.values()),
    }
    failed = sorted(key for key, value in {**checks, **manifest_checks}.items() if not value)
    return {
        "status": "PASS" if not failed else "FAIL", "checks": checks,
        "manifest_checks": manifest_checks, "source_checks": source_checks,
        "manifest_hashes": copy.deepcopy(proof.get("manifest_hashes") or {}),
        "proof_hash": digest(proof), "failed_checks": failed,
    }, {"input": input_row, "result": result_row, "trace": trace_row}


def _observed_proof(smoke: Path, record: dict, result: dict) -> tuple[dict, dict]:
    view = result.get("_observed_decision_view") or {}
    proof, source = view.get("input_proof") or {}, view.get("source") or {}
    envelope, descriptor_checks = _descriptor(smoke, source, {})
    envelope = envelope or {}
    association = _association(record)
    checks = {
        "descriptor": all(descriptor_checks.values()),
        "association": envelope.get("association") == association == view.get("association"),
        "payload": envelope.get("pipeline_output") == result.get("raw_response"),
        "selected_y": envelope.get("selected_y") == result.get("observed_y"),
        "historical_y": result.get("historical_y") == record.get("historical_y"),
        "envelope_proof": envelope.get("input_proof") == proof,
        "observed_mode": proof.get("mode") == "observed",
        "trial": proof.get("trial_id") == result.get("trial_id"),
        "proof_association": proof.get("association") == association,
        "frozen_input": proof.get("f_input") == record.get("frozen_f_input"),
        "input_hash": proof.get("f_input_hash") == digest(record.get("frozen_f_input")),
        "proof_hash": (view.get("certificate") or {}).get("proof_hash") == digest(proof),
        "mapped": view.get("status") == "MAPPED" and not (view.get("reasons") or []),
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "descriptor": copy.deepcopy(source), "descriptor_checks": descriptor_checks,
            "failed_checks": sorted(key for key, value in checks.items() if not value)}, envelope


def _stage_trace(raw_trace: object) -> tuple[list[dict], list[dict]]:
    """Return every stage attempt separately from uniquely accepted outputs."""
    trace = raw_trace if isinstance(raw_trace, list) else []
    successes = Counter(item.get("step_name") for item in trace if isinstance(item, dict)
                        and not any(item.get(key) for key in ("parse_error", "final_parse_error", "exception")))
    attempts, accepted = [], []
    for index, event in enumerate(trace):
        event = event if isinstance(event, dict) else {}
        raw = event.get("raw_output")
        try:
            payload = json.loads(raw) if isinstance(raw, str) else None
        except json.JSONDecodeError:
            payload = None
        success = isinstance(payload, dict) and not any(event.get(key)
                                                        for key in ("parse_error", "final_parse_error", "exception"))
        unique = success and successes[event.get("step_name")] == 1
        item = {
            "trace_index": index, "llm_step": event.get("llm_step"),
            "step_name": event.get("step_name"), "attempt": event.get("attempt"),
            "retry_count": event.get("retry_count"), "parse_error": event.get("parse_error"),
            "final_parse_error": event.get("final_parse_error"), "exception": event.get("exception"),
            "raw_output_sha256": ("sha256:" + hashlib.sha256(raw.encode()).hexdigest()
                                  if isinstance(raw, str) else None),
            "raw_payload": payload, "technical_success": success,
            "unique_accepted_stage_output": unique,
            "response_metadata": copy.deepcopy(event.get("response_metadata") or {}),
        }
        attempts.append(item)
        if unique:
            accepted.append({key: copy.deepcopy(item[key]) for key in
                             ("trace_index", "step_name", "attempt", "raw_output_sha256",
                              "raw_payload", "response_metadata")})
    return attempts, accepted


def _action(value: object) -> dict:
    parsed = action_semantics(value)
    return {key: parsed.get(key) for key in ("action_type", "hostname", "source", "target")}


def _complete(payload: dict, field: str) -> dict:
    reports = [payload.get("security_report") or {}, payload.get("explanation_report") or {}]
    candidates = [payload.get(field)]
    for report in reports:
        candidates.extend((report.get(field), (report.get(f"{field}_semantics") or {}).get("action_text")))
    parsed = [_action(value) for value in candidates if value is not None]
    return next((item for item in parsed if item.get("action_type") and
                 (item.get("hostname") or (item.get("source") and item.get("target")))),
                parsed[0] if parsed else _action(None))


def _retention(record: dict, payload: dict, view: dict, historical: bool) -> dict:
    expected = _action((record.get("frozen_f_input") or {}).get("proposed_action", {}).get("normalized_action"))
    reports = [payload.get("explanation_report") or {}, payload.get("security_report") or {}]
    checks = {
        "complete_input": bool(expected.get("action_type") and
                               (expected.get("hostname") or (expected.get("source") and expected.get("target")))),
        "original": _complete(payload, "original_action") == expected,
        "final": _complete(payload, "final_action") == expected,
        "view": _action((view.get("decision") or {}).get("controller_action_token")) == expected,
        "approve": ((view.get("decision") or {}).get("control_decision") == "approve"
                    and all(report.get("control_decision") == "approve" for report in reports)),
        "constraint_false": all(report.get("constraint_enforced") is False for report in reports),
        "resolved": view.get("status") == "MAPPED" and not (view.get("reasons") or []),
    }
    if historical:
        trace = (view.get("input_proof") or {}).get("execution_record") or {}
        action_id = (record.get("frozen_f_input") or {}).get("proposed_action", {}).get("action_id")
        checks.update(no_override=trace.get("override_applied") is False,
                      action_ids=all(str(trace.get(key)) == str(action_id)
                                     for key in ("proposed_action_id", "applied_action", "submitted_action")),
                      recommendation=_action(trace.get("recommended_action")) == expected,
                      trace_approve=trace.get("recommended_decision") == "approve")
    return checks


def _by_stage(outputs: list[dict]) -> dict[str, dict]:
    return {item["step_name"]: item.get("raw_payload") or {} for item in outputs}


def _difference(root: Path, smoke: Path, record: dict, result: dict, certificate: dict) -> dict:
    historical_proof, rows = _historical_proof(root, record)
    observed_proof, envelope = _observed_proof(smoke, record, result)
    historical, observed = (rows.get("result") or {}).get("pipeline_output") or {}, result.get("raw_response") or {}
    h_attempts, h_outputs = _stage_trace((rows.get("result") or {}).get("trace"))
    o_attempts, o_outputs = _stage_trace(result.get("trace"))
    hs, os = _by_stage(h_outputs), _by_stage(o_outputs)
    h_raw, o_raw = hs.get("original_action_audit") or {}, os.get("original_action_audit") or {}
    h_audit, o_audit = historical.get("original_action_audit") or {}, observed.get("original_action_audit") or {}
    generation, generated_audit = historical.get("generated_strategy") or {}, historical.get("generated_strategy_audit") or {}
    h_view, o_view = record.get("historical_decision_view") or {}, result.get("_observed_decision_view") or {}
    h_retention, o_retention = _retention(record, historical, h_view, True), _retention(record, observed, o_view, False)
    h_reports = [historical.get("explanation_report") or {}, historical.get("security_report") or {}]
    o_reports = [observed.get("explanation_report") or {}, observed.get("security_report") or {}]
    certified = [{"stage": item.get("stage"), "raw": item.get("raw")}
                 for item in certificate.get("accepted_payloads") or []]
    traced = [{"stage": item.get("step_name"), "raw": item.get("raw_payload")} for item in h_outputs]
    mechanism = {
        "historical_source": historical_proof["status"] == "PASS",
        "observed_source": observed_proof["status"] == "PASS",
        "unique_historical_stage_outputs": bool(h_attempts) and
            len(h_outputs) == len({item.get("step_name") for item in h_attempts}),
        "certificate_equals_trace": certified == traced,
        "raw_false_approve_conflict": h_raw.get("approved") is False and h_raw.get("decision") == "approve",
        "normalized_reject": h_audit.get("raw_approved") is False and h_audit.get("raw_decision") == "approve"
            and h_audit.get("decision") == "reject"
            and "approved_false_decision_approve_conflict" in (h_audit.get("audit_normalization_warning") or []),
        "generated_analyse": str((hs.get("strategy_generation") or {}).get("selected_action", "")).startswith("Analyse ")
            and str(generation.get("selected_action", "")).startswith("Analyse "),
        "generated_audit_pass": (hs.get("generated_strategy_audit") or {}).get("approved") is True
            and (hs.get("generated_strategy_audit") or {}).get("decision") == "approve"
            and generated_audit.get("decision") == "approve" and generated_audit.get("candidate_gate_passed") is True,
        "necessity_gate_non_restore": generated_audit.get("replacement_necessity_gate_passed") is False
            and generated_audit.get("replacement_necessity_gate_reason") == "original_action_not_restore",
        "fallback_exact": historical.get("fallback_reason") ==
            "generated_analyse_replacement_not_necessary:original_action_not_restore"
            and all(report.get("fallback_reason") ==
                    "generated_analyse_replacement_not_necessary:original_action_not_restore" for report in h_reports),
        "historical_retention": all(h_retention.values()),
        "historical_disposition": (h_view.get("decision") or {}).get("execution_disposition") == "preserve_original"
            and all(report.get("execution_disposition") == "preserve_original" for report in h_reports),
        "observed_raw_approve": o_raw.get("approved") is True and o_raw.get("decision") == "approve"
            and o_audit.get("approved") is True and o_audit.get("decision") == "approve",
        "observed_retention": all(o_retention.values()),
        "observed_disposition": (o_view.get("decision") or {}).get("execution_disposition") == "original_approved"
            and all(report.get("execution_disposition") == "original_approved" for report in o_reports),
        "strict_different": (result.get("decision_equivalence") or {}).get("equivalent") is False,
    }
    different = (result.get("decision_equivalence") or {}).get("equivalent") is False
    mechanism_status = "CONFIRMED" if different and all(mechanism.values()) else ("UNKNOWN" if different else "NOT_APPLICABLE")
    return {
        "record_id": record["record_id"], "association": {key: record[key] for key in ("episode", "step", "agent")},
        "kind": result["kind"], "status": result["status"],
        "strict_decision_equivalence": copy.deepcopy(result.get("decision_equivalence")),
        "historical_source_proof": historical_proof, "observed_source_proof": observed_proof,
        "historical_all_stage_attempts": h_attempts,
        "historical_unique_accepted_stage_outputs": h_outputs,
        "observed_all_stage_attempts": o_attempts,
        "observed_unique_accepted_stage_outputs": o_outputs,
        "historical_certificate_accepted_outputs_match_trace": certified == traced,
        "historical_original_action_audit_raw": copy.deepcopy(h_raw),
        "historical_original_action_audit_normalized": copy.deepcopy(h_audit),
        "observed_original_action_audit_raw": copy.deepcopy(o_raw),
        "observed_original_action_audit_normalized": copy.deepcopy(o_audit),
        "historical_generated_strategy_raw": copy.deepcopy(hs.get("strategy_generation")),
        "historical_generated_strategy": copy.deepcopy(generation),
        "historical_generated_strategy_audit_raw": copy.deepcopy(hs.get("generated_strategy_audit")),
        "historical_generated_strategy_audit": copy.deepcopy(generated_audit),
        "observed_generated_strategy": copy.deepcopy(observed.get("generated_strategy")),
        "observed_generated_strategy_audit": copy.deepcopy(observed.get("generated_strategy_audit")),
        "historical_retention_checks": h_retention, "observed_retention_checks": o_retention,
        "historical_reports": {"top_level": {key: historical.get(key) for key in
                                               ("original_action", "final_action", "decision", "fallback_reason")},
                               "explanation_report": copy.deepcopy(historical.get("explanation_report") or {}),
                               "security_report": copy.deepcopy(historical.get("security_report") or {})},
        "observed_reports": {"top_level": {key: observed.get(key) for key in
                                             ("original_action", "final_action", "decision", "fallback_reason")},
                             "explanation_report": copy.deepcopy(observed.get("explanation_report") or {}),
                             "security_report": copy.deepcopy(observed.get("security_report") or {})},
        "historical_execution_trace": copy.deepcopy(rows.get("trace") or {}),
        "observed_source_envelope_hash": digest(envelope),
        "mechanism_evidence_checks": mechanism,
        "mechanism_evidence_failed_checks": sorted(key for key, value in mechanism.items() if not value),
        "confirmed_mechanism_status": mechanism_status,
        "confirmed_mechanism": ("CONFIRMED_CONTROL_FLOW: raw approved=false/decision=approve was normalized "
            "to reject; the accepted Analyse candidate passed its audit but failed the explicit non-Restore "
            "replacement-necessity gate, causing preserve_original. The v2.2 output accepted "
            "approved=true/decision=approve and took original_approved. Both source-bound paths retained "
            "the same complete input action." if mechanism_status == "CONFIRMED" else
            "UNKNOWN" if mechanism_status == "UNKNOWN" else "NO_STRICT_DIFFERENCE_TO_EXPLAIN"),
        "confirmed_mechanism_scope": "recorded control flow after accepted outputs, not the cause of response variation",
        "ultimate_response_variation_cause": "UNKNOWN",
    }


def _parameters(config: dict, cap: int | None = None) -> dict:
    params = {"model": config.get("model"), "temperature": config.get("temperature"),
              "max_tokens": config.get("max_tokens") if cap is None else cap,
              "response_format": copy.deepcopy(config.get("response_format"))}
    thinking = (((config.get("extra_generate_kwargs") or {}).get("extra_body") or {}).get("thinking"))
    if thinking is not None:
        params["thinking"] = copy.deepcopy(thinking)
    return params


def _requests(attempts: list[dict], expected) -> dict:
    starts = [row for row in attempts if row.get("event") == "api_attempt_started"]
    usages = [row for row in attempts if row.get("event") == "api_usage"]
    by_stage: dict[str, dict] = {}
    hash_ok = expected_ok = True
    for row in usages:
        stage = str(row.get("llm_step") or "UNSPECIFIED")
        bucket = by_stage.setdefault(stage, {"api_attempts": 0, "responses_received": 0,
                                             "parameter_sets": {}})
        bucket["api_attempts"] += 1
        bucket["responses_received"] += int(row.get("response_received") is True)
        params, stored_hash = row.get("request_parameters"), row.get("request_parameters_hash")
        one_hash = isinstance(params, dict) and stored_hash == digest(params)
        one_expected = isinstance(params, dict) and params == expected(row.get("llm_step"))
        hash_ok, expected_ok = hash_ok and one_hash, expected_ok and one_expected
        item = bucket["parameter_sets"].setdefault(str(stored_hash),
            {"parameters": copy.deepcopy(params), "count": 0, "hash_verified": True, "expected": True})
        item["count"] += 1
        item["hash_verified"], item["expected"] = item["hash_verified"] and one_hash, item["expected"] and one_expected
    started_ids = Counter(row.get("logical_call_id") for row in starts)
    usage_ids = Counter(row.get("logical_call_id") for row in usages)
    checks = {
        "event_counts": len(starts) == len(usages),
        "logical_calls": started_ids == usage_ids and all(value == 1 for value in started_ids.values()),
        "parameter_hashes": hash_ok, "stage_parameters": expected_ok,
        "usage": all(row.get("usage_status") == "RECORDED" for row in usages),
        "responses": all(row.get("response_received") is True for row in usages),
        "no_retries": all(row.get("schema_attempt") == 1 and row.get("transport_attempt") == 1
                          for row in starts + usages),
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "api_attempt_started_count": len(starts), "api_usage_count": len(usages),
            "logical_call_count": len(started_ids), "by_stage": by_stage,
            "failed_checks": sorted(key for key, value in checks.items() if not value)}


def _preflight(preflight: Path, receipt: dict, expected_binding: dict) -> dict:
    effective = expected_binding["original_backend"]["effective_parameters"]
    expected = {"eddc_pipeline": _parameters(effective["eddc_global"], 64),
                "posthoc": _parameters(effective["posthoc"], 64)}
    ledgers = {name: _requests(read_objects(preflight / f"{name}_attempts.jsonl"),
                               lambda _stage, value=params: value)
               for name, params in expected.items()}
    paths = receipt.get("paths") if isinstance(receipt.get("paths"), list) else []
    index = {item.get("path"): item for item in paths if isinstance(item, dict)}
    checks = {
        "version": receipt.get("version") == "v2.2", "status": receipt.get("status") == "PASS",
        "binding": receipt.get("binding") == expected_binding,
        "two_calls": receipt.get("max_api_attempts") == receipt.get("actual_api_attempts") == 2,
        "cap_64": receipt.get("max_completion_tokens_per_call") == 64,
        "paths": set(index) == set(expected) and len(paths) == 2,
        "path_receipts": all(index.get(name, {}).get("status") == "PASS"
            and index.get(name, {}).get("usage_status") == "RECORDED"
            and index.get(name, {}).get("response_nonempty") is True
            and index.get(name, {}).get("api_attempts") == 1 for name in expected),
        "path_ledgers": all(item["status"] == "PASS" and item["api_attempt_started_count"] == 1
                            and item["api_usage_count"] == 1 for item in ledgers.values()),
        "formal_false": receipt.get("formal_allowed") is False,
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "failed_checks": sorted(key for key, value in checks.items() if not value),
            "receipt_file_sha256": core.sha256_file(preflight / "backend_preflight_receipt.json"),
            "receipt_object_hash": digest(receipt), "receipt_binding_hash": digest(receipt.get("binding")),
            "expected_binding_hash": digest(expected_binding),
            "actual_api_attempts": sum(item["api_attempt_started_count"] for item in ledgers.values()),
            "request_parameters_by_path": ledgers, "expected_request_parameters_by_path": expected,
            "receipt": copy.deepcopy(receipt)}


def audit(root=ROOT):
    root = Path(root).resolve()
    smoke, preflight = root / OLD_SMOKE, root / OLD_PREFLIGHT
    before = _snapshot(root, smoke, preflight)

    # Re-enters Stage-1, HistoricalSources, native_source_audit and reference audit.
    panels, rebuilt_certificates, reference_report = references.audit(root)
    rebuilt = {row["record_id"]: row for row in panels["main"]}
    rebuilt_certs = {row["record_id"]: row for row in rebuilt_certificates["main"]}
    records, stored_certs = read_objects(smoke / "records.jsonl"), read_objects(smoke / "reference_certificates.jsonl")
    results, attempts = read_objects(smoke / "results.jsonl"), read_objects(smoke / "attempts.jsonl")
    plan, identity = read_objects(smoke / "trial_plan.jsonl"), load(smoke / "run_identity.json")
    manifest, stored_summary = load(smoke / "run_manifest.json"), load(smoke / "summary.json")
    recomputed_summary = v22_engine.summary_for(results, plan, attempts)
    validation, _ = v22_validation.evaluate(smoke, records, stored_certs, identity, {})
    by_record, stored_cert_index = ({row["record_id"]: row for row in records},
                                    {row["record_id"]: row for row in stored_certs})

    record_matches = {key: value == rebuilt.get(key) for key, value in by_record.items()}
    cert_matches = {key: value == rebuilt_certs.get(key) for key, value in stored_cert_index.items()}
    events = [(item.get("source") or {}) for cert in rebuilt_certificates["main"]
              for item in cert.get("accepted_payloads") or []]
    eligible_source_pass = all(event.get("source_status") == "UNIQUE_SUCCESSFUL_CAPTURED_TRACE"
                               and event.get("normalized_outputs_agree") is True
                               for cert in rebuilt_certificates["main"] if cert.get("status") == "ELIGIBLE"
                               for event in [(item.get("source") or {})
                                             for item in cert.get("accepted_payloads") or []])
    eligible_source_pass = eligible_source_pass and all(not cert.get("source_failures")
        for cert in rebuilt_certificates["main"] if cert.get("status") == "ELIGIBLE")

    expected_binding = _v22_binding(root)
    expected_binding["reference_audit_hash"] = reference_report["source_v2_2_report_hash"]
    receipt = load(preflight / "backend_preflight_receipt.json")
    preflight_audit = _preflight(preflight, receipt, expected_binding)
    effective = expected_binding["original_backend"]["effective_parameters"]
    expected_stages = {"kill_chain": _parameters(effective["eddc_global"]),
                       "impact": _parameters(effective["eddc_global"]),
                       "original_action_audit": _parameters(effective["eddc_audit"]),
                       "strategy_generation": _parameters(effective["eddc_global"]),
                       "generated_strategy_audit": _parameters(effective["eddc_audit"]),
                       "posthoc": _parameters(effective["posthoc"])}
    request_audit = _requests(attempts, lambda stage: expected_stages.get(stage))
    controls = [row for row in results if row.get("kind") in ("baseline", "control")]
    control_records = [_difference(root, smoke, rebuilt[row["record_id"]], row,
                                   rebuilt_certs[row["record_id"]]) for row in controls
                       if row.get("record_id") in rebuilt and row.get("record_id") in rebuilt_certs]
    terminal_ids = [row["trial_id"] for row in results]
    reconstruction_pass = (set(by_record) <= set(rebuilt) and all(record_matches.values())
                           and all(cert_matches.values()) and eligible_source_pass)
    report = {
        "schema_version": "eddc-v2.2-failed-smoke-independent-audit-v2.3",
        "status": "ANALYZED", "source_directory": OLD_SMOKE.as_posix(),
        "source_hashes_before": before,
        "reference_reconstruction": {
            "status": "PASS" if reconstruction_pass else "FAIL",
            "audit_reran_from_frozen_sources": True, "source_provenance_reran": True,
            "reference_report": reference_report,
            "missing_rebuilt_record_ids": sorted(set(by_record) - set(rebuilt)),
            "stored_record_exact_matches": record_matches,
            "stored_certificate_exact_matches": cert_matches,
            "source_provenance_status_counts": dict(Counter(event.get("source_status") for event in events)),
            "eligible_source_provenance_pass": eligible_source_pass,
            "main_record_count": len(panels["main"]),
            "original_smoke_record_count": len(panels["smoke"]),
        },
        "summary_exact_match": stored_summary == recomputed_summary,
        "structural_pass": validation.get("structural_pass"), "v2_2_validation": validation,
        "planned_trials": len(plan), "terminal_trials": len(set(terminal_ids)),
        "duplicate_terminal_trial_ids": sorted(key for key, count in Counter(terminal_ids).items() if count > 1),
        "status_counts": dict(Counter(row["status"] for row in results)),
        "run_status": manifest.get("run_status"), "experiment_complete": manifest.get("experiment_complete"),
        "stop_reason": manifest.get("stop_reason"), "usage_recomputed": summarize_attempts(attempts),
        "request_parameter_audit": request_audit,
        "expected_request_parameters_by_stage": expected_stages,
        "preflight_audit": preflight_audit,
        "smoke_identity_matches_preflight_binding": identity.get("binding") == receipt.get("binding") == expected_binding,
        "control_records": control_records,
        "confirmed_mechanism_count": sum(row["confirmed_mechanism_status"] == "CONFIRMED" for row in control_records),
        "unknown_mechanism_count": sum(row["confirmed_mechanism_status"] == "UNKNOWN" for row in control_records),
        "confirmed_scope": "v2.2 strict failure is unchanged; v2.3 is a disclosed post-hoc endpoint protocol",
        "temperature_zero_determinism_claimed": False, "model_upgrade_claimed": False,
        "network_causation_claimed": False, "prompt_causation_claimed": False,
        "formal_allowed": False, "API_called": False, "SSH_called": False,
        "files_uploaded": False, "remote_process_started": False,
    }
    after = _snapshot(root, smoke, preflight)
    report["source_hashes_after"] = after
    report["source_files_unchanged"] = before == after
    # This must be the final mutation: the hash binds the final source-unchanged result.
    report["audit_hash"] = digest(report)
    return report
