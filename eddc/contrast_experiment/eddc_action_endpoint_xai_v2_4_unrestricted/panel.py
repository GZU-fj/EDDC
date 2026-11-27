"""Frozen, unperturbed EDDC main-100 panel execution for protocol v2.4.

This module deliberately has no CLI dependency.  It reconstructs the frozen
v1.2.1 F inputs through the already-audited v2.3 source reader, runs exactly
one fresh EDDC pipeline per selected record, and persists enough provenance to
independently rebuild every result.  It never applies an action to CybORG and
does not run a perturbation, LIME, or formal/native-reference experiment.
"""
from __future__ import annotations

import copy
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from eddc_fixed_decision_xai import runner as legacy_runner
from eddc_fixed_decision_xai.provenance_v2_1_2 import (
    build_view,
    valid_hash,
)
from eddc_fixed_decision_xai.telemetry import summarize_attempts
from eddc_action_endpoint_xai import endpoint as frozen_endpoint
from eddc_action_endpoint_xai.history_audit_strict import _stage_trace
from eddc_action_endpoint_xai import references as frozen_references

from .common import (
    ANALYSIS_CONTRACT, ROOT, TRACK, VERSION, WARNING, assert_fresh, digest, load,
    read_objects, write,
)


PANEL_TRACK = "unperturbed_main100_full_explanation"
PANEL_MODES = frozenset({"panel-main100"})
ASSOCIATION_FIELDS = ("record_id", "episode", "step", "agent")
TRIAL_SCHEMA = "eddc-action-endpoint-xai-panel-trial-v2.4"
RESULT_SCHEMA = "eddc-action-endpoint-xai-panel-result-v2.4"
SOURCE_SCHEMA = "eddc-action-endpoint-xai-panel-source-certificate-v2.4"
SELECTION_SCHEMA = "eddc-action-endpoint-xai-panel-selection-v2.4"
SUMMARY_SCHEMA = "eddc-action-endpoint-xai-panel-summary-v2.4"
METRICS_SCHEMA = "eddc-action-endpoint-xai-panel-metrics-v2.4"


class PanelIntegrityError(RuntimeError):
    """A generated panel payload violated its immutable wire contract."""


def _safe_error_code(exc: BaseException) -> str:
    candidate = str(exc).split(":", 1)[0]
    return (
        candidate
        if re.fullmatch(r"[A-Z][A-Z0-9_]+", candidate or "")
        else type(exc).__name__
    )


def _assoc(value: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value.get(key) for key in ASSOCIATION_FIELDS}


def _plain_int(value: Any) -> bool:
    return type(value) is int


def _hash_valid(value: Mapping[str, Any], field: str) -> bool:
    return isinstance(value, Mapping) and value.get(field) == digest(
        {key: copy.deepcopy(item) for key, item in value.items() if key != field}
    )


def _validate_main100(records: Sequence[Mapping[str, Any]]) -> None:
    if len(records) != 100:
        raise ValueError("PANEL_MAIN100_RECORD_COUNT")
    ids = [row.get("record_id") for row in records]
    if None in ids or len(ids) != len(set(ids)):
        raise ValueError("PANEL_MAIN100_RECORD_IDENTITY")
    episodes = Counter(row.get("episode") for row in records)
    if episodes != Counter({episode: 20 for episode in range(5)}):
        raise ValueError("PANEL_MAIN100_EPISODE_BALANCE")
    for row in records:
        if not all(row.get(key) is not None for key in ASSOCIATION_FIELDS):
            raise ValueError("PANEL_RECORD_ASSOCIATION_INCOMPLETE")
        if not _plain_int(row.get("episode")) or not _plain_int(row.get("step")):
            raise ValueError("PANEL_RECORD_ASSOCIATION_DOMAIN")
        if not isinstance(row.get("agent"), str) or not row["agent"]:
            raise ValueError("PANEL_RECORD_AGENT_DOMAIN")
        # The selector also accepts the shallow frozen Stage-1 manifest. Full
        # F/y/source fields are required later by prepare/execute.
        if "frozen_f_input" in row:
            frozen = row.get("frozen_f_input")
            if not isinstance(frozen, Mapping):
                raise ValueError("PANEL_FROZEN_F_INPUT_REQUIRED")
            if digest(frozen).split(":", 1)[-1] != row.get("input_hash"):
                raise ValueError("PANEL_FROZEN_F_INPUT_HASH")
            if not isinstance(row.get("historical_y"), Mapping):
                raise ValueError("PANEL_HISTORICAL_Y_REQUIRED")
            view = row.get("historical_decision_view")
            if not isinstance(view, Mapping) or not valid_hash(view):
                raise ValueError("PANEL_HISTORICAL_DECISION_VIEW_INVALID")


def select_records(
    main_records: Sequence[Mapping[str, Any]], mode: str
) -> list[dict[str, Any]]:
    """Select without looking at any v2.4 model output or effect.

    ``panel-main100`` retains the frozen manifest order.  ``panel-smoke`` uses
    the lexicographically first record id within each episode, ordered by
    episode, which is fixed before any API call.
    """
    if mode not in PANEL_MODES:
        raise ValueError("INVALID_PANEL_MODE")
    _validate_main100(main_records)
    copied = [copy.deepcopy(dict(row)) for row in main_records]
    if mode == "panel-main100":
        return copied
    by_episode: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in copied:
        by_episode[int(row["episode"])].append(row)
    return [
        min(by_episode[episode], key=lambda row: str(row["record_id"]))
        for episode in sorted(by_episode)
    ][:5]


def _make_trial(record: Mapping[str, Any], mode: str) -> dict[str, Any]:
    unsigned = {
        **_assoc(record),
        "version": VERSION,
        "track": TRACK,
        "panel_track": PANEL_TRACK,
        "mode": mode,
        "method": "eddc_unperturbed_f",
        "kind": "unperturbed_f",
        "replicate": 0,
        "schema_version": TRIAL_SCHEMA,
    }
    unsigned["trial_id"] = digest(unsigned)
    validate_trial(unsigned, mode)
    return unsigned


def plan_for(
    records: Sequence[Mapping[str, Any]], mode: str
) -> list[dict[str, Any]]:
    if mode not in PANEL_MODES:
        raise ValueError("INVALID_PANEL_MODE")
    expected = 100
    if len(records) != expected:
        raise ValueError("PANEL_SELECTION_COUNT")
    ids = [row.get("record_id") for row in records]
    if None in ids or len(ids) != len(set(ids)):
        raise ValueError("PANEL_SELECTION_IDENTITY")
    plan = [_make_trial(record, mode) for record in records]
    if len({row["trial_id"] for row in plan}) != len(plan):
        raise ValueError("PANEL_TRIAL_ID_COLLISION")
    return plan


def validate_trial(trial: Mapping[str, Any], mode: str | None = None) -> bool:
    if not isinstance(trial, Mapping):
        raise ValueError("PANEL_TRIAL_OBJECT_REQUIRED")
    required = (
        *ASSOCIATION_FIELDS,
        "version",
        "track",
        "panel_track",
        "mode",
        "method",
        "kind",
        "replicate",
        "schema_version",
        "trial_id",
    )
    if any(key not in trial for key in required):
        raise ValueError("PANEL_TRIAL_FIELD_MISSING")
    if (
        trial.get("version") != VERSION
        or trial.get("track") != TRACK
        or trial.get("panel_track") != PANEL_TRACK
        or trial.get("schema_version") != TRIAL_SCHEMA
    ):
        raise ValueError("PANEL_TRIAL_SCOPE")
    if trial.get("mode") not in PANEL_MODES or (
        mode is not None and trial.get("mode") != mode
    ):
        raise ValueError("PANEL_TRIAL_MODE")
    if (
        trial.get("method") != "eddc_unperturbed_f"
        or trial.get("kind") != "unperturbed_f"
        or trial.get("replicate") != 0
        or type(trial.get("replicate")) is bool
    ):
        raise ValueError("PANEL_TRIAL_OPERATION")
    if not _plain_int(trial.get("episode")) or not _plain_int(trial.get("step")):
        raise ValueError("PANEL_TRIAL_INTEGER_DOMAIN")
    if not all(isinstance(trial.get(key), str) and trial.get(key) for key in ("record_id", "agent")):
        raise ValueError("PANEL_TRIAL_STRING_DOMAIN")
    expected_id = digest(
        {key: copy.deepcopy(trial[key]) for key in required if key != "trial_id"}
    )
    if trial.get("trial_id") != expected_id:
        raise ValueError("PANEL_TRIAL_ID_HASH")
    return True


def historical_source_certificate(
    record: Mapping[str, Any], root: Path = ROOT
) -> dict[str, Any]:
    """Verify historical F/y association without imposing endpoint equality."""
    payload, source_checks = frozen_endpoint.historical_payload(Path(root), record)
    assoc = _assoc(record)
    view = record.get("historical_decision_view") or {}
    proof = view.get("input_proof") or {}
    checks = {
        "historical_source_files_verified": bool(source_checks)
        and all(value is True for value in source_checks.values()),
        "view_hash_valid": isinstance(view, dict) and valid_hash(view),
        "view_mapped": view.get("status") == "MAPPED",
        "association_bound": view.get("association") == assoc
        and view.get("source_association") == assoc
        and proof.get("association") == assoc,
        "frozen_input_bound": proof.get("f_input") == record.get("frozen_f_input")
        and proof.get("f_input_hash") == digest(record.get("frozen_f_input")),
        "record_input_hash_bound": digest(record.get("frozen_f_input")).split(":", 1)[-1]
        == record.get("input_hash"),
        "historical_y_bound": view.get("raw_y_hash") == digest(record.get("historical_y")),
        "pipeline_payload_bound": isinstance(payload, Mapping)
        and view.get("payload_hash") == digest(payload),
        "historical_mode": proof.get("mode") == "historical",
        "source_identity_verified": proof.get("source_identity_verified") is True,
    }
    failed = sorted(key for key, value in checks.items() if value is not True)
    certificate = {
        "schema_version": SOURCE_SCHEMA,
        "source_mode": "historical",
        "association": assoc,
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "unresolved_fields": failed,
        "source_checks": copy.deepcopy(dict(source_checks)),
        "input_hash": record.get("input_hash"),
        "historical_y_hash": digest(record.get("historical_y")),
        "historical_view_hash": view.get("view_hash"),
        "pipeline_payload_hash": digest(payload) if isinstance(payload, Mapping) else None,
        "evaluation_only": True,
        "model_input_changed": False,
        "formal_allowed": True,
    }
    certificate["certificate_hash"] = digest(certificate)
    return certificate


def observed_source_certificate(
    output: Path,
    record: Mapping[str, Any],
    row: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify the immutable source envelope written by ``execute_f_query``."""
    assoc = _assoc(record)
    output = Path(output).resolve()
    raw_view = row.get("_observed_decision_view")
    view = raw_view if isinstance(raw_view, Mapping) else {}
    raw_proof = view.get("input_proof")
    proof = raw_proof if isinstance(raw_proof, Mapping) else {}
    raw_source = view.get("source")
    source = raw_source if isinstance(raw_source, Mapping) else {}

    # The frozen v2.3 reader assumes these JSON nodes are objects.  Validate
    # that contract before entering it so a tampered list/scalar is recorded
    # as a source-certificate failure, never as an AttributeError/internal
    # validator failure.
    source_error = None
    envelope = None
    if not isinstance(raw_view, Mapping):
        source_error = "OBSERVED_DECISION_VIEW_OBJECT_REQUIRED"
    elif not isinstance(raw_proof, Mapping):
        source_error = "OBSERVED_INPUT_PROOF_OBJECT_REQUIRED"
    elif not isinstance(raw_source, Mapping):
        source_error = "OBSERVED_SOURCE_DESCRIPTOR_OBJECT_REQUIRED"
    else:
        source_path = frozen_endpoint._safe_source_path(
            output, source, output / "decision_sources"
        )
        if source_path is not None and source_path.is_file():
            try:
                envelope = load(source_path)
            except (OSError, ValueError, TypeError):
                source_error = "OBSERVED_SOURCE_ENVELOPE_JSON_INVALID"
            else:
                if not isinstance(envelope, Mapping):
                    source_error = "OBSERVED_SOURCE_ENVELOPE_OBJECT_REQUIRED"

    if source_error is None:
        payload, source_checks = frozen_endpoint.observed_payload(output, row)
    else:
        payload, source_checks = None, {source_error: False}
    rebuilt = None
    try:
        if source_error is not None:
            raise ValueError(source_error)
        if not isinstance(payload, Mapping):
            raise ValueError("OBSERVED_PIPELINE_PAYLOAD_REQUIRED")
        source_path = frozen_endpoint._safe_source_path(
            output, source, output / "decision_sources"
        )
        if source_path is None:
            raise ValueError("OBSERVED_SOURCE_OUTSIDE_DIRECTORY")
        if envelope is None:
            envelope = load(source_path)
        if not isinstance(envelope, Mapping):
            raise ValueError("OBSERVED_SOURCE_ENVELOPE_OBJECT_REQUIRED")
        rebuilt = build_view(
            row.get("observed_y"),
            payload,
            assoc,
            source,
            envelope.get("association"),
            envelope.get("input_proof"),
        )
    except (OSError, ValueError, KeyError, TypeError):
        envelope = None
    checks = {
        "observed_source_file_verified": bool(source_checks)
        and all(value is True for value in source_checks.values()),
        "view_hash_valid": isinstance(view, dict) and valid_hash(view),
        "view_rebuilt_exactly": rebuilt == view,
        "view_mapped": view.get("status") == "MAPPED",
        "association_bound": view.get("association") == assoc
        and view.get("source_association") == assoc
        and proof.get("association") == assoc,
        "trial_id_bound": proof.get("trial_id") == row.get("trial_id"),
        "frozen_input_bound": proof.get("f_input") == record.get("frozen_f_input")
        and proof.get("f_input_hash") == digest(record.get("frozen_f_input")),
        "observed_y_bound": view.get("raw_y_hash") == digest(row.get("observed_y")),
        "pipeline_payload_bound": isinstance(payload, Mapping)
        and payload == row.get("raw_response")
        and view.get("payload_hash") == digest(payload),
        "envelope_loaded": isinstance(envelope, Mapping),
    }
    failed = sorted(key for key, value in checks.items() if value is not True)
    certificate = {
        "schema_version": SOURCE_SCHEMA,
        "source_mode": "observed",
        "association": assoc,
        "trial_id": row.get("trial_id"),
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "unresolved_fields": failed,
        "source_checks": copy.deepcopy(dict(source_checks)),
        "input_hash": record.get("input_hash"),
        "observed_y_hash": digest(row.get("observed_y")),
        "observed_view_hash": view.get("view_hash"),
        "pipeline_payload_hash": digest(payload) if isinstance(payload, Mapping) else None,
        "evaluation_only": True,
        "model_input_changed": False,
        "formal_allowed": True,
    }
    certificate["certificate_hash"] = digest(certificate)
    return certificate


def validate_source_certificate(certificate: Mapping[str, Any], mode: str) -> bool:
    if not isinstance(certificate, Mapping):
        raise ValueError("PANEL_SOURCE_CERTIFICATE_OBJECT_REQUIRED")
    if (
        certificate.get("schema_version") != SOURCE_SCHEMA
        or certificate.get("source_mode") != mode
        or certificate.get("formal_allowed") is not True
    ):
        raise ValueError("PANEL_SOURCE_CERTIFICATE_SCOPE")
    checks = certificate.get("checks")
    if not isinstance(checks, Mapping):
        raise ValueError("PANEL_SOURCE_CERTIFICATE_CHECKS")
    failed = sorted(key for key, value in checks.items() if value is not True)
    if certificate.get("unresolved_fields") != failed:
        raise ValueError("PANEL_SOURCE_CERTIFICATE_DERIVATION")
    if certificate.get("status") != ("PASS" if not failed else "FAIL"):
        raise ValueError("PANEL_SOURCE_CERTIFICATE_STATUS")
    if not _hash_valid(certificate, "certificate_hash"):
        raise ValueError("PANEL_SOURCE_CERTIFICATE_HASH")
    return True


def selection_certificate(
    main_records: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    mode: str,
) -> dict[str, Any]:
    expected = select_records(main_records, mode)
    certificate = {
        "schema_version": SELECTION_SCHEMA,
        "rule": "first-record-id-per-episode-max5" if mode == "panel-smoke" else "full-frozen-main100-manifest-order",
        "mode": mode,
        "full_panel_count": len(main_records),
        "full_panel_hash": digest(list(main_records)),
        "selected_count": len(selected),
        "selected_record_ids": [row.get("record_id") for row in selected],
        "selected_records_hash": digest(list(selected)),
        "selection_exact": list(selected) == expected,
        "output_dependent_selection": False,
        "formal_allowed": True,
    }
    certificate["certificate_hash"] = digest(certificate)
    return certificate


def source_audit_for(
    records: Sequence[Mapping[str, Any]],
    certificates: Sequence[Mapping[str, Any]],
    selection: Mapping[str, Any],
) -> dict[str, Any]:
    statuses = Counter(row.get("status") for row in certificates)
    report = {
        "schema_version": "eddc-action-endpoint-xai-panel-source-audit-v2.4",
        "version": VERSION,
        "mode": selection.get("mode"),
        "record_count": len(records),
        "certificate_count": len(certificates),
        "status_counts": dict(statuses),
        "all_historical_sources_verified": bool(records)
        and len(certificates) == len(records)
        and statuses == Counter({"PASS": len(records)}),
        "selection_certificate_hash": selection.get("certificate_hash"),
        "historical_source_certificates_hash": digest(list(certificates)),
        "model_output_used_for_selection": False,
        "API_called": False,
        "formal_allowed": True,
    }
    report["status"] = (
        "PASS" if report["all_historical_sources_verified"] else "FAIL"
    )
    report["audit_hash"] = digest(report)
    return report


def prepare(mode: str, root: Path = ROOT) -> dict[str, Any]:
    """Reconstruct and certify the panel without creating a backend."""
    root = Path(root).resolve()
    panels, reference_certificates, reference_report = frozen_references.audit(root)
    main = panels.get("main") or []
    selected = select_records(main, mode)
    plan = plan_for(selected, mode)
    historical = [historical_source_certificate(row, root) for row in selected]
    selection = selection_certificate(main, selected, mode)
    source_audit = source_audit_for(selected, historical, selection)
    cert_index = {row["record_id"]: row for row in reference_certificates.get("main", [])}
    native_reference_certificates = [cert_index[row["record_id"]] for row in selected]
    return {
        "mode": mode,
        "records": selected,
        "plan": plan,
        "historical_source_certificates": historical,
        "selection_certificate": selection,
        "source_audit": source_audit,
        # Reference eligibility is descriptive only for this all-record panel.
        "native_reference_certificates": native_reference_certificates,
        "reference_audit": reference_report,
        "identity_fields": {
            "records_hash": digest(selected),
            "plan_hash": digest(plan),
            "historical_source_certificates_hash": digest(historical),
            "selection_certificate_hash": selection["certificate_hash"],
            "source_audit_hash": source_audit["audit_hash"],
            "reference_audit_hash": digest(reference_report),
            "reference_coverage": reference_report.get("panel_statistics"),
            "original_native_readiness": reference_report.get("original_native_readiness"),
        },
    }


def _identity_checks(
    identity: Mapping[str, Any],
    mode: str,
    records: Sequence[Mapping[str, Any]],
    plan: Sequence[Mapping[str, Any]],
    certificates: Sequence[Mapping[str, Any]],
) -> dict[str, bool]:
    binding = identity.get("binding")
    policy = identity.get("budget_policy")
    return {
        "identity_object": isinstance(identity, Mapping),
        "version": identity.get("version") == VERSION,
        "track": identity.get("track") == TRACK,
        "mode": identity.get("mode") == mode,
        "selection_mode": identity.get("selection_mode") == mode,
        "binding": isinstance(binding, Mapping)
        and bool(binding)
        and identity.get("implementation_identity_hash") == digest(binding),
        "budget_policy": isinstance(policy, Mapping) and bool(policy),
        "records_hash": identity.get("records_hash") == digest(list(records)),
        "plan_hash": identity.get("plan_hash") == digest(list(plan)),
        "historical_source_certificates_hash": identity.get("historical_source_certificates_hash")
        == digest(list(certificates)),
        "source_audit_hash": isinstance(identity.get("source_audit_hash"), str)
        and bool(identity.get("source_audit_hash")),
        "formal_permitted": identity.get("formal_allowed") is True,
        "mock_domain": type(identity.get("mock_only")) is bool,
    }


def validate_run_inputs(
    records: Sequence[Mapping[str, Any]],
    certificates: Sequence[Mapping[str, Any]],
    identity: Mapping[str, Any],
    plan: Sequence[Mapping[str, Any]],
    root: Path = ROOT,
) -> dict[str, Any]:
    """Bind an execution to the exact frozen panel selected by ``prepare``."""
    mode = identity.get("mode") if isinstance(identity, Mapping) else None
    if mode not in PANEL_MODES:
        raise ValueError("PANEL_IDENTITY_MODE")
    expected = prepare(mode, root)
    if list(records) != expected["records"]:
        raise ValueError("PANEL_FROZEN_SELECTION_MISMATCH")
    if list(plan) != expected["plan"]:
        raise ValueError("PANEL_PLAN_CHANGED")
    if list(certificates) != expected["historical_source_certificates"]:
        raise ValueError("PANEL_HISTORICAL_SOURCE_SET_MISMATCH")
    record_ids = [row.get("record_id") for row in records]
    cert_ids = [(row.get("association") or {}).get("record_id") for row in certificates]
    if cert_ids != record_ids:
        raise ValueError("PANEL_HISTORICAL_CERTIFICATE_ASSOCIATION")
    for certificate in certificates:
        validate_source_certificate(certificate, "historical")
        if certificate.get("status") != "PASS":
            raise ValueError("PANEL_HISTORICAL_SOURCE_NOT_VERIFIED")
    checks = _identity_checks(identity, mode, records, plan, certificates)
    checks.update(
        analysis_contract=identity.get("analysis_contract") == ANALYSIS_CONTRACT,
        selection_certificate_hash=identity.get("selection_certificate_hash")
        == expected["selection_certificate"]["certificate_hash"],
        source_audit_hash=identity.get("source_audit_hash")
        == expected["source_audit"]["audit_hash"],
        reference_audit_hash=identity.get("reference_audit_hash")
        == digest(expected["reference_audit"]),
        source_audit_pass=expected["source_audit"]["status"] == "PASS",
    )
    failed = sorted(key for key, value in checks.items() if value is not True)
    if failed:
        raise ValueError("PANEL_IDENTITY_INVALID:" + ",".join(failed))
    return expected

def zero_call_proof(row: Mapping[str, Any]) -> dict[str, Any]:
    cost = row.get("cost") if isinstance(row.get("cost"), Mapping) else {}
    zero = cost.get("api_attempts") == 0 and type(cost.get("api_attempts")) is int
    if not zero:
        proof = {
            "status": "NOT_APPLICABLE",
            "claimed_zero_api_attempts": False,
            "checks": {},
        }
        proof["proof_hash"] = digest(proof)
        return proof
    payload = row.get("raw_response") if isinstance(row.get("raw_response"), Mapping) else {}
    checks = {
        "result_valid": row.get("status") == "VALID",
        "cost_usage_recorded": cost.get("usage_status") == "RECORDED",
        "no_trace_events": row.get("trace") == [],
        "audit_not_attempted": payload.get("audit_attempted") is False,
        "audit_not_executed": payload.get("audit_executed") is False,
        "decision_present": payload.get("decision") in ("approve", "downgrade", "veto"),
        "final_action_present": payload.get("final_action") is not None,
        "no_fallback": payload.get("fallback_reason") is None,
    }
    proof = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "claimed_zero_api_attempts": True,
        "checks": checks,
    }
    proof["proof_hash"] = digest(proof)
    return proof


def validate_result(row: Mapping[str, Any], mode: str | None = None) -> bool:
    validate_trial(row, mode)
    required = (
        "result_schema_version",
        "result_hash",
        "run_identity_hash",
        "source_input_hash",
        "transformed_input_hash",
        "historical_y",
        "historical_decision_view_hash",
        "historical_source_certificate_hash",
        "executed_F",
        "status",
        "observed_y",
        "_observed_decision_view",
        "raw_response",
        "adapted_explanation",
        "trace",
        "all_stage_attempts",
        "unique_accepted_stage_outputs",
        "cost",
        "endpoint_comparison",
        "observed_source_certificate",
        "zero_call_proof",
        "technical_success",
    )
    if any(key not in row for key in required):
        raise ValueError("PANEL_RESULT_FIELD_MISSING")
    if row.get("result_schema_version") != RESULT_SCHEMA:
        raise ValueError("PANEL_RESULT_SCHEMA")
    if row.get("executed_F") is not True or type(row.get("technical_success")) is not bool:
        raise ValueError("PANEL_RESULT_EXECUTION_DOMAIN")
    if row.get("status") not in {
        "VALID",
        "FAILED_BACKEND",
        "FAILED_SCHEMA",
        "FAILED_IDENTITY",
    }:
        raise ValueError("PANEL_RESULT_STATUS")
    adapted = row.get("adapted_explanation")
    if row.get("status") == "VALID" and not isinstance(adapted, Mapping):
        raise ValueError("PANEL_ADAPTED_EXPLANATION_REQUIRED")
    if (
        row.get("status") != "VALID"
        and adapted is not None
        and not isinstance(adapted, Mapping)
    ):
        raise ValueError("PANEL_ADAPTED_EXPLANATION_DOMAIN")
    certificate = row.get("observed_source_certificate")
    validate_source_certificate(certificate, "observed")
    comparison = row.get("endpoint_comparison")
    if not isinstance(comparison, Mapping):
        raise ValueError("PANEL_RESULT_COMPARISON")
    proof = row.get("zero_call_proof")
    if not isinstance(proof, Mapping) or not _hash_valid(proof, "proof_hash"):
        raise ValueError("PANEL_ZERO_CALL_PROOF_HASH")
    if not _hash_valid(row, "result_hash"):
        raise ValueError("PANEL_RESULT_HASH")
    return True


def _attempts_for_trial(
    row: Mapping[str, Any], attempts: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    trial_id = row.get("trial_id")
    starts = [
        item
        for item in attempts
        if item.get("event") == "api_attempt_started" and item.get("trial_id") == trial_id
    ]
    usage_rows = [
        item
        for item in attempts
        if item.get("event") == "api_usage" and item.get("trial_id") == trial_id
    ]
    start_ids = [item.get("global_api_attempt") for item in starts]
    usage_ids = [item.get("global_api_attempt") for item in usage_rows]
    cost = row.get("cost") if isinstance(row.get("cost"), Mapping) else {}
    expected_association = {
        **_assoc(row),
        "version": VERSION,
        "track": TRACK,
        "mode": row.get("mode"),
        "method": row.get("method"),
        "kind": row.get("kind"),
        "replicate": row.get("replicate"),
    }
    checks = {
        "unique_attempt_ids": None not in start_ids
        and len(start_ids) == len(set(start_ids)),
        "start_usage_pairing": Counter(start_ids) == Counter(usage_ids),
        "attempt_association": all(
            all(item.get(key) == value for key, value in expected_association.items())
            for item in starts + usage_rows
        ),
        "cost_attempt_count": type(cost.get("api_attempts")) is int
        and cost.get("api_attempts") == len(starts),
        "usage_complete": all(item.get("usage_status") == "RECORDED" for item in usage_rows),
        "cost_usage_recorded": cost.get("usage_status") == "RECORDED",
        "prompt_tokens_bound": type(cost.get("prompt_tokens")) is int
        and cost.get("prompt_tokens") == sum(item.get("prompt_tokens") or 0 for item in usage_rows),
        "completion_tokens_bound": type(cost.get("completion_tokens")) is int
        and cost.get("completion_tokens")
        == sum(item.get("completion_tokens") or 0 for item in usage_rows),
    }
    if not starts:
        checks["zero_call_route"] = (row.get("zero_call_proof") or {}).get("status") == "PASS"
    else:
        checks["zero_call_route"] = (row.get("zero_call_proof") or {}).get("status") == "NOT_APPLICABLE"
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "api_attempts": len(starts),
        "prompt_tokens": sum(item.get("prompt_tokens") or 0 for item in usage_rows),
        "completion_tokens": sum(item.get("completion_tokens") or 0 for item in usage_rows),
    }


def _technical_success(
    row: Mapping[str, Any], attempts: Sequence[Mapping[str, Any]] | None = None
) -> bool:
    certificate = row.get("observed_source_certificate") or {}
    comparison = row.get("endpoint_comparison") or {}
    basic = bool(
        row.get("status") == "VALID"
        and row.get("executed_F") is True
        and isinstance(row.get("observed_y"), Mapping)
        and certificate.get("status") == "PASS"
        and comparison.get("decision_measurable") is True
        and (row.get("cost") or {}).get("usage_status") == "RECORDED"
        and (
            (row.get("zero_call_proof") or {}).get("status") == "PASS"
            or (row.get("zero_call_proof") or {}).get("status") == "NOT_APPLICABLE"
        )
    )
    if attempts is not None:
        basic = basic and _attempts_for_trial(row, attempts)["status"] == "PASS"
    return basic


def _finish_result(row: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(row))
    result["result_schema_version"] = RESULT_SCHEMA
    result.pop("result_hash", None)
    result["result_hash"] = digest(result)
    validate_result(result)
    return result


def summary_for(
    results: Sequence[Mapping[str, Any]],
    plan: Sequence[Mapping[str, Any]],
    attempts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    expected = {row["trial_id"] for row in plan}
    result_ids = [row.get("trial_id") for row in results]
    actual = set(result_ids)
    duplicate = sorted(
        trial_id
        for trial_id, count in Counter(result_ids).items()
        if trial_id is not None and count > 1
    )
    missing = sorted(expected - actual)
    foreign = sorted(trial_id for trial_id in actual - expected if trial_id is not None)
    usage = summarize_attempts(list(attempts))
    attempt_audits = {
        row.get("trial_id"): _attempts_for_trial(row, attempts)
        for row in results
        if row.get("trial_id") in expected
    }
    action = Counter()
    control = Counter()
    disposition = Counter()
    strict = Counter()
    # JSON object keys are strings. Build the persisted representation with
    # string keys up front so an independent read/recompute round trip remains
    # exact instead of coercing ``int`` keys only when writing the file.
    by_episode: dict[str, dict[str, Any]] = {}
    for row in results:
        comparison = row.get("endpoint_comparison") or {}
        for target, key in (
            (action, "action_equivalence"),
            (control, "control_decision_equivalence"),
            (disposition, "disposition_equivalence"),
            (strict, "strict_decision_equivalence"),
        ):
            item = comparison.get(key) or {}
            equivalent = item.get("equivalent")
            target[
                "EQUIVALENT" if equivalent is True else "DIFFERENT" if equivalent is False else "UNMAPPABLE"
            ] += 1
    for episode in sorted({row.get("episode") for row in plan}):
        group = [row for row in results if row.get("episode") == episode]
        by_episode[str(int(episode))] = {
            "planned": sum(row.get("episode") == episode for row in plan),
            "terminal": len(group),
            "technical_success": sum(_technical_success(row, attempts) for row in group),
            "status_counts": dict(Counter(row.get("status") for row in group)),
            "action_different": sum(
                ((row.get("endpoint_comparison") or {}).get("action_equivalence") or {}).get("equivalent") is False
                for row in group
            ),
            "control_decision_different": sum(
                ((row.get("endpoint_comparison") or {}).get("control_decision_equivalence") or {}).get("equivalent") is False
                for row in group
            ),
            "disposition_different": sum(
                ((row.get("endpoint_comparison") or {}).get("disposition_equivalence") or {}).get("equivalent") is False
                for row in group
            ),
        }
    technical = [row for row in results if _technical_success(row, attempts)]
    clean_identity = bool(
        None not in result_ids
        and not duplicate
        and not missing
        and not foreign
        and len(results) == len(plan)
    )
    attempt_identity_ok = bool(
        not usage.get("identity_errors")
        and not usage.get("foreign_attempt_ids")
        and not any((usage.get("duplicate_attempt_ids") or {}).values())
        and all(item["status"] == "PASS" for item in attempt_audits.values())
    )
    technical_complete = bool(
        plan
        and clean_identity
        and len(technical) == len(plan)
        and usage.get("usage_status") == "RECORDED"
        and attempt_identity_ok
    )
    summary = {
        "schema_version": SUMMARY_SCHEMA,
        "version": VERSION,
        "panel_track": PANEL_TRACK,
        "mode": plan[0].get("mode") if plan else None,
        "planned_records": len(plan),
        "terminal_records": len(actual & expected),
        "missing_trial_ids": missing,
        "duplicate_trial_ids": duplicate,
        "foreign_trial_ids": foreign,
        "null_trial_id_count": sum(item is None for item in result_ids),
        "status_counts": dict(Counter(row.get("status") for row in results)),
        "technical_success_count": len(technical),
        "technical_failure_count": len(results) - len(technical),
        "zero_api_record_count": sum(
            (row.get("cost") or {}).get("api_attempts") == 0 for row in results
        ),
        "source_failure_count": sum(
            (row.get("observed_source_certificate") or {}).get("status") != "PASS"
            for row in results
        ),
        "attempt_failure_count": sum(
            item["status"] != "PASS" for item in attempt_audits.values()
        ),
        "action_equivalence_counts": dict(action),
        "control_decision_equivalence_counts": dict(control),
        "disposition_equivalence_counts": dict(disposition),
        "strict_decision_equivalence_counts": dict(strict),
        "disposition_difference_count": disposition.get("DIFFERENT", 0),
        "by_episode": by_episode,
        "usage": usage,
        "clean_trial_identity": clean_identity,
        "attempt_identity_complete": attempt_identity_ok,
        "technical_complete": technical_complete,
        "panel_success": technical_complete,
        "action_endpoint_readiness": None,
        "exploratory_success": None,
        "warning": WARNING,
        "formal_allowed": True,
    }
    summary["summary_hash"] = digest(summary)
    return summary


def metrics_for(
    results: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    episodes = []
    for episode in sorted({row.get("episode") for row in plan}):
        group = [row for row in results if row.get("episode") == episode]
        episodes.append(
            {
                "episode": episode,
                "planned": sum(row.get("episode") == episode for row in plan),
                "terminal": len(group),
                "action_equivalent": sum(
                    ((row.get("endpoint_comparison") or {}).get("action_equivalence") or {}).get("equivalent") is True
                    for row in group
                ),
                "action_different": sum(
                    ((row.get("endpoint_comparison") or {}).get("action_equivalence") or {}).get("equivalent") is False
                    for row in group
                ),
                "control_decision_different": sum(
                    ((row.get("endpoint_comparison") or {}).get("control_decision_equivalence") or {}).get("equivalent") is False
                    for row in group
                ),
                "disposition_different": sum(
                    ((row.get("endpoint_comparison") or {}).get("disposition_equivalence") or {}).get("equivalent") is False
                    for row in group
                ),
                "strict_decision_different": sum(
                    ((row.get("endpoint_comparison") or {}).get("strict_decision_equivalence") or {}).get("equivalent") is False
                    for row in group
                ),
            }
        )
    metrics = {
        "schema_version": METRICS_SCHEMA,
        "version": VERSION,
        "scope": "UNPERTURBED_FROZEN_MAIN100_EXPLANATION_PANEL",
        "independent_unit": "episode",
        "episode_descriptions": episodes,
        "significance_tests": "NOT_PERFORMED",
        "ranking": "NOT_PERFORMED",
        "deletion_effects": "NOT_PERFORMED",
        "formal_allowed": True,
    }
    metrics["metrics_hash"] = digest(metrics)
    return metrics


def _make_ledger(
    ledger_factory: Callable[..., Any] | None,
    output: Path,
    identity: Mapping[str, Any],
) -> Any:
    if ledger_factory is None:
        from .budget import create_attempt_ledger

        ledger_factory = create_attempt_ledger
    return ledger_factory(
        path=output / "attempts.jsonl",
        stage=identity["mode"],
        identity=identity,
        max_api_attempts=None,
        max_total_tokens=None,
        version=VERSION,
    )


def execute(
    output: Path,
    records: Sequence[Mapping[str, Any]],
    historical_source_certificates: Sequence[Mapping[str, Any]],
    identity: Mapping[str, Any],
    pipeline_factory: Callable[[Callable[[dict[str, Any]], None]], Any],
    ledger_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run one fresh, unperturbed F per record and never apply its action."""
    output = Path(output)
    mode = identity.get("mode") if isinstance(identity, Mapping) else None
    plan = plan_for(records, mode)
    prepared = validate_run_inputs(
        records, historical_source_certificates, identity, plan, ROOT
    )
    assert_fresh(output)
    output.mkdir(parents=True)
    for name, rows in (
        ("records", records),
        ("historical_source_certificates", historical_source_certificates),
        ("trial_plan", plan),
        ("trial_plan.lock", plan),
    ):
        from eddc_fixed_decision_xai import core as legacy_core

        legacy_core.write_jsonl(output / (name + ".jsonl"), rows)
    write(output / "run_identity.json", identity)
    write(output / "selection_certificate.json", prepared["selection_certificate"])
    write(output / "source_audit.json", prepared["source_audit"])
    write(output / "reference_audit.json", prepared["reference_audit"])
    for name in ("results",):
        from eddc_fixed_decision_xai import core as legacy_core

        legacy_core.write_jsonl(output / (name + ".jsonl"), [])
    ledger = _make_ledger(ledger_factory, output, identity)
    if not (output / "attempts.jsonl").exists():
        from eddc_fixed_decision_xai import core as legacy_core

        legacy_core.write_jsonl(output / "attempts.jsonl", [])
    by_record = {row["record_id"]: row for row in records}
    by_certificate = {
        row["association"]["record_id"]: row
        for row in historical_source_certificates
    }
    results: list[dict[str, Any]] = []
    run_status = "running"
    stop_reason = None
    write(
        output / "run_manifest.json",
        {
            "version": VERSION,
            "mode": mode,
            "run_status": run_status,
            "run_identity_hash": digest(identity),
            "formal_allowed": True,
        },
    )
    try:
        for trial in plan:
            record = by_record[trial["record_id"]]
            certificate = by_certificate[trial["record_id"]]
            base = {
                **copy.deepcopy(trial),
                "run_identity_hash": digest(identity),
                "source_input_hash": record["input_hash"],
                "transformed_input_hash": digest(record["frozen_f_input"]),
                "historical_y": copy.deepcopy(record["historical_y"]),
                "historical_decision_view_hash": record["historical_decision_view"]["view_hash"],
                "historical_source_certificate_hash": certificate["certificate_hash"],
                "executed_F": True,
            }
            attempt_before = ledger.api_attempts
            payload = legacy_runner.execute_f_query(
                record,
                record["frozen_f_input"],
                pipeline_factory,
                ledger,
                trial,
            )
            from .budget import mark_unknown_usage
            payload = mark_unknown_usage(payload, ledger, attempt_before)
            if not isinstance(payload, Mapping):
                raise PanelIntegrityError("PANEL_RESULT_PAYLOAD_NOT_OBJECT")
            collisions = set(base).intersection(payload)
            if collisions:
                raise PanelIntegrityError("PANEL_RESULT_RESERVED_FIELD_COLLISION")
            row = {**base, **copy.deepcopy(dict(payload))}
            for field, default in (
                ("observed_y", None),
                ("_observed_decision_view", None),
                ("raw_response", None),
                ("adapted_explanation", None),
                ("trace", []),
                ("cost", {}),
            ):
                row.setdefault(field, copy.deepcopy(default))
            stage_attempts, accepted_outputs = _stage_trace(row.get("trace"))
            row["all_stage_attempts"] = stage_attempts
            row["unique_accepted_stage_outputs"] = accepted_outputs
            row["endpoint_comparison"] = frozen_endpoint.compare_result(record, row)
            row["observed_source_certificate"] = observed_source_certificate(
                output, record, row
            )
            row["zero_call_proof"] = zero_call_proof(row)
            row["technical_success"] = _technical_success(row)
            row = _finish_result(row)
            results.append(row)
            legacy_runner.append_jsonl(output / "results.jsonl", row)
            ledger.pause_after_connection_streak()
        run_status = "completed"
    except legacy_runner.BudgetStopped:
        run_status, stop_reason = "budget_stopped", "BUDGET_OR_USAGE_LIMIT"
    except legacy_runner.BackendUnavailable:
        run_status, stop_reason = "backend_unavailable", "THREE_CONNECTION_ERRORS"
    except PanelIntegrityError as exc:
        run_status, stop_reason = "internal_error", str(exc)
    except Exception as exc:  # persist a diagnosable, redacted terminal state
        run_status, stop_reason = "internal_error", _safe_error_code(exc)
    attempts = read_objects(output / "attempts.jsonl")
    summary = summary_for(results, plan, attempts)
    complete = bool(run_status == "completed" and summary["technical_complete"])
    if run_status == "completed" and not complete:
        run_status = "completed_with_failures"
    manifest = {
        "version": VERSION,
        "mode": mode,
        "run_status": run_status,
        "experiment_complete": complete,
        "stop_reason": stop_reason,
        "run_identity_hash": digest(identity),
        "run_identity": copy.deepcopy(dict(identity)),
        "records_planned": len(plan),
        "records_terminal": summary["terminal_records"],
        "action_applied": False,
        "cyborg_connected": False,
        "formal_allowed": True,
        "warning": WARNING,
    }
    summary["warning"] = WARNING
    summary.pop("summary_hash", None)
    summary["summary_hash"] = digest(summary)
    write(output / "summary.json", summary)
    write(output / "metrics.json", metrics_for(results, plan))
    write(output / "run_manifest.json", manifest)
    return manifest


__all__ = [
    "PANEL_MODES",
    "PANEL_TRACK",
    "execute",
    "historical_source_certificate",
    "metrics_for",
    "observed_source_certificate",
    "plan_for",
    "prepare",
    "select_records",
    "selection_certificate",
    "source_audit_for",
    "summary_for",
    "validate_result",
    "validate_run_inputs",
    "validate_source_certificate",
    "validate_trial",
    "zero_call_proof",
]
