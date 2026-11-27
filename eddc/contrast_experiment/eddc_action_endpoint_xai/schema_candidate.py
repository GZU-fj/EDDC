"""Fail-closed schemas and canonical hashes for persisted v2.3 objects.

Every persisted object is validated at generation and again by the independent
validator. Python ``bool`` is rejected for integer/effect fields even though it
is an ``int`` subclass.
"""
from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Mapping, Sequence

from eddc_fixed_decision_xai.provenance_v2_1_2 import valid_hash

from .common import ENDPOINT_RULE, REFERENCE_RULE, TRACK, VERSION, core, digest

SCHEMAS = {
    "identity": "eddc-action-endpoint-xai-identity-v2.3",
    "trial": "eddc-action-endpoint-xai-trial-v2.3",
    "result": "eddc-action-endpoint-xai-result-v2.3",
    "retention_certificate": "eddc-action-endpoint-xai-retention-certificate-v2.3",
    "summary": "eddc-action-endpoint-xai-summary-v2.3",
    "metrics": "eddc-action-endpoint-xai-metrics-v2.3",
    "validation": "eddc-action-endpoint-xai-validation-v2.3",
    "receipt": "eddc-action-endpoint-xai-preflight-receipt-v2.3",
}

TRIAL_FIELDS = (
    "record_id", "episode", "step", "agent", "version", "track",
    "method", "kind", "replicate", "schema_version",
)
EFFECT_FIELDS = (
    "effect", "action_effect", "control_decision_effect",
    "disposition_effect", "strict_decision_effect",
)
VALIDATION_CORE_FIELDS = (
    "version", "status", "exit_code", "structural_pass", "technical_complete",
    "action_endpoint_readiness", "strict_decision_consistency",
    "disposition_difference_count", "reference_coverage",
    "exploratory_success", "original_native_readiness", "formal_allowed",
    "errors", "metrics_status",
)
V23_FAILURE_STATUSES = frozenset(core.FAILURE_STATUSES) | frozenset({"BLOCKED", "UNMAPPABLE"})
V23_TERMINAL_STATUSES = frozenset(core.TERMINAL_STATUSES) | frozenset({"BLOCKED"})


def require_mapping(value, code="OBJECT_REQUIRED"):
    if not isinstance(value, Mapping):
        raise ValueError(code)
    return value


def _plain_int(value) -> bool:
    return type(value) is int


def _association(value: Mapping) -> dict:
    return {key: value.get(key) for key in ("record_id", "episode", "step", "agent")}


def _hash_without(value: Mapping, field: str) -> str:
    return digest({key: copy.deepcopy(item) for key, item in value.items() if key != field})


def _require_canonical_hash(value: Mapping, field: str, code: str) -> None:
    if value.get(field) != _hash_without(value, field):
        raise ValueError(code)


def with_identity_schema(value):
    value = copy.deepcopy(dict(require_mapping(value, "IDENTITY_OBJECT_REQUIRED")))
    present = value.get("schema_version")
    if present not in (None, SCHEMAS["identity"]):
        raise ValueError("IDENTITY_SCHEMA_VERSION")
    value["schema_version"] = SCHEMAS["identity"]
    validate_identity(value)
    return value


def validate_identity(value):
    value = require_mapping(value, "IDENTITY_OBJECT_REQUIRED")
    required = (
        "schema_version", "version", "track", "mode", "selection_mode",
        "implementation_revision", "binding", "implementation_identity_hash",
        "records_hash", "certificates_hash", "historical_retention_certificates_hash",
        "plan_hash", "budget_limits", "reference_coverage",
        "original_native_readiness", "imports_hash", "mock_only", "formal_allowed",
    )
    if any(key not in value for key in required):
        raise ValueError("IDENTITY_REQUIRED_FIELD_MISSING")
    if value["schema_version"] != SCHEMAS["identity"]:
        raise ValueError("IDENTITY_SCHEMA_VERSION")
    if value["version"] != VERSION or value["track"] != TRACK or value.get("formal_allowed") is not False:
        raise ValueError("IDENTITY_VERSION_OR_SCOPE")
    if value.get("mode") not in ("smoke", "exploratory"):
        raise ValueError("IDENTITY_MODE")
    if value.get("selection_mode") != value.get("mode"):
        raise ValueError("IDENTITY_SELECTION_MODE")
    if value.get("implementation_revision") not in ("base", "rev2"):
        raise ValueError("IDENTITY_IMPLEMENTATION_REVISION")
    binding = require_mapping(value.get("binding"), "IDENTITY_BINDING_OBJECT_REQUIRED")
    if not binding or value.get("implementation_identity_hash") != digest(binding):
        raise ValueError("IDENTITY_IMPLEMENTATION_BINDING")
    if type(value.get("mock_only")) is not bool:
        raise ValueError("IDENTITY_MOCK_DOMAIN")
    if not isinstance(value.get("imports_hash"), str) or not value["imports_hash"]:
        raise ValueError("IDENTITY_IMPORTS_HASH")
    require_mapping(value.get("reference_coverage"), "IDENTITY_REFERENCE_COVERAGE_REQUIRED")
    require_mapping(value.get("original_native_readiness"), "IDENTITY_NATIVE_READINESS_REQUIRED")
    limits = require_mapping(value.get("budget_limits"), "IDENTITY_BUDGET_OBJECT_REQUIRED")
    if set(limits) != {"max_api_attempts", "max_total_tokens"} or any(
        not _plain_int(item) or item <= 0 for item in limits.values()
    ):
        raise ValueError("IDENTITY_BUDGET_DOMAIN")
    if value.get("mock_only") is False:
        if binding.get("version") != VERSION or binding.get("track") != TRACK:
            raise ValueError("IDENTITY_LIVE_BINDING_SCOPE")
        cumulative = require_mapping(
            value.get("cumulative_budget"), "IDENTITY_CUMULATIVE_BUDGET_REQUIRED"
        )
        source_gate = require_mapping(
            value.get("source_prerequisite_gate"),
            "IDENTITY_SOURCE_PREREQUISITE_REQUIRED",
        )
        gate_unsigned = dict(source_gate)
        gate_hash = gate_unsigned.pop("gate_hash", None)
        if (
            cumulative.get("stage") != value.get("mode")
            or source_gate.get("status") != "PASS"
            or gate_hash != digest(gate_unsigned)
            or value.get("credential_available") is not True
            or not isinstance(value.get("preflight_receipt_source"), str)
            or not value.get("preflight_receipt_source")
            or not isinstance(value.get("preflight_receipt_hash"), str)
            or not value.get("preflight_receipt_hash")
        ):
            raise ValueError("IDENTITY_LIVE_EXECUTION_BINDING")
        if value.get("mode") == "exploratory":
            smoke_gate = require_mapping(
                value.get("real_smoke_control_attempt_gate"),
                "IDENTITY_REAL_SMOKE_GATE_REQUIRED",
            )
            smoke_unsigned = dict(smoke_gate)
            smoke_hash = smoke_unsigned.pop("gate_hash", None)
            if smoke_gate.get("status") != "PASS" or smoke_hash != digest(smoke_unsigned):
                raise ValueError("IDENTITY_REAL_SMOKE_GATE_INVALID")
    return True


def make_trial(value):
    value = copy.deepcopy(dict(require_mapping(value, "TRIAL_OBJECT_REQUIRED")))
    if "trial_id" in value:
        raise ValueError("TRIAL_ID_PREEXISTS")
    value["schema_version"] = SCHEMAS["trial"]
    value["trial_id"] = digest({key: value.get(key) for key in TRIAL_FIELDS})
    validate_trial(value)
    return value


def validate_trial(value):
    value = require_mapping(value, "TRIAL_OBJECT_REQUIRED")
    required = ("trial_id", *TRIAL_FIELDS)
    if any(key not in value for key in required):
        raise ValueError("TRIAL_REQUIRED_FIELD_MISSING")
    if value["schema_version"] != SCHEMAS["trial"]:
        raise ValueError("TRIAL_SCHEMA_VERSION")
    if value["version"] != VERSION or value["track"] != TRACK:
        raise ValueError("TRIAL_VERSION_OR_SCOPE")
    if not _plain_int(value["episode"]) or not _plain_int(value["step"]) or not _plain_int(value["replicate"]):
        raise ValueError("TRIAL_INTEGER_DOMAIN")
    if not all(isinstance(value[key], str) and value[key] for key in ("record_id", "agent")):
        raise ValueError("TRIAL_IDENTITY_DOMAIN")
    method, kind, replicate = value["method"], value["kind"], value["replicate"]
    legal = (
        (method == "shared_f_control" and kind == "baseline" and replicate == 0)
        or (method == "shared_f_control" and kind == "control" and replicate == 1)
        or (method == core.METHOD_POSTHOC and kind == "posthoc" and replicate == 0)
        or (method in (core.METHOD_NATIVE, core.METHOD_POSTHOC) and kind == "delete" and replicate == 0)
        or (method in (core.METHOD_NATIVE, core.METHOD_POSTHOC) and kind == "random_delete" and replicate in (0, 1, 2))
    )
    if not legal:
        raise ValueError("TRIAL_SLOT_DOMAIN")
    expected_id = digest({key: value.get(key) for key in TRIAL_FIELDS})
    if value["trial_id"] != expected_id:
        raise ValueError("TRIAL_ID_HASH")
    return True


def finalize_result(value):
    value = copy.deepcopy(dict(require_mapping(value, "RESULT_OBJECT_REQUIRED")))
    value["result_schema_version"] = SCHEMAS["result"]
    value.pop("result_hash", None)
    value["result_hash"] = digest(value)
    validate_result(value)
    return value


def validate_result(value):
    value = require_mapping(value, "RESULT_OBJECT_REQUIRED")
    validate_trial(value)
    required = (
        "result_schema_version", "result_hash", "status", "executed_F",
        "source_input_hash", "transformed_input_hash", *EFFECT_FIELDS,
    )
    if any(key not in value for key in required):
        raise ValueError("RESULT_REQUIRED_FIELD_MISSING")
    if value["result_schema_version"] != SCHEMAS["result"]:
        raise ValueError("RESULT_SCHEMA_VERSION")
    if value["status"] not in V23_TERMINAL_STATUSES:
        raise ValueError("RESULT_STATUS_DOMAIN")
    if type(value["executed_F"]) is not bool:
        raise ValueError("RESULT_EXECUTED_F_DOMAIN")
    for field in EFFECT_FIELDS:
        if value[field] is not None and (not _plain_int(value[field]) or value[field] not in (0, 1)):
            raise ValueError("RESULT_EFFECT_DOMAIN")
    if value.get("effect") != value.get("action_effect"):
        raise ValueError("RESULT_LEGACY_EFFECT_DOMAIN")
    perturbation = value.get("kind") in ("delete", "random_delete")
    f_slot = value.get("kind") != "posthoc"
    if not perturbation and any(value.get(field) is not None for field in EFFECT_FIELDS):
        raise ValueError("RESULT_EFFECT_ON_NONPERTURBATION")
    if value.get("kind") == "posthoc" and value["executed_F"]:
        raise ValueError("POSTHOC_MARKED_EXECUTED_F")
    if value.get("status") == core.VALID and f_slot:
        if value["executed_F"] is not True or not isinstance(value.get("observed_y"), Mapping) or not isinstance(value.get("_observed_decision_view"), Mapping):
            raise ValueError("VALID_F_RESULT_INCOMPLETE")
    if perturbation and value.get("status") == core.VALID:
        if not _plain_int(value.get("k")) or value["k"] <= 0:
            raise ValueError("VALID_PERTURBATION_K")
        if any(value.get(field) not in (0, 1) or type(value.get(field)) is bool for field in EFFECT_FIELDS):
            raise ValueError("VALID_PERTURBATION_EFFECT_INCOMPLETE")
    if value.get("status") != core.VALID and any(value.get(field) is not None for field in EFFECT_FIELDS):
        raise ValueError("INVALID_RESULT_MEASURED")
    _require_canonical_hash(value, "result_hash", "RESULT_HASH")
    return True


def validate_retention_certificate(value):
    value = require_mapping(value, "RETENTION_CERTIFICATE_OBJECT_REQUIRED")
    required = (
        "schema_version", "rule_version", "mode", "association", "status",
        "checks", "unresolved_fields", "certificate_hash",
    )
    if any(key not in value for key in required):
        raise ValueError("RETENTION_CERTIFICATE_REQUIRED_FIELD_MISSING")
    if (
        value["schema_version"] != SCHEMAS["retention_certificate"]
        or value["rule_version"] != ENDPOINT_RULE
        or value["mode"] not in ("historical", "observed")
    ):
        raise ValueError("RETENTION_CERTIFICATE_RULE_OR_MODE")
    if value["status"] not in ("PASS", "FAIL") or value.get("formal_allowed") is not False:
        raise ValueError("RETENTION_CERTIFICATE_STATUS")
    checks = require_mapping(value["checks"], "RETENTION_CERTIFICATE_CHECKS")
    failed = sorted(key for key, item in checks.items() if item is not True)
    if value["unresolved_fields"] != failed or value["status"] != ("PASS" if not failed else "FAIL"):
        raise ValueError("RETENTION_CERTIFICATE_DERIVATION")
    _require_canonical_hash(value, "certificate_hash", "RETENTION_CERTIFICATE_HASH")
    return True


def _finalize_hashed(value, kind, hash_field):
    value = copy.deepcopy(dict(require_mapping(value)))
    value["schema_version"] = SCHEMAS[kind]
    value.pop(hash_field, None)
    value[hash_field] = digest(value)
    return value


def finalize_summary(value):
    value = _finalize_hashed(value, "summary", "summary_hash")
    validate_summary(value)
    return value


def validate_summary(value):
    value = require_mapping(value, "SUMMARY_OBJECT_REQUIRED")
    required = (
        "schema_version", "summary_hash", "version", "track", "planned_trials",
        "terminal_trials", "missing_trial_ids", "duplicate_trial_ids", "foreign_trial_ids",
        "status_counts", "usage", "action_effect_denominator",
        "control_decision_effect_denominator", "disposition_effect_denominator",
        "strict_decision_effect_denominator", "action_endpoint_readiness",
        "strict_decision_consistency", "formal_allowed",
    )
    if any(key not in value for key in required):
        raise ValueError("SUMMARY_REQUIRED_FIELD_MISSING")
    if value["schema_version"] != SCHEMAS["summary"] or value["version"] != VERSION or value["track"] != TRACK:
        raise ValueError("SUMMARY_VERSION_OR_SCOPE")
    if value.get("formal_allowed") is not False:
        raise ValueError("SUMMARY_FORMAL_SCOPE")
    for field in (
        "planned_trials", "terminal_trials", "failure_count", "gate_failure_count",
        "action_effect_denominator", "control_decision_effect_denominator",
        "disposition_effect_denominator", "strict_decision_effect_denominator",
    ):
        if not _plain_int(value.get(field)) or value[field] < 0:
            raise ValueError("SUMMARY_COUNT_DOMAIN")
    if type(value["action_endpoint_readiness"]) is not bool or type(value["strict_decision_consistency"]) is not bool:
        raise ValueError("SUMMARY_BOOLEAN_DOMAIN")
    _require_canonical_hash(value, "summary_hash", "SUMMARY_HASH")
    return True


def finalize_metrics(value):
    value = _finalize_hashed(value, "metrics", "metrics_hash")
    validate_metrics(value)
    return value


def validate_metrics(value):
    value = require_mapping(value, "METRICS_OBJECT_REQUIRED")
    required = ("schema_version", "metrics_hash", "version", "scope", "episode_descriptions", "paired_descriptions", "formal_allowed")
    if any(key not in value for key in required):
        raise ValueError("METRICS_REQUIRED_FIELD_MISSING")
    if value["schema_version"] != SCHEMAS["metrics"] or value["version"] != VERSION or value.get("formal_allowed") is not False:
        raise ValueError("METRICS_VERSION_OR_SCOPE")
    if not isinstance(value["episode_descriptions"], list) or not isinstance(value["paired_descriptions"], list):
        raise ValueError("METRICS_COLLECTION_DOMAIN")
    _require_canonical_hash(value, "metrics_hash", "METRICS_HASH")
    return True


def finalize_validation(value):
    value = copy.deepcopy(dict(require_mapping(value, "VALIDATION_OBJECT_REQUIRED")))
    value["schema_version"] = SCHEMAS["validation"]
    value.pop("validation_core_hash", None)
    value["validation_core_hash"] = digest({
        key: copy.deepcopy(value.get(key)) for key in VALIDATION_CORE_FIELDS
    })
    validate_validation(value)
    return value


def validate_validation(value):
    value = require_mapping(value, "VALIDATION_OBJECT_REQUIRED")
    required = ("schema_version", "validation_core_hash", *VALIDATION_CORE_FIELDS)
    if any(key not in value for key in required):
        raise ValueError("VALIDATION_REQUIRED_FIELD_MISSING")
    if value["schema_version"] != SCHEMAS["validation"] or value["version"] != VERSION:
        raise ValueError("VALIDATION_VERSION_OR_SCOPE")
    if value["status"] not in ("PASS", "FAIL") or not _plain_int(value["exit_code"]):
        raise ValueError("VALIDATION_STATUS_OR_EXIT_CODE")
    boolean_fields = (
        "structural_pass", "technical_complete", "action_endpoint_readiness",
        "strict_decision_consistency", "exploratory_success", "formal_allowed",
    )
    if any(type(value[key]) is not bool for key in boolean_fields) or value["formal_allowed"] is not False:
        raise ValueError("VALIDATION_BOOLEAN_OR_SCOPE")
    if not _plain_int(value["disposition_difference_count"]) or value["disposition_difference_count"] < 0:
        raise ValueError("VALIDATION_COUNT_DOMAIN")
    if not isinstance(value["errors"], list) or not all(isinstance(item, str) for item in value["errors"]):
        raise ValueError("VALIDATION_ERRORS_DOMAIN")
    expected_hash = digest({
        key: copy.deepcopy(value.get(key)) for key in VALIDATION_CORE_FIELDS
    })
    if value["validation_core_hash"] != expected_hash:
        raise ValueError("VALIDATION_CORE_HASH")
    return True


def validate_input_collections(records, certificates, historical_certificates):
    """Require a bijection between records and both certificate collections."""
    for name, values in (
        ("RECORD", records), ("REFERENCE_CERTIFICATE", certificates),
        ("HISTORICAL_CERTIFICATE", historical_certificates),
    ):
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not all(isinstance(item, Mapping) for item in values):
            raise ValueError(name + "_COLLECTION_DOMAIN")
    record_ids = [item.get("record_id") for item in records]
    reference_ids = [item.get("record_id") for item in certificates]
    historical_ids = [(item.get("association") or {}).get("record_id") for item in historical_certificates]
    for name, values in (
        ("RECORD", record_ids), ("REFERENCE_CERTIFICATE", reference_ids),
        ("HISTORICAL_CERTIFICATE", historical_ids),
    ):
        if None in values or any(count != 1 for count in Counter(values).values()):
            raise ValueError("DUPLICATE_OR_MISSING_" + name + "_ID")
    if set(record_ids) != set(reference_ids) or set(record_ids) != set(historical_ids):
        raise ValueError("RECORD_CERTIFICATE_ID_BIJECTION")
    records_by_id = {item["record_id"]: item for item in records}
    for record in records:
        assoc = _association(record)
        if not all(assoc.get(key) is not None for key in assoc) or not _plain_int(record.get("episode")) or not _plain_int(record.get("step")):
            raise ValueError("RECORD_ASSOCIATION_DOMAIN")
        if record.get("input_hash") != digest(record.get("frozen_f_input")).split(":")[-1]:
            raise ValueError("RECORD_INPUT_HASH")
        if not valid_hash(record.get("historical_decision_view")):
            raise ValueError("RECORD_HISTORICAL_VIEW_HASH")
        if (record.get("historical_decision_view") or {}).get("association") != assoc:
            raise ValueError("RECORD_HISTORICAL_VIEW_ASSOCIATION")
    for certificate in certificates:
        record = records_by_id[certificate["record_id"]]
        assoc = _association(record)
        if certificate.get("association") != assoc or certificate.get("status") != "ELIGIBLE" or certificate.get("rule_version") != REFERENCE_RULE:
            raise ValueError("REFERENCE_CERTIFICATE_ASSOCIATION_OR_STATUS")
        _require_canonical_hash(certificate, "certificate_hash", "REFERENCE_CERTIFICATE_HASH")
        if (
            certificate.get("source_input_hash") != record.get("input_hash")
            or certificate.get("frozen_input_hash") != digest(record.get("frozen_f_input"))
            or certificate.get("historical_y_hash") != digest(record.get("historical_y"))
            or certificate.get("universe_hash") != digest(record.get("evidence_universe"))
        ):
            raise ValueError("REFERENCE_CERTIFICATE_RECORD_HASH")
    for certificate in historical_certificates:
        validate_retention_certificate(certificate)
        record = records_by_id[certificate["association"]["record_id"]]
        if certificate.get("association") != _association(record):
            raise ValueError("HISTORICAL_CERTIFICATE_ASSOCIATION")
    return True
