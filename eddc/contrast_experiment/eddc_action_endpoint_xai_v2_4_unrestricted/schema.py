"""Public outer persistence contract for v2.4 endpoint and panel artifacts.

Historical retention certificates deliberately keep their frozen v2.3 schema;
all new identities, trials, results, summaries, metrics, validation reports, and
preflight receipts carry explicit v2.4 schemas.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping

from eddc_action_endpoint_xai import schema_v2_3 as frozen_schema

from . import endpoint_runner, panel
from .budget import POLICY
from .common import (
    ANALYSIS_CONTRACT,
    ATTEMPT_GUARD_ADAPTER,
    CHANGE_CLASS,
    TRACK,
    VERSION,
    WARNING,
    digest,
)

SCHEMAS = {
    "identity": "eddc-action-endpoint-xai-identity-v2.4",
    "endpoint_trial": endpoint_runner.TRIAL_SCHEMA,
    "endpoint_result": endpoint_runner.RESULT_SCHEMA,
    "endpoint_summary": endpoint_runner.SUMMARY_SCHEMA,
    "endpoint_metrics": endpoint_runner.METRICS_SCHEMA,
    "endpoint_validation": "eddc-action-endpoint-xai-validation-v2.4",
    "panel_trial": panel.TRIAL_SCHEMA,
    "panel_result": panel.RESULT_SCHEMA,
    "panel_summary": panel.SUMMARY_SCHEMA,
    "panel_metrics": panel.METRICS_SCHEMA,
    "panel_validation": "eddc-action-endpoint-xai-panel-validation-v2.4",
    "receipt": "eddc-action-endpoint-xai-preflight-receipt-v2.4",
    "retention_certificate": frozen_schema.SCHEMAS["retention_certificate"],
}

LIVE_MODES = frozenset(
    {
        "endpoint-exploratory",
        "panel-main100",
    }
)


def _mapping(value, code="OBJECT_REQUIRED"):
    if not isinstance(value, Mapping):
        raise ValueError(code)
    return value


def with_identity_schema(value):
    result = copy.deepcopy(dict(_mapping(value, "IDENTITY_OBJECT_REQUIRED")))
    present = result.get("schema_version")
    if present not in (None, SCHEMAS["identity"]):
        raise ValueError("IDENTITY_SCHEMA_VERSION")
    result["schema_version"] = SCHEMAS["identity"]
    validate_identity(result)
    return result


def validate_identity(value):
    value = _mapping(value, "IDENTITY_OBJECT_REQUIRED")
    required = {
        "schema_version",
        "version",
        "track",
        "analysis_contract",
        "mode",
        "selection_mode",
        "execution_profile",
        "run_id",
        "binding",
        "implementation_identity_hash",
        "budget_policy",
        "budget_limits",
        "mock_only",
        "formal_allowed",
    }
    if not required <= set(value):
        raise ValueError("IDENTITY_REQUIRED_FIELD_MISSING")
    if (
        value.get("schema_version") != SCHEMAS["identity"]
        or value.get("version") != VERSION
        or value.get("track") != TRACK
        or value.get("analysis_contract") != ANALYSIS_CONTRACT
        or value.get("mode") not in LIVE_MODES
        or value.get("formal_allowed") is not True
    ):
        raise ValueError("IDENTITY_VERSION_OR_SCOPE")
    expected_selection = {
        "endpoint-exploratory": "exploratory",
        "panel-main100": "panel-main100",
    }[value["mode"]]
    if value.get("selection_mode") not in (expected_selection, value.get("mode")):
        raise ValueError("IDENTITY_SELECTION_MODE")
    if (
        value.get("execution_profile") != "offline-main"
        or value.get("warning") != WARNING
    ):
        raise ValueError("IDENTITY_OFFLINE_MAIN_MARKER")
    binding = _mapping(value.get("binding"), "IDENTITY_BINDING_REQUIRED")
    if not binding or value.get("implementation_identity_hash") != digest(binding):
        raise ValueError("IDENTITY_IMPLEMENTATION_BINDING")
    if value.get("budget_policy") != POLICY:
        raise ValueError("IDENTITY_BUDGET_POLICY")
    limits = _mapping(value.get("budget_limits"), "IDENTITY_BUDGET_LIMITS_REQUIRED")
    if limits != {"max_api_attempts": None, "max_total_tokens": None}:
        raise ValueError("IDENTITY_BUDGET_LIMITS_DOMAIN")
    if type(value.get("mock_only")) is not bool:
        raise ValueError("IDENTITY_MOCK_DOMAIN")
    if value.get("mock_only") is False:
        if (
            value.get("change_class") != CHANGE_CLASS
            or value.get("attempt_guard_adapter") != ATTEMPT_GUARD_ADAPTER
        ):
            raise ValueError("IDENTITY_ATTEMPT_GUARD_ADAPTER_MISMATCH")
        required_live = [
            "budget_authorization",
            "credential_available",
        ]
        for field in required_live:
            if field not in value:
                raise ValueError("IDENTITY_LIVE_FIELD_MISSING:" + field)
        if value.get("credential_available") is not True:
            raise ValueError("IDENTITY_CREDENTIAL_NOT_AVAILABLE")
    return True


def validate_trial(value):
    value = _mapping(value, "TRIAL_OBJECT_REQUIRED")
    if value.get("schema_version") == endpoint_runner.TRIAL_SCHEMA:
        return endpoint_runner.validate_trial(value)
    if value.get("schema_version") == panel.TRIAL_SCHEMA:
        return panel.validate_trial(value, value.get("mode"))
    raise ValueError("TRIAL_SCHEMA_VERSION")


def validate_result(value):
    value = _mapping(value, "RESULT_OBJECT_REQUIRED")
    if value.get("result_schema_version") == endpoint_runner.RESULT_SCHEMA:
        return endpoint_runner.validate_result(value)
    if value.get("result_schema_version") == panel.RESULT_SCHEMA:
        return panel.validate_result(value, value.get("mode"))
    raise ValueError("RESULT_SCHEMA_VERSION")


validate_retention_certificate = frozen_schema.validate_retention_certificate
