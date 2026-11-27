"""Frozen input reconstruction and offline-main run identities."""
from __future__ import annotations

import copy
import os
from pathlib import Path

from eddc_action_endpoint_xai import endpoint as frozen_endpoint
from eddc_action_endpoint_xai import references as frozen_references

from . import budget, endpoint_runner, panel, schema
from .common import (
    ANALYSIS_CONTRACT,
    ATTEMPT_GUARD_ADAPTER,
    CHANGE_CLASS,
    ROOT,
    TRACK,
    VERSION,
    WARNING,
    binding,
    digest,
)


def base_identity(mode, selection_mode, bound, run_id, mock_only=False):
    return {
        "schema_version": schema.SCHEMAS["identity"],
        "version": VERSION,
        "execution_profile": "offline-main",
        "run_id": run_id,
        "track": TRACK,
        "analysis_contract": ANALYSIS_CONTRACT,
        "change_class": CHANGE_CLASS,
        "attempt_guard_adapter": ATTEMPT_GUARD_ADAPTER,
        "mode": mode,
        "selection_mode": selection_mode,
        "binding": bound,
        "implementation_identity_hash": digest(bound),
        "budget_policy": copy.deepcopy(budget.POLICY),
        "budget_limits": {"max_api_attempts": None, "max_total_tokens": None},
        "budget_authorization": budget.authorize_stage(mode, root=ROOT),
        "credential_available": bool(os.environ.get("OPENAI_API_KEY")) or mock_only,
        "preflight_required": False,
        "reference_audit_directory_required": False,
        "dry_run_directory_required": False,
        "smoke_required": False,
        "shared_branch_gate_required": False,
        "mock_only": bool(mock_only),
        "action_applied": False,
        "cyborg_connected": False,
        "formal_allowed": True,
        "warning": WARNING,
    }


def prepare_endpoint(run_id, root=ROOT, mock_only=False):
    root = Path(root).resolve()
    panels, certificates, reference_report = frozen_references.audit(root)
    selected = frozen_references.select_records(
        panels["main"], certificates["main"], "exploratory"
    )
    certificate_index = {row["record_id"]: row for row in certificates["main"]}
    selected_certificates = [certificate_index[row["record_id"]] for row in selected]
    historical = [
        frozen_endpoint.historical_retention_certificate(row, root)
        for row in selected
    ]
    plan_rows = endpoint_runner.plan_for(selected)
    if len(selected) != 3 or len(plan_rows) != 33:
        raise ValueError("ENDPOINT_FROZEN_3_RECORD_33_SLOT_CONTRACT")
    bound = binding(root)
    identity = base_identity(
        "endpoint-exploratory", "exploratory", bound, run_id, mock_only
    )
    identity.update(
        records_hash=digest(selected),
        certificates_hash=digest(selected_certificates),
        historical_retention_certificates_hash=digest(historical),
        plan_hash=digest(plan_rows),
        reference_audit_hash=digest(reference_report),
        reference_coverage=reference_report.get("panel_statistics"),
        original_native_readiness=reference_report.get("original_native_readiness"),
        imports_hash=digest({}),
        imports_disabled=True,
    )
    schema.validate_identity(identity)
    return {
        "records": selected,
        "certificates": selected_certificates,
        "historical_retention_certificates": historical,
        "reference_report": reference_report,
        "plan": plan_rows,
        "imports": {},
        "identity": identity,
    }


def prepare_panel(run_id, root=ROOT, mock_only=False):
    prepared = panel.prepare("panel-main100", root)
    if len(prepared["records"]) != 100 or len(prepared["plan"]) != 100:
        raise ValueError("PANEL_FROZEN_100_RECORD_CONTRACT")
    bound = binding(root)
    identity = base_identity(
        "panel-main100", "panel-main100", bound, run_id, mock_only
    )
    identity.update(copy.deepcopy(prepared["identity_fields"]))
    schema.validate_identity(identity)
    result = dict(prepared)
    result["identity"] = identity
    return result

