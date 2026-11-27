"""Read-only audit for offline-main absolute-CNY ledgers."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import budget
from .common import ROOT, VERSION, WARNING, digest, read_objects

AUDIT_SCHEMA = "eddc-action-endpoint-xai-run-budget-audit-v2.4"


def mock_audit(attempts: Sequence[Mapping[str, Any]], identity: Mapping[str, Any]) -> dict[str, Any]:
    report = {
        "schema_version": AUDIT_SCHEMA,
        "version": VERSION,
        "status": "NOT_APPLICABLE_MOCK",
        "stage": identity.get("mode"),
        "run_identity_hash": digest(identity),
        "attempt_count": sum(row.get("event") == "api_attempt_started" for row in attempts),
        "usage_complete": all(
            row.get("usage_status") == "RECORDED"
            for row in attempts if row.get("event") == "api_usage"
        ),
        "errors": [],
        "formal_allowed": True,
        "warning": WARNING,
    }
    report["audit_hash"] = digest(report)
    return report


def evaluate(output: Path, attempts: Sequence[Mapping[str, Any]], identity: Mapping[str, Any], root: Path = ROOT) -> dict[str, Any]:
    if identity.get("mock_only") is True:
        return mock_audit(attempts, identity)
    public = budget.audit_run_budget(output, identity, attempts, root)
    events = read_objects(Path(output) / "budget_events.jsonl")
    starts = [row.get("global_api_attempt") for row in attempts if row.get("event") == "api_attempt_started"]
    usages = [row.get("global_api_attempt") for row in attempts if row.get("event") == "api_usage"]
    reservations = [row.get("global_api_attempt") for row in events if row.get("event") == "budget_reservation"]
    settlements = [row.get("global_api_attempt") for row in events if row.get("event") == "budget_settlement"]
    errors = []
    if None in starts or len(starts) != len(set(starts)):
        errors.append("ATTEMPT_IDENTITY_INVALID")
    if Counter(starts) != Counter(usages):
        errors.append("ATTEMPT_USAGE_PAIRING_INVALID")
    if Counter(starts) != Counter(reservations):
        errors.append("ATTEMPT_RESERVATION_PAIRING_INVALID")
    if Counter(starts) != Counter(settlements):
        errors.append("ATTEMPT_SETTLEMENT_PAIRING_INVALID")
    if public["estimated_cost_cny"] > budget.POLICY["available_for_offline_main_calls_cny"]:
        errors.append("ABSOLUTE_CNY_LIMIT_EXCEEDED")
    report = {
        "schema_version": AUDIT_SCHEMA,
        "version": VERSION,
        "status": "PASS" if not errors else "FAIL",
        "stage": identity.get("mode"),
        "run_identity_hash": digest(identity),
        "attempt_count": len(starts),
        "local": public,
        "usage_complete": public["usage_complete"],
        "unknown_usage_attempts": public["unknown_usage_attempts"],
        "errors": errors,
        "formal_allowed": True,
        "warning": WARNING,
    }
    report["audit_hash"] = digest(report)
    return report

