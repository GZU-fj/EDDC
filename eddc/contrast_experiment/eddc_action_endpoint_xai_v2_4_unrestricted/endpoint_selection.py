"""Independent reconstruction of the frozen v2.4 endpoint sample."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eddc_action_endpoint_xai import endpoint as frozen_endpoint
from eddc_action_endpoint_xai import references as frozen_references

from .common import ANALYSIS_CONTRACT, ROOT, digest


def validate(
    records: Sequence[Mapping[str, Any]],
    certificates: Sequence[Mapping[str, Any]],
    historical_certificates: Sequence[Mapping[str, Any]],
    identity: Mapping[str, Any],
    root: Path = ROOT,
) -> dict[str, Any]:
    """Reject a self-consistent but substituted/reordered endpoint sample."""
    root = Path(root).resolve()
    mode = identity.get("mode")
    if mode not in ("endpoint-smoke", "endpoint-exploratory"):
        raise ValueError("ENDPOINT_SELECTION_MODE_INVALID")
    selection_mode = "smoke" if mode == "endpoint-smoke" else "exploratory"
    panels, all_certificates, reference_report = frozen_references.audit(root)
    selected = frozen_references.select_records(
        panels["main"], all_certificates["main"], selection_mode
    )
    certificate_index = {
        row["record_id"]: row for row in all_certificates["main"]
    }
    selected_certificates = [
        certificate_index[row["record_id"]] for row in selected
    ]
    historical = [
        frozen_endpoint.historical_retention_certificate(row, root)
        for row in selected
    ]
    checks = {
        "records_exact": list(records) == selected,
        "reference_certificates_exact": list(certificates)
        == selected_certificates,
        "historical_certificates_exact": list(historical_certificates)
        == historical,
        "analysis_contract": identity.get("analysis_contract")
        == ANALYSIS_CONTRACT,
        "reference_audit_hash": identity.get("mock_only") is True
        or identity.get("reference_audit_hash") == digest(reference_report),
        "selection_mode": identity.get("selection_mode")
        in (selection_mode, mode),
    }
    failed = sorted(key for key, value in checks.items() if value is not True)
    if failed:
        raise ValueError("ENDPOINT_FROZEN_SELECTION_INVALID:" + ",".join(failed))
    return {
        "selection_mode": selection_mode,
        "records": selected,
        "certificates": selected_certificates,
        "historical_retention_certificates": historical,
        "reference_audit": reference_report,
        "checks": checks,
        "formal_allowed": True,
    }


__all__ = ["validate"]
