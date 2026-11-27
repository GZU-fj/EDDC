"""Reuse the frozen v2.2 explicit-reference audit without changing its decisions."""
from __future__ import annotations

import copy

from eddc_native_reference_xai import references as v22

from .common import ENDPOINT_RULE, REFERENCE_RULE, VERSION, digest
from .selection import select_records as _select_records

resolve = v22.resolve
classify_stage = v22.classify_stage
audit_record = v22.audit_record


def audit(root=None):
    panels, certificates, old_report = v22.audit() if root is None else v22.audit(root)
    report = copy.deepcopy(old_report)
    report.update(
        version=VERSION,
        source_reference_protocol_version="v2.2",
        reference_rule_version=REFERENCE_RULE,
        endpoint_rule_version=ENDPOINT_RULE,
        post_hoc_exploratory=True,
        formal_allowed=False,
    )
    report["source_v2_2_report_hash"] = digest(old_report)
    report["certificates_unchanged_from_v2_2"] = True
    return panels, certificates, report


def select_records(records, certificates, mode):
    """Single v2.3 selection route, including the explicit five-record smoke cap."""
    return _select_records(records, certificates, mode)
