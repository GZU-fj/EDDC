"""v2.4 execution shell around the frozen v2.3 endpoint semantics.

Only run identity, persistence schemas, and the injected monetary ledger are
new here.  Action normalization, retention proofs, baseline/control gates,
post-hoc adaptation, evidence closure, and random matching are imported from
the immutable v2.3 implementation.
"""
from __future__ import annotations

import copy
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from eddc_action_endpoint_xai import endpoint as frozen_endpoint
from eddc_action_endpoint_xai import schema_v2_3 as frozen_schema
from eddc_action_endpoint_xai import engine_v2_3 as frozen_engine
from eddc_fixed_decision_xai import runner as legacy_runner
from eddc_fixed_decision_xai.provenance_v2_1_2 import valid_hash
from eddc_fixed_decision_xai.telemetry import summarize_attempts

from .common import ROOT, TRACK, VERSION, WARNING, assert_fresh, core, digest, read_objects, write
from . import endpoint_selection


TRIAL_SCHEMA = "eddc-action-endpoint-xai-trial-v2.4"
RESULT_SCHEMA = "eddc-action-endpoint-xai-result-v2.4"
SUMMARY_SCHEMA = "eddc-action-endpoint-xai-summary-v2.4"
METRICS_SCHEMA = "eddc-action-endpoint-xai-metrics-v2.4"
ASSOCIATION_FIELDS = ("record_id", "episode", "step", "agent")
EFFECT_FIELDS = (
    "effect",
    "action_effect",
    "control_decision_effect",
    "disposition_effect",
    "strict_decision_effect",
)
FAILURE_STATUSES = frozenset(frozen_schema.V23_FAILURE_STATUSES)
TERMINAL_STATUSES = frozenset(frozen_schema.V23_TERMINAL_STATUSES)
PANEL_CONTINUATION_GATE_REASONS = frozenset(
    {"FINAL_ACTION_OR_ENDPOINT_CHANGED", "CONTROL_DECISION_CHANGED"}
)
SHARED_TECHNICAL_SCHEMA = (
    "eddc-action-endpoint-xai-shared-technical-classification-v2.4"
)

validate_posthoc_schema = frozen_engine.validate_posthoc_schema
strict_posthoc = frozen_engine.strict_posthoc
mask_plan = frozen_engine.mask_plan
selected_mask = frozen_engine.selected_mask


class ResultIntegrityError(RuntimeError):
    pass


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


def _make_trial(value: Mapping[str, Any]) -> dict[str, Any]:
    trial = copy.deepcopy(dict(value))
    trial["schema_version"] = TRIAL_SCHEMA
    trial["trial_id"] = digest(trial)
    validate_trial(trial)
    return trial


def validate_trial(trial: Mapping[str, Any]) -> bool:
    required = (
        *ASSOCIATION_FIELDS,
        "version",
        "track",
        "method",
        "kind",
        "replicate",
        "schema_version",
        "trial_id",
    )
    if not isinstance(trial, Mapping) or any(key not in trial for key in required):
        raise ValueError("ENDPOINT_TRIAL_FIELD_MISSING")
    if (
        trial.get("version") != VERSION
        or trial.get("track") != TRACK
        or trial.get("schema_version") != TRIAL_SCHEMA
    ):
        raise ValueError("ENDPOINT_TRIAL_SCOPE")
    if not _plain_int(trial.get("episode")) or not _plain_int(trial.get("step")):
        raise ValueError("ENDPOINT_TRIAL_INTEGER_DOMAIN")
    if not _plain_int(trial.get("replicate")):
        raise ValueError("ENDPOINT_TRIAL_REPLICATE_DOMAIN")
    if not all(
        isinstance(trial.get(key), str) and bool(trial.get(key))
        for key in ("record_id", "agent")
    ):
        raise ValueError("ENDPOINT_TRIAL_ASSOCIATION_DOMAIN")
    method, kind, replicate = (
        trial.get("method"),
        trial.get("kind"),
        trial.get("replicate"),
    )
    legal = (
        (method == "shared_f_control" and kind == "baseline" and replicate == 0)
        or (method == "shared_f_control" and kind == "control" and replicate == 1)
        or (method == core.METHOD_POSTHOC and kind == "posthoc" and replicate == 0)
        or (
            method in (core.METHOD_NATIVE, core.METHOD_POSTHOC)
            and kind == "delete"
            and replicate == 0
        )
        or (
            method in (core.METHOD_NATIVE, core.METHOD_POSTHOC)
            and kind == "random_delete"
            and replicate in (0, 1, 2)
        )
    )
    if not legal:
        raise ValueError("ENDPOINT_TRIAL_SLOT")
    expected_id = digest(
        {key: copy.deepcopy(trial[key]) for key in required if key != "trial_id"}
    )
    if trial.get("trial_id") != expected_id:
        raise ValueError("ENDPOINT_TRIAL_ID_HASH")
    return True


def plan_for(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    record_ids = [record.get("record_id") for record in records]
    if None in record_ids or len(record_ids) != len(set(record_ids)):
        raise ValueError("DUPLICATE_OR_MISSING_RECORD_ID")
    slots = [
        ("shared_f_control", "baseline", 0),
        ("shared_f_control", "control", 1),
        (core.METHOD_POSTHOC, "posthoc", 0),
    ]
    for method in (core.METHOD_NATIVE, core.METHOD_POSTHOC):
        slots.append((method, "delete", 0))
        slots.extend((method, "random_delete", replicate) for replicate in range(3))
    result = []
    for record in records:
        for method, kind, replicate in slots:
            result.append(
                _make_trial(
                    {
                        **_assoc(record),
                        "version": VERSION,
                        "track": TRACK,
                        "method": method,
                        "kind": kind,
                        "replicate": replicate,
                    }
                )
            )
    return result


def bounds(
    plan: Sequence[Mapping[str, Any]], effective_parameters: Mapping[str, Any]
) -> dict[str, Any]:
    f_queries = sum(trial.get("kind") != "posthoc" for trial in plan)
    posthoc = len(plan) - f_queries
    attempts = f_queries * 5 * 2 * 2 + posthoc * 2 * 2
    cap = max(
        effective_parameters["eddc_global"]["max_tokens"],
        effective_parameters["eddc_audit"]["max_tokens"],
        effective_parameters["posthoc"]["max_tokens"],
    )
    return {
        "trial_slots": len(plan),
        "f_queries": f_queries,
        "posthoc_opportunities": posthoc,
        "api_attempt_upper_bound": attempts,
        "token_upper_bound": attempts
        * (core.MAX_PROMPT_UTF8_BYTES + 1024 + cap),
        "completion_reservation_cap": cap,
        "bound_is_prediction": False,
    }


def validate_result(result: Mapping[str, Any]) -> bool:
    validate_trial(result)
    required = (
        "result_schema_version",
        "result_hash",
        "status",
        "executed_F",
        "source_input_hash",
        "transformed_input_hash",
        *EFFECT_FIELDS,
    )
    if any(key not in result for key in required):
        raise ValueError("ENDPOINT_RESULT_FIELD_MISSING")
    if result.get("result_schema_version") != RESULT_SCHEMA:
        raise ValueError("ENDPOINT_RESULT_SCHEMA")
    if result.get("status") not in TERMINAL_STATUSES:
        raise ValueError("ENDPOINT_RESULT_STATUS")
    if type(result.get("executed_F")) is not bool:
        raise ValueError("ENDPOINT_RESULT_EXECUTED_F")
    for field in EFFECT_FIELDS:
        value = result.get(field)
        if value is not None and (not _plain_int(value) or value not in (0, 1)):
            raise ValueError("ENDPOINT_RESULT_EFFECT")
    if result.get("effect") != result.get("action_effect"):
        raise ValueError("ENDPOINT_RESULT_LEGACY_EFFECT")
    perturbation = result.get("kind") in ("delete", "random_delete")
    if not perturbation and any(result.get(field) is not None for field in EFFECT_FIELDS):
        raise ValueError("ENDPOINT_EFFECT_ON_NONPERTURBATION")
    if result.get("kind") == "posthoc" and result.get("executed_F") is not False:
        raise ValueError("ENDPOINT_POSTHOC_EXECUTED_F")
    certificate = result.get("observed_retention_certificate")
    if result.get("executed_F") is True:
        frozen_schema.validate_retention_certificate(certificate)
    if not _hash_valid(result, "result_hash"):
        raise ValueError("ENDPOINT_RESULT_HASH")
    return True


def _finish_result(value: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(value))
    result["result_schema_version"] = RESULT_SCHEMA
    result.pop("result_hash", None)
    result["result_hash"] = digest(result)
    validate_result(result)
    return result


def source_provenance_ready(result: Mapping[str, Any]) -> bool:
    view = result.get("_observed_decision_view")
    certificate = result.get("observed_retention_certificate")
    if (
        not isinstance(result.get("observed_y"), Mapping)
        or not isinstance(view, Mapping)
        or not valid_hash(view)
        or not isinstance(certificate, Mapping)
    ):
        return False
    try:
        frozen_schema.validate_retention_certificate(certificate)
    except (TypeError, ValueError):
        return False
    source_checks = certificate.get("source_checks")
    certificate_checks = certificate.get("checks")
    proof = view.get("input_proof")
    source = view.get("source")
    assoc = _assoc(result)
    proof_input = proof.get("f_input") if isinstance(proof, Mapping) else None
    return bool(
        isinstance(source_checks, Mapping)
        and source_checks
        and all(item is True for item in source_checks.values())
        and isinstance(certificate_checks, Mapping)
        and all(
            certificate_checks.get(key) is True
            for key in (
                "source_verified",
                "view_hash_valid",
                "view_mapped_without_conflict",
                "association_consistent",
                "input_proof_bound",
                "full_original_action",
                "full_final_action",
                "observed_mode",
                "trial_id_bound",
            )
        )
        and isinstance(proof, Mapping)
        and isinstance(source, Mapping)
        and view.get("association") == assoc
        and view.get("source_association") == assoc
        and proof.get("association") == assoc
        and proof.get("trial_id") == result.get("trial_id")
        and certificate.get("association") == assoc
        and certificate.get("mode") == "observed"
        and isinstance(source.get("file"), str)
        and bool(source.get("file"))
        and isinstance(source.get("file_sha256"), str)
        and bool(source.get("file_sha256"))
        and isinstance(source.get("row_hash"), str)
        and bool(source.get("row_hash"))
        and digest(proof_input)
        == proof.get("f_input_hash")
        == result.get("transformed_input_hash")
    )


def good_control(result: Mapping[str, Any]) -> bool:
    try:
        validate_result(result)
    except (TypeError, ValueError):
        return False
    gate = result.get("action_endpoint_gate")
    return bool(
        result.get("kind") in ("baseline", "control")
        and result.get("method") == "shared_f_control"
        and result.get("status") == core.VALID
        and result.get("executed_F") is True
        and source_provenance_ready(result)
        and isinstance(gate, Mapping)
        and gate.get("status") == "PASS"
        and _hash_valid(gate, "gate_hash")
    )


def _attempts_bound(
    result: Mapping[str, Any], attempts: Sequence[Mapping[str, Any]]
) -> bool:
    trial_id = result.get("trial_id")
    starts = [
        row
        for row in attempts
        if row.get("event") == "api_attempt_started"
        and row.get("trial_id") == trial_id
    ]
    finishes = [
        row
        for row in attempts
        if row.get("event") == "api_usage" and row.get("trial_id") == trial_id
    ]
    if not starts:
        return False
    start_ids = [row.get("global_api_attempt") for row in starts]
    finish_ids = [row.get("global_api_attempt") for row in finishes]
    return bool(
        None not in start_ids
        and len(start_ids) == len(set(start_ids))
        and Counter(start_ids) == Counter(finish_ids)
        and all(
            all(row.get(key) == result.get(key) for key in ASSOCIATION_FIELDS)
            and row.get("kind") == result.get("kind")
            and row.get("method") == result.get("method")
            and row.get("replicate") == result.get("replicate")
            and row.get("version") == VERSION
            and row.get("track") == TRACK
            for row in starts + finishes
        )
        and all(row.get("usage_status") == "RECORDED" for row in finishes)
    )


def _measurement_ready(result: Mapping[str, Any]) -> bool:
    try:
        validate_result(result)
    except (TypeError, ValueError):
        return False
    return bool(
        result.get("kind") in ("delete", "random_delete")
        and result.get("status") == core.VALID
        and result.get("executed_F") is True
        and _plain_int(result.get("k"))
        and result["k"] > 0
        and source_provenance_ready(result)
    )


def _measured(results: Sequence[Mapping[str, Any]], field: str) -> list[int]:
    return [
        row[field]
        for row in results
        if _measurement_ready(row)
        and _plain_int(row.get(field))
        and row[field] in (0, 1)
    ]


def _controls_ready(
    results: Sequence[Mapping[str, Any]],
    plan: Sequence[Mapping[str, Any]],
    attempts: Sequence[Mapping[str, Any]],
    clean_identity: bool,
) -> bool:
    if not clean_identity or not plan:
        return False
    for record_id in sorted({trial["record_id"] for trial in plan}):
        expected = {
            trial["kind"]: trial["trial_id"]
            for trial in plan
            if trial["record_id"] == record_id
            and trial["kind"] in ("baseline", "control")
        }
        controls = [
            row
            for row in results
            if row.get("record_id") == record_id
            and row.get("kind") in ("baseline", "control")
        ]
        if set(expected) != {"baseline", "control"} or len(controls) != 2:
            return False
        by_kind = {row.get("kind"): row for row in controls}
        if set(by_kind) != {"baseline", "control"}:
            return False
        if any(by_kind[kind].get("trial_id") != expected[kind] for kind in expected):
            return False
        if not all(
            good_control(row) and _attempts_bound(row, attempts)
            for row in controls
        ):
            return False
    return True


def shared_technical_classification(
    results: Sequence[Mapping[str, Any]],
    plan: Sequence[Mapping[str, Any]],
    attempts: Sequence[Mapping[str, Any]],
    verified_source_trial_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Classify the narrow endpoint-to-panel technical continuation path.

    A failed control gate is admissible here only when its complete reason set
    consists of final-action/endpoint drift and/or control-decision drift.  It
    does not make the endpoint experiment successful; it merely distinguishes
    that semantic outcome from backend, schema, usage, provenance,
    disposition, override, or unmappable failures for the independent panel.
    """
    expected = {trial.get("trial_id"): trial for trial in plan}
    result_ids = [row.get("trial_id") for row in results]
    result_index = {
        row.get("trial_id"): row
        for row in results
        if isinstance(row.get("trial_id"), str)
    }
    verified_sources = set(verified_source_trial_ids)
    starts_by_trial = Counter(
        row.get("trial_id")
        for row in attempts
        if row.get("event") == "api_attempt_started"
    )
    global_checks = {
        "plan_nonempty": bool(plan),
        "plan_trial_ids_unique": len(expected) == len(plan)
        and None not in expected,
        "result_trial_ids_exact": len(result_ids) == len(plan)
        and None not in result_ids
        and len(result_ids) == len(set(result_ids))
        and set(result_ids) == set(expected),
    }
    record_details = []
    reason_counts: Counter[str] = Counter()
    semantic_drift_records = 0
    for record_id in sorted({trial.get("record_id") for trial in plan}):
        record_plan = [trial for trial in plan if trial.get("record_id") == record_id]
        control_trials = {
            trial.get("kind"): trial
            for trial in record_plan
            if trial.get("kind") in ("baseline", "control")
        }
        control_rows = {
            kind: result_index.get(trial.get("trial_id"))
            for kind, trial in control_trials.items()
        }
        control_details = []
        controls_ok = set(control_trials) == {"baseline", "control"}
        semantic_drift = False
        for kind in ("baseline", "control"):
            row = control_rows.get(kind)
            gate = row.get("action_endpoint_gate") if isinstance(row, Mapping) else None
            reasons = gate.get("reasons") if isinstance(gate, Mapping) else None
            reasons_valid = isinstance(reasons, list) and all(
                isinstance(reason, str) for reason in reasons
            )
            reason_set = set(reasons) if reasons_valid else set()
            gate_status = gate.get("status") if isinstance(gate, Mapping) else None
            gate_allowed = bool(
                _hash_valid(gate, "gate_hash")
                and (
                    (gate_status == "PASS" and reasons == [])
                    or (
                        gate_status == "FAIL"
                        and bool(reason_set)
                        and reason_set <= PANEL_CONTINUATION_GATE_REASONS
                    )
                )
            )
            if gate_status == "FAIL" and gate_allowed:
                semantic_drift = True
                reason_counts.update(reason_set)
            try:
                result_schema_valid = bool(row is not None and validate_result(row))
            except (TypeError, ValueError):
                result_schema_valid = False
            checks = {
                "row_present": row is not None,
                "result_schema_valid": result_schema_valid,
                "status_valid": isinstance(row, Mapping)
                and row.get("status") == core.VALID,
                "f_executed": isinstance(row, Mapping)
                and row.get("executed_F") is True,
                "decision_measurable": isinstance(row, Mapping)
                and ((row.get("endpoint_comparison") or {}).get(
                    "decision_measurable"
                ) is True),
                "attempt_usage_bound": isinstance(row, Mapping)
                and _attempts_bound(row, attempts),
                "source_certificate_ready": isinstance(row, Mapping)
                and source_provenance_ready(row),
                "source_file_verified": isinstance(row, Mapping)
                and row.get("trial_id") in verified_sources,
                "endpoint_gate_narrowly_allowed": gate_allowed,
            }
            failed = sorted(key for key, value in checks.items() if value is not True)
            controls_ok = controls_ok and not failed
            control_details.append(
                {
                    "kind": kind,
                    "trial_id": row.get("trial_id")
                    if isinstance(row, Mapping)
                    else None,
                    "gate_status": gate_status,
                    "gate_reasons": sorted(reason_set),
                    "checks": checks,
                    "failed_checks": failed,
                }
            )

        dependent_trials = [
            trial
            for trial in record_plan
            if trial.get("kind") not in ("baseline", "control")
        ]
        dependent_checks: dict[str, bool] = {}
        for trial in dependent_trials:
            trial_id = trial["trial_id"]
            row = result_index.get(trial_id)
            if semantic_drift:
                ready = bool(
                    isinstance(row, Mapping)
                    and row.get("status") == "BLOCKED"
                    and row.get("reason")
                    == "BASELINE_OR_CONTROL_ENDPOINT_GATE_FAILED"
                    and row.get("executed_F") is False
                    and row.get("observed_y") is None
                    and row.get("_observed_decision_view") is None
                    and all(row.get(field) is None for field in EFFECT_FIELDS)
                    and starts_by_trial.get(trial_id, 0) == 0
                )
            elif trial.get("kind") == "posthoc":
                imported = bool(
                    isinstance(row, Mapping) and row.get("import_certificate")
                )
                ready = bool(
                    isinstance(row, Mapping)
                    and row.get("status") == core.VALID
                    and row.get("executed_F") is False
                    and (
                        (imported and starts_by_trial.get(trial_id, 0) == 0)
                        or (not imported and _attempts_bound(row, attempts))
                    )
                )
            else:
                ready = bool(
                    isinstance(row, Mapping)
                    and (
                        (
                            row.get("status") == core.VALID
                            and row.get("executed_F") is True
                            and _attempts_bound(row, attempts)
                            and source_provenance_ready(row)
                            and row.get("trial_id") in verified_sources
                        )
                        or (
                            row.get("status") == core.NA
                            and row.get("executed_F") is False
                            and all(
                                row.get(field) is None for field in EFFECT_FIELDS
                            )
                            and starts_by_trial.get(trial_id, 0) == 0
                        )
                    )
                )
            dependent_checks[trial_id] = ready

        if semantic_drift:
            semantic_drift_records += 1
        record_failed = []
        if not controls_ok:
            record_failed.append("CONTROL_TECHNICAL_OR_GATE_CHECK_FAILED")
        if len(dependent_checks) != len(dependent_trials) or not all(
            dependent_checks.values()
        ):
            record_failed.append("DEPENDENT_TERMINAL_PATTERN_INVALID")
        record_details.append(
            {
                "record_id": record_id,
                "semantic_drift_only": semantic_drift and controls_ok,
                "control_details": control_details,
                "dependent_trial_checks": dependent_checks,
                "failed_checks": record_failed,
            }
        )

    failed_global = sorted(
        key for key, value in global_checks.items() if value is not True
    )
    failed_records = [
        row["record_id"] for row in record_details if row["failed_checks"]
    ]
    report = {
        "schema_version": SHARED_TECHNICAL_SCHEMA,
        "status": "PASS" if not failed_global and not failed_records else "FAIL",
        "allowed_endpoint_gate_reasons": sorted(
            PANEL_CONTINUATION_GATE_REASONS
        ),
        "semantic_drift_record_count": semantic_drift_records,
        "endpoint_gate_reason_counts": dict(sorted(reason_counts.items())),
        "global_checks": global_checks,
        "failed_global_checks": failed_global,
        "failed_record_ids": failed_records,
        "record_details": record_details,
        "formal_allowed": True,
    }
    report["classification_hash"] = digest(report)
    return report


def summary_for(
    results: Sequence[Mapping[str, Any]],
    plan: Sequence[Mapping[str, Any]],
    attempts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    ids = [row.get("trial_id") for row in results]
    expected = {trial["trial_id"] for trial in plan}
    actual = set(ids)
    duplicate = sorted(
        key
        for key, count in Counter(ids).items()
        if count > 1 and key is not None
    )
    foreign = sorted(key for key in actual - expected if key is not None)
    missing = sorted(expected - actual)
    usage = summarize_attempts(list(attempts))
    failures = [
        row
        for row in results
        if row.get("status") in FAILURE_STATUSES
        or str(row.get("status") or "").startswith(("FAILED", "BLOCKED"))
    ]
    controls = [
        row for row in results if row.get("kind") in ("baseline", "control")
    ]
    f_rows = [
        row
        for row in results
        if row.get("kind") != "posthoc" and row.get("executed_F") is True
    ]
    perturbations = [
        row
        for row in results
        if row.get("kind") in ("delete", "random_delete")
    ]
    action = _measured(perturbations, "action_effect")
    control = _measured(perturbations, "control_decision_effect")
    disposition = _measured(perturbations, "disposition_effect")
    strict = _measured(perturbations, "strict_decision_effect")
    gate_failures = [row for row in controls if not good_control(row)]
    clean_identity = bool(
        None not in ids
        and len(results) == len(actual)
        and not duplicate
        and not foreign
        and not missing
    )
    readiness = _controls_ready(results, plan, attempts, clean_identity)
    shared = shared_technical_classification(
        results,
        plan,
        attempts,
        [
            row.get("trial_id")
            for row in results
            if row.get("executed_F") is True and source_provenance_ready(row)
        ],
    )
    summary = {
        "schema_version": SUMMARY_SCHEMA,
        "version": VERSION,
        "track": TRACK,
        "planned_trials": len(plan),
        "terminal_trials": len(actual & expected),
        "missing_trial_ids": missing,
        "duplicate_trial_ids": duplicate,
        "foreign_trial_ids": foreign,
        "null_trial_id_count": sum(item is None for item in ids),
        "status_counts": dict(Counter(row.get("status") for row in results)),
        "failure_count": len(failures),
        "illegal_terminal_status_count": sum(
            row.get("status") not in TERMINAL_STATUSES for row in results
        ),
        "gate_failure_count": len(gate_failures),
        "executed_f_without_source_count": sum(
            not source_provenance_ready(row) for row in f_rows
        ),
        "executed_f_without_attempt_count": sum(
            not _attempts_bound(row, attempts) for row in f_rows
        ),
        "imported_posthoc_count": sum(
            bool(row.get("import_certificate")) for row in results
        ),
        "action_effect_denominator": len(action),
        "action_changed_count": sum(action),
        "action_unchanged_count": len(action) - sum(action),
        "control_decision_effect_denominator": len(control),
        "control_decision_changed_count": sum(control),
        "disposition_effect_denominator": len(disposition),
        "disposition_difference_count": sum(disposition),
        "strict_decision_effect_denominator": len(strict),
        "strict_decision_difference_count": sum(strict),
        "all_f_disposition_difference_count": sum(
            (row.get("endpoint_comparison") or {})
            .get("disposition_equivalence", {})
            .get("equivalent")
            is False
            for row in f_rows
            if source_provenance_ready(row)
        ),
        "control_disposition_difference_count": sum(
            (row.get("endpoint_comparison") or {})
            .get("disposition_equivalence", {})
            .get("equivalent")
            is False
            for row in controls
            if source_provenance_ready(row)
        ),
        "action_endpoint_readiness": readiness,
        "strict_decision_consistency": readiness
        and all(
            (row.get("strict_decision_equivalence") or {}).get("equivalent")
            is True
            for row in controls
        ),
        "shared_technical_candidate": shared.get("status") == "PASS",
        "shared_technical_details": shared,
        "usage": usage,
        "warning": WARNING,
        "formal_allowed": True,
    }
    summary["summary_hash"] = digest(summary)
    return summary


def metrics_for(
    results: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    groups: dict[tuple[Any, Any, Any], list[Mapping[str, Any]]] = defaultdict(list)
    for row in results:
        groups[(row["method"], row["kind"], row["episode"])].append(row)
    descriptions = []
    for key, group in sorted(groups.items()):
        action = _measured(group, "action_effect")
        control = _measured(group, "control_decision_effect")
        disposition = _measured(group, "disposition_effect")
        strict = _measured(group, "strict_decision_effect")
        descriptions.append(
            {
                "method": key[0],
                "kind": key[1],
                "episode": key[2],
                "terminal": len(group),
                "action_effect_denominator": len(action),
                "action_changed": sum(action),
                "action_unchanged": len(action) - sum(action),
                "action_effect_mean": sum(action) / len(action) if action else None,
                "control_decision_effect_denominator": len(control),
                "control_decision_changed": sum(control),
                "disposition_effect_denominator": len(disposition),
                "disposition_changed": sum(disposition),
                "strict_decision_effect_denominator": len(strict),
                "strict_decision_changed": sum(strict),
                "exclusion_reasons": dict(
                    Counter(
                        row.get("reason") or row.get("status")
                        for row in group
                        if row.get("kind") in ("delete", "random_delete")
                        and row.get("action_effect") is None
                    )
                ),
            }
        )
    pairs = []
    for record_id in sorted({row["record_id"] for row in results}):
        deletions = {
            row["method"]: row
            for row in results
            if row["record_id"] == record_id and row["kind"] == "delete"
        }
        native = deletions.get(core.METHOD_NATIVE, {})
        posthoc = deletions.get(core.METHOD_POSTHOC, {})
        equal_k = bool(native and posthoc and native.get("k") == posthoc.get("k"))
        measurable = equal_k and all(
            _measurement_ready(row) and _plain_int(row.get("action_effect"))
            for row in (native, posthoc)
        )
        pairs.append(
            {
                "record_id": record_id,
                "native_k": native.get("k"),
                "posthoc_k": posthoc.get("k"),
                "equal_k": equal_k,
                "descriptive_action_effect_difference": native["action_effect"]
                - posthoc["action_effect"]
                if measurable
                else None,
                "reason": None if measurable else "UNEQUAL_K_OR_UNMEASURED",
            }
        )
    metrics = {
        "schema_version": METRICS_SCHEMA,
        "version": VERSION,
        "scope": "POST_HOC_VERIFIED_FINAL_ACTION_ENDPOINT_ONLY",
        "independent_unit": "episode",
        "episode_descriptions": descriptions,
        "paired_descriptions": pairs,
        "unexecuted_trials": len(plan) - len(results),
        "significance_tests": "NOT_PERFORMED",
        "ranking": "NOT_PERFORMED",
        "formal_allowed": True,
    }
    metrics["metrics_hash"] = digest(metrics)
    return metrics


def _merge_payload(
    base: Mapping[str, Any], data: Mapping[str, Any], f_input: Mapping[str, Any]
) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise ResultIntegrityError("RESULT_PAYLOAD_NOT_MAPPING")
    reserved = set(base) | {
        "result_schema_version",
        "result_hash",
        "transformed_input_hash",
        "endpoint_comparison",
        "observed_retention_certificate",
        "action_endpoint_gate",
        "decision_equivalence",
        "strict_decision_equivalence",
    }
    collisions = sorted(reserved.intersection(data))
    if collisions:
        raise ResultIntegrityError("RESULT_PAYLOAD_RESERVED_FIELD_COLLISION")
    row = copy.deepcopy(dict(base))
    row["transformed_input_hash"] = digest(f_input)
    row.update(copy.deepcopy(dict(data)))
    return row


def _endpoint_effects(
    row: dict[str, Any],
    record: Mapping[str, Any],
    f_input: Mapping[str, Any],
    output: Path,
    historical_certificate: Mapping[str, Any],
) -> None:
    endpoint_data = frozen_endpoint.evaluate_f_result(
        record,
        row,
        f_input,
        output,
        historical_certificate,
        row.get("kind") in ("baseline", "control"),
    )
    expected = {
        "endpoint_comparison",
        "observed_retention_certificate",
        "action_endpoint_gate",
    }
    if set(endpoint_data) != expected:
        raise ResultIntegrityError("ENDPOINT_RESULT_FIELD_SET")
    row.update(copy.deepcopy(endpoint_data))
    comparison = row["endpoint_comparison"]
    row["decision_equivalence"] = copy.deepcopy(
        comparison["strict_decision_equivalence"]
    )
    row["strict_decision_equivalence"] = copy.deepcopy(
        comparison["strict_decision_equivalence"]
    )
    if row.get("status") == core.VALID and comparison.get("decision_measurable") is not True:
        row.update(status="UNMAPPABLE", reason="ACTION_ENDPOINT_UNMAPPABLE")
    if row.get("status") == core.VALID and not source_provenance_ready(row):
        row.update(status="UNMAPPABLE", reason="OBSERVED_SOURCE_PROVENANCE_FAILED")
    if (
        row.get("kind") in ("delete", "random_delete")
        and row.get("status") == core.VALID
        and row.get("executed_F") is True
        and _plain_int(row.get("k"))
        and row["k"] > 0
    ):
        for target, source in (
            ("action_effect", "action_equivalence"),
            ("control_decision_effect", "control_decision_equivalence"),
            ("disposition_effect", "disposition_equivalence"),
            ("strict_decision_effect", "strict_decision_equivalence"),
        ):
            equivalent = comparison[source].get("equivalent")
            if type(equivalent) is not bool:
                raise ResultIntegrityError("MEASURABLE_ENDPOINT_MISSING_BOOLEAN")
            row[target] = int(not equivalent)
        row["effect"] = row["action_effect"]


def validate_run_inputs(
    records: Sequence[Mapping[str, Any]],
    certificates: Sequence[Mapping[str, Any]],
    historical_certificates: Sequence[Mapping[str, Any]],
    identity: Mapping[str, Any],
    plan: Sequence[Mapping[str, Any]],
    root: Path = ROOT,
) -> None:
    frozen_schema.validate_input_collections(
        records, certificates, historical_certificates
    )
    endpoint_selection.validate(
        records, certificates, historical_certificates, identity, root
    )
    if identity.get("version") != VERSION or identity.get("track") != TRACK:
        raise ValueError("ENDPOINT_IDENTITY_SCOPE")
    if identity.get("mode") not in ("endpoint-smoke", "endpoint-exploratory"):
        raise ValueError("ENDPOINT_IDENTITY_MODE")
    expected_selection = (
        "smoke" if identity.get("mode") == "endpoint-smoke" else "exploratory"
    )
    if identity.get("selection_mode") not in (
        expected_selection,
        identity.get("mode"),
    ):
        raise ValueError("ENDPOINT_IDENTITY_SELECTION")
    binding = identity.get("binding")
    if (
        not isinstance(binding, Mapping)
        or not binding
        or identity.get("implementation_identity_hash") != digest(binding)
    ):
        raise ValueError("ENDPOINT_IDENTITY_BINDING")
    if not isinstance(identity.get("budget_policy"), Mapping):
        raise ValueError("ENDPOINT_IDENTITY_BUDGET_POLICY")
    checks = {
        "records_hash": identity.get("records_hash") == digest(list(records)),
        "certificates_hash": identity.get("certificates_hash")
        == digest(list(certificates)),
        "historical_retention_certificates_hash": identity.get(
            "historical_retention_certificates_hash"
        )
        == digest(list(historical_certificates)),
        "plan_hash": identity.get("plan_hash") == digest(list(plan)),
        "formal_allowed": identity.get("formal_allowed") is True,
        "mock_only": type(identity.get("mock_only")) is bool,
    }
    failed = sorted(key for key, value in checks.items() if value is not True)
    if failed:
        raise ValueError("ENDPOINT_IDENTITY_INVALID:" + ",".join(failed))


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
    certificates: Sequence[Mapping[str, Any]],
    historical_certificates: Sequence[Mapping[str, Any]],
    identity: Mapping[str, Any],
    pipeline_factory: Callable[..., Any],
    posthoc_factory: Callable[..., Any],
    prompt: Mapping[str, Any],
    imports: Mapping[str, Mapping[str, Any]] | None = None,
    ledger_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute one immutable 11-slot endpoint plan per selected record."""
    output = Path(output)
    plan = plan_for(records)
    validate_run_inputs(
        records, certificates, historical_certificates, identity, plan, ROOT
    )
    assert_fresh(output)
    output.mkdir(parents=True)
    certs = {row["record_id"]: row for row in certificates}
    historical = {
        row["association"]["record_id"]: row for row in historical_certificates
    }
    by_id = {row["record_id"]: row for row in records}
    for name, data in (
        ("records", records),
        ("reference_certificates", certificates),
        ("historical_retention_certificates", historical_certificates),
        ("trial_plan", plan),
        ("trial_plan.lock", plan),
    ):
        core.write_jsonl(output / (name + ".jsonl"), data)
    write(output / "run_identity.json", identity)
    for name in ("results", "mask_plans"):
        core.write_jsonl(output / (name + ".jsonl"), [])
    ledger = _make_ledger(ledger_factory, output, identity)
    if not (output / "attempts.jsonl").exists():
        core.write_jsonl(output / "attempts.jsonl", [])
    results: list[dict[str, Any]] = []
    controls: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    explanations: dict[str, Mapping[str, Any]] = {}
    masks: dict[tuple[str, str], Mapping[str, Any]] = {}
    posthoc_trials = {
        trial["record_id"]: trial for trial in plan if trial["kind"] == "posthoc"
    }
    execution_plan = [
        trial for trial in plan if trial["kind"] not in ("delete", "random_delete")
    ] + [
        trial for trial in plan if trial["kind"] in ("delete", "random_delete")
    ]
    masks_committed = False
    status, stop = "running", None
    write(
        output / "run_manifest.json",
        {
            "version": VERSION,
            "mode": identity["mode"],
            "run_status": status,
            "run_identity_hash": digest(identity),
            "action_applied": False,
            "cyborg_connected": False,
            "formal_allowed": True,
        },
    )
    try:
        for trial in execution_plan:
            if (
                trial["kind"] in ("delete", "random_delete")
                and not masks_committed
            ):
                # Freeze every available mask in one run-global barrier before
                # the first perturbation API attempt, including masks for
                # records that occur later in the frozen trial plan.
                for mask_record in records:
                    mask_record_id = mask_record["record_id"]
                    posthoc = explanations.get(mask_record_id, {})
                    controls_ready = all(
                        good_control(
                            controls[mask_record_id].get(control_kind, {})
                        )
                        for control_kind in ("baseline", "control")
                    )
                    adapted = posthoc.get("adapted_explanation") or {}
                    if not (
                        controls_ready
                        and posthoc.get("status") == core.VALID
                        and adapted.get("status")
                        in (core.VALID, "EMPTY_EVIDENCE")
                    ):
                        continue
                    for mask_method, selected_ids in (
                        (
                            core.METHOD_NATIVE,
                            certs[mask_record_id]["deletion_unit_ids"],
                        ),
                        (
                            core.METHOD_POSTHOC,
                            adapted["evidence_unit_ids"],
                        ),
                    ):
                        key = (mask_record_id, mask_method)
                        if key in masks:
                            raise ResultIntegrityError(
                                "DUPLICATE_MASK_PLAN_COMMIT"
                            )
                        masks[key] = mask_plan(
                            mask_record, selected_ids, mask_method
                        )
                        legacy_runner.append_jsonl(
                            output / "mask_plans.jsonl", masks[key]
                        )
                        ledger.set_context(
                            **posthoc_trials[mask_record_id],
                            mask_method=mask_method,
                            mask_commit_phase="run_global_pre_perturbation",
                        )
                        ledger.append_outcome(
                            status="MASK_PLAN_COMMITTED",
                            mask_plan_hash=masks[key]["mask_plan_hash"],
                            next_api_attempt=ledger.api_attempts + 1,
                        )
                masks_committed = True
            attempt_before = ledger.api_attempts
            record_id, kind, method = (
                trial["record_id"],
                trial["kind"],
                trial["method"],
            )
            record = by_id[record_id]
            base = {
                **copy.deepcopy(trial),
                "run_identity_hash": digest(identity),
                "source_input_hash": record["input_hash"],
                "historical_y": copy.deepcopy(record["historical_y"]),
                "historical_decision_view_hash": record["historical_decision_view"][
                    "view_hash"
                ],
                "reference_certificate_hash": certs[record_id]["certificate_hash"],
                "historical_retention_certificate_hash": historical[record_id][
                    "certificate_hash"
                ],
                "effect": None,
                "action_effect": None,
                "control_decision_effect": None,
                "disposition_effect": None,
                "strict_decision_effect": None,
                "executed_F": False,
            }
            data: Mapping[str, Any] | None = None
            f_input = record["frozen_f_input"]
            if kind not in ("baseline", "control") and not all(
                good_control(controls[record_id].get(control_kind, {}))
                for control_kind in ("baseline", "control")
            ):
                data = {
                    "status": "BLOCKED",
                    "reason": "BASELINE_OR_CONTROL_ENDPOINT_GATE_FAILED",
                }
            elif kind in ("delete", "random_delete"):
                posthoc = explanations.get(record_id, {})
                if posthoc.get("status") != core.VALID or (
                    posthoc.get("adapted_explanation") or {}
                ).get("status") not in (core.VALID, "EMPTY_EVIDENCE"):
                    data = {
                        "status": "BLOCKED",
                        "reason": "POSTHOC_REFERENCE_SET_UNAVAILABLE",
                    }
                else:
                    key = (record_id, method)
                    if key not in masks:
                        raise ResultIntegrityError(
                            "MASK_PLAN_NOT_PRECOMMITTED"
                        )
                    mask = masks[key]
                    transformed, removed_ids = selected_mask(record, trial, mask)
                    base.update(
                        mask_plan_hash=mask["mask_plan_hash"],
                        removed_ids=removed_ids,
                        k=mask["k"],
                    )
                    if transformed["status"] != core.VALID:
                        data = {
                            "status": transformed["status"],
                            "reason": transformed.get("reason"),
                        }
                    else:
                        f_input = transformed["input"]
            if data is None:
                if kind == "posthoc":
                    data = copy.deepcopy((imports or {}).get(record_id))
                    if data is None:
                        data = legacy_runner.execute_posthoc(
                            record,
                            f_input,
                            posthoc_factory,
                            prompt,
                            ledger,
                            trial,
                        )
                    if data.get("status") == core.VALID:
                        data["adapted_explanation"] = strict_posthoc(
                            data["parsed_response"], record
                        )
                else:
                    base["executed_F"] = True
                    data = legacy_runner.execute_f_query(
                        record, f_input, pipeline_factory, ledger, trial
                    )
            from .budget import mark_unknown_usage
            data = mark_unknown_usage(data, ledger, attempt_before)
            row = _merge_payload(base, data, f_input)
            if kind != "posthoc" and row.get("executed_F") is True:
                _endpoint_effects(
                    row, record, f_input, output, historical[record_id]
                )
            row = _finish_result(row)
            if kind in ("baseline", "control"):
                controls[record_id][kind] = row
            if kind == "posthoc":
                explanations[record_id] = row
            results.append(row)
            legacy_runner.append_jsonl(output / "results.jsonl", row)
            ledger.pause_after_connection_streak()
        status = "completed" if records else "not_measurable"
    except legacy_runner.BudgetStopped:
        status, stop = "budget_stopped", "BUDGET_OR_USAGE_LIMIT"
    except legacy_runner.BackendUnavailable:
        status, stop = "backend_unavailable", "THREE_CONNECTION_ERRORS"
    except ResultIntegrityError as exc:
        status, stop = "internal_error", str(exc)
    except Exception as exc:
        status, stop = "internal_error", _safe_error_code(exc)
    attempts = read_objects(output / "attempts.jsonl")
    summary = summary_for(results, plan, attempts)
    if status == "completed" and (
        summary["failure_count"]
        or summary["gate_failure_count"]
        or summary["illegal_terminal_status_count"]
        or summary["executed_f_without_source_count"]
        or summary["executed_f_without_attempt_count"]
        or not summary["action_endpoint_readiness"]
    ):
        status = "completed_with_failures"
    if status == "completed" and summary["action_effect_denominator"] == 0:
        status = "not_measurable"
    complete = bool(
        status == "completed"
        and summary["usage"]["usage_status"] == "RECORDED"
        and summary["action_endpoint_readiness"]
        and not summary["executed_f_without_source_count"]
        and not summary["executed_f_without_attempt_count"]
    )
    manifest = {
        "version": VERSION,
        "mode": identity["mode"],
        "run_status": status,
        "experiment_complete": complete,
        "stop_reason": stop,
        "run_identity_hash": digest(identity),
        "action_applied": False,
        "cyborg_connected": False,
        "run_identity": copy.deepcopy(dict(identity)),
        "formal_allowed": True,
        "warning": WARNING,
    }
    summary["warning"] = WARNING
    summary.pop("summary_hash", None)
    summary["summary_hash"] = digest(summary)
    write(output / "summary.json", summary)
    write(output / "run_manifest.json", manifest)
    write(output / "metrics.json", metrics_for(results, plan))
    return manifest


__all__ = [
    "EFFECT_FIELDS",
    "FAILURE_STATUSES",
    "TERMINAL_STATUSES",
    "bounds",
    "execute",
    "good_control",
    "mask_plan",
    "metrics_for",
    "plan_for",
    "selected_mask",
    "shared_technical_classification",
    "source_provenance_ready",
    "strict_posthoc",
    "summary_for",
    "validate_posthoc_schema",
    "validate_result",
    "validate_run_inputs",
    "validate_trial",
]
