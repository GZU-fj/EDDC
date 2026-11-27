"""Bounded v2.3 runner with fail-closed action-endpoint persistence."""
from __future__ import annotations

import copy
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path

from eddc_fixed_decision_xai import runner as old
from eddc_fixed_decision_xai.provenance_v2_1_2 import valid_hash
from eddc_fixed_decision_xai.telemetry import summarize_attempts
from eddc_native_reference_xai import engine as v22

from . import endpoint, schema_v2_3 as schema
from .common import TRACK, VERSION, assert_fresh, core, digest, read_objects, write

validate_posthoc_schema = v22.validate_posthoc_schema
strict_posthoc = v22.strict_posthoc
mask_plan = v22.mask_plan
selected_mask = v22.selected_mask


def imported_posthoc(record, source, expected_binding):
    """Reuse only a strictly certified source while separating old and new cost."""
    imported = v22.imported_posthoc(record, source, expected_binding)
    if imported is None:
        return None
    certificate = imported.get("import_certificate") or {}
    source_trial_id = certificate.get("source_trial_id")
    source_attempts = [
        row for row in read_objects(Path(source) / "attempts.jsonl")
        if row.get("trial_id") == source_trial_id
    ]
    usage = summarize_attempts(source_attempts)
    imported["cost"] = {
        "current_run_api_attempts": 0,
        "current_run_prompt_tokens": 0,
        "current_run_completion_tokens": 0,
        "source_historical_api_attempts": usage.get("api_attempts"),
        "source_historical_prompt_tokens": usage.get("prompt_tokens"),
        "source_historical_completion_tokens": usage.get("completion_tokens"),
        "source_historical_usage_status": usage.get("usage_status"),
        "source_historical_estimated_cost_usd": usage.get(
            "estimated_cost_usd_recorded_usage"
        ),
        "cost_basis": usage.get("cost_basis"),
        "billing_status": usage.get("billing_status", "BILLING_UNVERIFIABLE"),
    }
    certificate["source_usage_audit"] = copy.deepcopy(imported["cost"])
    certificate["usage_treatment"] = (
        "SOURCE_HISTORICAL_USAGE_REPORTED_SEPARATELY_FROM_CURRENT_RUN"
    )
    imported["import_certificate"] = certificate
    return imported

ASSOCIATION_FIELDS = ("record_id", "episode", "step", "agent")
ENDPOINT_FIELDS = {
    "endpoint_comparison", "observed_retention_certificate", "action_endpoint_gate",
    "decision_equivalence", "strict_decision_equivalence",
}
RESERVED_RESULT_FIELDS = set(schema.TRIAL_FIELDS) | {
    "trial_id", "result_schema_version", "result_hash", "run_identity_hash",
    "source_input_hash", "transformed_input_hash", "historical_y",
    "historical_decision_view_hash", "reference_certificate_hash",
    "historical_retention_certificate_hash", "executed_F", "mask_plan_hash",
    "removed_ids", "k", *schema.EFFECT_FIELDS, *ENDPOINT_FIELDS,
}


class ResultIntegrityError(RuntimeError):
    pass


def _assoc(value: Mapping) -> dict:
    return {key: value.get(key) for key in ASSOCIATION_FIELDS}


def plan_for(records):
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
    plan = []
    for record in records:
        for method, kind, replicate in slots:
            plan.append(schema.make_trial({
                **_assoc(record), "version": VERSION, "track": TRACK,
                "method": method, "kind": kind, "replicate": replicate,
            }))
    return plan


def bounds(plan, effective_parameters):
    f_queries = sum(trial["kind"] != "posthoc" for trial in plan)
    posthoc = len(plan) - f_queries
    attempts = f_queries * 5 * 2 * 2 + posthoc * 2 * 2
    cap = max(
        effective_parameters["eddc_global"]["max_tokens"],
        effective_parameters["eddc_audit"]["max_tokens"],
        effective_parameters["posthoc"]["max_tokens"],
    )
    return {
        "trial_slots": len(plan), "f_queries": f_queries,
        "posthoc_opportunities": posthoc, "api_attempt_upper_bound": attempts,
        "token_upper_bound": attempts * (core.MAX_PROMPT_UTF8_BYTES + 1024 + cap),
        "completion_reservation_cap": cap, "bound_is_prediction": False,
    }


def _hash_valid(value: Mapping, field: str) -> bool:
    return isinstance(value, Mapping) and value.get(field) == digest(
        {key: copy.deepcopy(item) for key, item in value.items() if key != field}
    )


def source_provenance_ready(result: Mapping) -> bool:
    view = result.get("_observed_decision_view")
    certificate = result.get("observed_retention_certificate")
    if not isinstance(result.get("observed_y"), Mapping) or not isinstance(view, Mapping) or not valid_hash(view):
        return False
    if not isinstance(certificate, Mapping):
        return False
    try:
        schema.validate_retention_certificate(certificate)
    except (ValueError, TypeError):
        return False
    source_checks = certificate.get("source_checks")
    certificate_checks = certificate.get("checks")
    proof = view.get("input_proof")
    source = view.get("source")
    assoc = _assoc(result)
    proof_input = proof.get("f_input") if isinstance(proof, Mapping) else None
    return bool(
        isinstance(source_checks, Mapping) and source_checks and all(item is True for item in source_checks.values())
        and isinstance(certificate_checks, Mapping)
        and all(
            certificate_checks.get(key) is True
            for key in (
                "source_verified", "view_hash_valid", "view_mapped_without_conflict",
                "association_consistent", "input_proof_bound",
                "full_original_action", "full_final_action",
                "observed_mode", "trial_id_bound",
            )
        )
        and isinstance(proof, Mapping) and isinstance(source, Mapping)
        and view.get("association") == assoc and view.get("source_association") == assoc
        and proof.get("association") == assoc and proof.get("trial_id") == result.get("trial_id")
        and certificate.get("association") == assoc and certificate.get("mode") == "observed"
        and isinstance(source.get("file"), str) and source.get("file")
        and isinstance(source.get("file_sha256"), str) and source.get("file_sha256")
        and isinstance(source.get("row_hash"), str) and source.get("row_hash")
        and digest(proof_input) == proof.get("f_input_hash") == result.get("transformed_input_hash")
    )


def good_control(result):
    try:
        schema.validate_result(result)
    except (ValueError, TypeError):
        return False
    gate = result.get("action_endpoint_gate")
    return bool(
        result.get("kind") in ("baseline", "control")
        and result.get("method") == "shared_f_control"
        and result.get("status") == core.VALID
        and result.get("executed_F") is True
        and source_provenance_ready(result)
        and isinstance(gate, Mapping) and gate.get("status") == "PASS"
        and _hash_valid(gate, "gate_hash")
    )


def _attempts_bound(result: Mapping, attempts: list[dict]) -> bool:
    trial_id = result.get("trial_id")
    starts = [row for row in attempts if row.get("event") == "api_attempt_started" and row.get("trial_id") == trial_id]
    finishes = [row for row in attempts if row.get("event") == "api_usage" and row.get("trial_id") == trial_id]
    if not starts:
        return False
    start_ids = [row.get("global_api_attempt") for row in starts]
    finish_ids = [row.get("global_api_attempt") for row in finishes]
    if None in start_ids or len(start_ids) != len(set(start_ids)) or Counter(start_ids) != Counter(finish_ids):
        return False
    return all(
        all(row.get(key) == result.get(key) for key in ASSOCIATION_FIELDS)
        and row.get("kind") == result.get("kind")
        and row.get("method") == result.get("method")
        and row.get("replicate") == result.get("replicate")
        and row.get("version") == VERSION and row.get("track") == TRACK
        for row in starts + finishes
    ) and all(row.get("usage_status") in ("RECORDED", "NO_RESPONSE") for row in finishes)


def _measurement_ready(result: Mapping) -> bool:
    try:
        schema.validate_result(result)
    except (ValueError, TypeError):
        return False
    return bool(
        result.get("kind") in ("delete", "random_delete")
        and result.get("status") == core.VALID
        and result.get("executed_F") is True
        and type(result.get("k")) is int and result["k"] > 0
        and source_provenance_ready(result)
    )


def _measured(result_rows, field):
    return [row[field] for row in result_rows if _measurement_ready(row) and type(row.get(field)) is int and row[field] in (0, 1)]


def _controls_ready(results, plan, attempts, clean_identity):
    if not clean_identity or not plan:
        return False
    record_ids = sorted({trial["record_id"] for trial in plan})
    for record_id in record_ids:
        expected = {
            trial["kind"]: trial["trial_id"] for trial in plan
            if trial["record_id"] == record_id and trial["kind"] in ("baseline", "control")
        }
        controls = [row for row in results if row.get("record_id") == record_id and row.get("kind") in ("baseline", "control")]
        if set(expected) != {"baseline", "control"} or len(controls) != 2:
            return False
        by_kind = {row.get("kind"): row for row in controls}
        if set(by_kind) != {"baseline", "control"}:
            return False
        if any(by_kind[kind].get("trial_id") != expected[kind] for kind in expected):
            return False
        if not all(good_control(row) and _attempts_bound(row, attempts) for row in controls):
            return False
    return True


def summary_for(results, plan, attempts):
    ids = [row.get("trial_id") for row in results]
    expected = {trial["trial_id"] for trial in plan}
    actual = set(ids)
    duplicate = sorted(key for key, count in Counter(ids).items() if count > 1 and key is not None)
    foreign = sorted(key for key in actual - expected if key is not None)
    missing = sorted(expected - actual)
    usage = summarize_attempts(attempts)
    failures = [
        row for row in results
        if row.get("status") in schema.V23_FAILURE_STATUSES
        or str(row.get("status") or "").startswith(("FAILED", "BLOCKED"))
    ]
    controls = [row for row in results if row.get("kind") in ("baseline", "control")]
    f_rows = [row for row in results if row.get("kind") != "posthoc" and row.get("executed_F") is True]
    perturbations = [row for row in results if row.get("kind") in ("delete", "random_delete")]
    action = _measured(perturbations, "action_effect")
    control = _measured(perturbations, "control_decision_effect")
    disposition = _measured(perturbations, "disposition_effect")
    strict = _measured(perturbations, "strict_decision_effect")
    gate_failures = [row for row in controls if not good_control(row)]
    clean_identity = bool(
        None not in ids and len(results) == len(actual)
        and not duplicate and not foreign and not missing
    )
    readiness = _controls_ready(results, plan, attempts, clean_identity)
    summary = {
        "version": VERSION, "track": TRACK, "planned_trials": len(plan),
        "terminal_trials": len(actual & expected), "missing_trial_ids": missing,
        "duplicate_trial_ids": duplicate, "foreign_trial_ids": foreign,
        "null_trial_id_count": sum(item is None for item in ids),
        "status_counts": dict(Counter(row.get("status") for row in results)),
        "failure_count": len(failures), "illegal_terminal_status_count": sum(
            row.get("status") not in schema.V23_TERMINAL_STATUSES for row in results
        ),
        "gate_failure_count": len(gate_failures),
        "executed_f_without_source_count": sum(not source_provenance_ready(row) for row in f_rows),
        "executed_f_without_attempt_count": sum(not _attempts_bound(row, attempts) for row in f_rows),
        "imported_posthoc_count": sum(bool(row.get("import_certificate")) for row in results),
        "action_effect_denominator": len(action), "action_changed_count": sum(action),
        "action_unchanged_count": len(action) - sum(action),
        "control_decision_effect_denominator": len(control), "control_decision_changed_count": sum(control),
        "disposition_effect_denominator": len(disposition), "disposition_difference_count": sum(disposition),
        "strict_decision_effect_denominator": len(strict), "strict_decision_difference_count": sum(strict),
        "all_f_disposition_difference_count": sum(
            (row.get("endpoint_comparison") or {}).get("disposition_equivalence", {}).get("equivalent") is False
            for row in f_rows if source_provenance_ready(row)
        ),
        "control_disposition_difference_count": sum(
            (row.get("endpoint_comparison") or {}).get("disposition_equivalence", {}).get("equivalent") is False
            for row in controls if source_provenance_ready(row)
        ),
        "action_endpoint_readiness": readiness,
        "strict_decision_consistency": readiness and all(
            (row.get("strict_decision_equivalence") or {}).get("equivalent") is True for row in controls
        ),
        "usage": usage, "formal_allowed": False,
    }
    return schema.finalize_summary(summary)


def metrics_for(results, plan):
    groups = defaultdict(list)
    for row in results:
        groups[(row["method"], row["kind"], row["episode"])].append(row)
    descriptions = []
    for key, group in sorted(groups.items()):
        action = _measured(group, "action_effect")
        control = _measured(group, "control_decision_effect")
        disposition = _measured(group, "disposition_effect")
        strict = _measured(group, "strict_decision_effect")
        descriptions.append({
            "method": key[0], "kind": key[1], "episode": key[2], "terminal": len(group),
            "action_effect_denominator": len(action), "action_changed": sum(action),
            "action_unchanged": len(action) - sum(action),
            "action_effect_mean": sum(action) / len(action) if action else None,
            "control_decision_effect_denominator": len(control), "control_decision_changed": sum(control),
            "disposition_effect_denominator": len(disposition), "disposition_changed": sum(disposition),
            "strict_decision_effect_denominator": len(strict), "strict_decision_changed": sum(strict),
            "exclusion_reasons": dict(Counter(
                row.get("reason") or row.get("status") for row in group
                if row.get("kind") in ("delete", "random_delete") and row.get("action_effect") is None
            )),
        })
    pairs = []
    for record_id in sorted({row["record_id"] for row in results}):
        deletions = {row["method"]: row for row in results if row["record_id"] == record_id and row["kind"] == "delete"}
        native, posthoc = deletions.get(core.METHOD_NATIVE, {}), deletions.get(core.METHOD_POSTHOC, {})
        equal_k = bool(native and posthoc and native.get("k") == posthoc.get("k"))
        measurable = equal_k and all(_measurement_ready(row) and type(row.get("action_effect")) is int for row in (native, posthoc))
        pairs.append({
            "record_id": record_id, "native_k": native.get("k"), "posthoc_k": posthoc.get("k"),
            "equal_k": equal_k,
            "descriptive_action_effect_difference": native["action_effect"] - posthoc["action_effect"] if measurable else None,
            "reason": None if measurable else "UNEQUAL_K_OR_UNMEASURED",
        })
    return schema.finalize_metrics({
        "version": VERSION, "scope": "POST_HOC_VERIFIED_FINAL_ACTION_ENDPOINT_ONLY",
        "independent_unit": "episode", "episode_descriptions": descriptions,
        "paired_descriptions": pairs, "unexecuted_trials": len(plan) - len(results),
        "significance_tests": "NOT_PERFORMED", "ranking": "NOT_PERFORMED",
        "formal_allowed": False,
    })


def _merge_payload(base: Mapping, data: Mapping, f_input: Mapping) -> dict:
    if not isinstance(data, Mapping):
        raise ResultIntegrityError("RESULT_PAYLOAD_NOT_MAPPING")
    collisions = sorted(RESERVED_RESULT_FIELDS.intersection(data))
    if collisions:
        raise ResultIntegrityError("RESULT_PAYLOAD_RESERVED_FIELD_COLLISION")
    row = copy.deepcopy(dict(base))
    row["transformed_input_hash"] = digest(f_input)
    row.update(copy.deepcopy(dict(data)))
    return row


def _endpoint_effects(row, record, f_input, output, historical_certificate):
    endpoint_data = endpoint.evaluate_f_result(
        record, row, f_input, output, historical_certificate,
        row.get("kind") in ("baseline", "control"),
    )
    if set(endpoint_data) != {"endpoint_comparison", "observed_retention_certificate", "action_endpoint_gate"}:
        raise ResultIntegrityError("ENDPOINT_RESULT_FIELD_SET")
    row.update(copy.deepcopy(endpoint_data))
    comparison = row["endpoint_comparison"]
    row["decision_equivalence"] = copy.deepcopy(comparison["strict_decision_equivalence"])
    row["strict_decision_equivalence"] = copy.deepcopy(comparison["strict_decision_equivalence"])
    if row.get("status") == core.VALID and comparison.get("decision_measurable") is not True:
        row.update(status="UNMAPPABLE", reason="ACTION_ENDPOINT_UNMAPPABLE")
    if row.get("status") == core.VALID and not source_provenance_ready(row):
        row.update(status="UNMAPPABLE", reason="OBSERVED_SOURCE_PROVENANCE_FAILED")
    if (
        row.get("kind") in ("delete", "random_delete") and row.get("status") == core.VALID
        and row.get("executed_F") is True and type(row.get("k")) is int and row["k"] > 0
    ):
        mappings = {
            "action_effect": "action_equivalence",
            "control_decision_effect": "control_decision_equivalence",
            "disposition_effect": "disposition_equivalence",
            "strict_decision_effect": "strict_decision_equivalence",
        }
        for target, source in mappings.items():
            equivalent = comparison[source].get("equivalent")
            if type(equivalent) is not bool:
                raise ResultIntegrityError("MEASURABLE_ENDPOINT_MISSING_BOOLEAN")
            row[target] = int(not equivalent)
        row["effect"] = row["action_effect"]


def _validate_run_bindings(records, certificates, historical_certificates, identity, plan):
    schema.validate_input_collections(records, certificates, historical_certificates)
    schema.validate_identity(identity)
    if identity.get("records_hash") != digest(records):
        raise ValueError("IDENTITY_RECORDS_HASH")
    if identity.get("certificates_hash") != digest(certificates):
        raise ValueError("IDENTITY_CERTIFICATES_HASH")
    if identity.get("historical_retention_certificates_hash") != digest(historical_certificates):
        raise ValueError("IDENTITY_HISTORICAL_CERTIFICATES_HASH")
    if identity.get("plan_hash") != digest(plan):
        raise ValueError("IDENTITY_PLAN_HASH")


def execute(output, records, certificates, historical_certificates, identity,
            pipeline_factory, posthoc_factory, prompt, imports=None):
    output = Path(output)
    identity = schema.with_identity_schema(identity)
    plan = plan_for(records)
    _validate_run_bindings(records, certificates, historical_certificates, identity, plan)
    assert_fresh(output)
    output.mkdir(parents=True)
    certs = {row["record_id"]: row for row in certificates}
    historical = {row["association"]["record_id"]: row for row in historical_certificates}
    by_id = {row["record_id"]: row for row in records}
    for name, data in (
        ("records", records), ("reference_certificates", certificates),
        ("historical_retention_certificates", historical_certificates),
        ("trial_plan", plan), ("trial_plan.lock", plan),
    ):
        core.write_jsonl(output / (name + ".jsonl"), data)
    write(output / "run_identity.json", identity)
    for name in ("results", "attempts", "mask_plans"):
        core.write_jsonl(output / (name + ".jsonl"), [])
    limits = identity["budget_limits"]
    ledger = old.AttemptLedger(output / "attempts.jsonl", limits["max_api_attempts"], limits["max_total_tokens"], version=VERSION)
    results, controls, explanations, masks = [], defaultdict(dict), {}, {}
    status, stop = "running", None
    write(output / "run_manifest.json", {
        "version": VERSION, "run_status": status,
        "run_identity_hash": digest(identity), "formal_allowed": False,
    })
    try:
        for trial in plan:
            record_id, kind, method = trial["record_id"], trial["kind"], trial["method"]
            record = by_id[record_id]
            base = {
                **trial, "run_identity_hash": digest(identity), "source_input_hash": record["input_hash"],
                "historical_y": record["historical_y"],
                "historical_decision_view_hash": record["historical_decision_view"]["view_hash"],
                "reference_certificate_hash": certs[record_id]["certificate_hash"],
                "historical_retention_certificate_hash": historical[record_id]["certificate_hash"],
                "effect": None, "action_effect": None, "control_decision_effect": None,
                "disposition_effect": None, "strict_decision_effect": None, "executed_F": False,
            }
            data, f_input = None, record["frozen_f_input"]
            if kind not in ("baseline", "control") and not all(
                good_control(controls[record_id].get(control_kind, {}))
                for control_kind in ("baseline", "control")
            ):
                data = {"status": "BLOCKED", "reason": "BASELINE_OR_CONTROL_ENDPOINT_GATE_FAILED"}
            elif kind in ("delete", "random_delete"):
                posthoc = explanations.get(record_id, {})
                if posthoc.get("status") != core.VALID or (posthoc.get("adapted_explanation") or {}).get("status") not in (core.VALID, "EMPTY_EVIDENCE"):
                    data = {"status": "BLOCKED", "reason": "POSTHOC_REFERENCE_SET_UNAVAILABLE"}
                else:
                    key = (record_id, method)
                    if key not in masks:
                        selected_ids = certs[record_id]["deletion_unit_ids"] if method == core.METHOD_NATIVE else posthoc["adapted_explanation"]["evidence_unit_ids"]
                        masks[key] = mask_plan(record, selected_ids, method)
                        old.append_jsonl(output / "mask_plans.jsonl", masks[key])
                        ledger.set_context(**trial)
                        ledger.append_outcome(
                            status="MASK_PLAN_COMMITTED", mask_plan_hash=masks[key]["mask_plan_hash"],
                            next_api_attempt=ledger.api_attempts + 1,
                        )
                    mask = masks[key]
                    transformed, removed_ids = selected_mask(record, trial, mask)
                    base.update(mask_plan_hash=mask["mask_plan_hash"], removed_ids=removed_ids, k=mask["k"])
                    if transformed["status"] != core.VALID:
                        data = {"status": transformed["status"], "reason": transformed.get("reason")}
                    else:
                        f_input = transformed["input"]
            if data is None:
                if kind == "posthoc":
                    data = copy.deepcopy((imports or {}).get(record_id))
                    if data is None:
                        data = old.execute_posthoc(record, f_input, posthoc_factory, prompt, ledger, trial)
                    if data.get("status") == core.VALID:
                        data["adapted_explanation"] = strict_posthoc(data["parsed_response"], record)
                else:
                    base["executed_F"] = True
                    data = old.execute_f_query(record, f_input, pipeline_factory, ledger, trial)
            row = _merge_payload(base, data, f_input)
            if kind != "posthoc" and row.get("executed_F") is True:
                _endpoint_effects(row, record, f_input, output, historical[record_id])
            row = schema.finalize_result(row)
            if kind in ("baseline", "control"):
                controls[record_id][kind] = row
            if kind == "posthoc":
                explanations[record_id] = row
            results.append(row)
            old.append_jsonl(output / "results.jsonl", row)
            if ledger.connection_streak >= 3:
                raise old.BackendUnavailable("CONNECTION_CIRCUIT_OPEN")
        status = "completed" if records else "not_measurable"
    except old.BudgetStopped:
        status, stop = "budget_stopped", "BUDGET_OR_USAGE_LIMIT"
    except old.BackendUnavailable:
        status, stop = "backend_unavailable", "THREE_CONNECTION_ERRORS"
    except ResultIntegrityError as exc:
        status, stop = "internal_error", str(exc)
    except Exception as exc:
        status, stop = "internal_error", type(exc).__name__
    summary = summary_for(results, plan, read_objects(output / "attempts.jsonl"))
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
        status == "completed" and summary["usage"]["usage_status"] == "RECORDED"
        and summary["action_endpoint_readiness"] and not summary["executed_f_without_source_count"]
        and not summary["executed_f_without_attempt_count"]
    )
    manifest = {
        "version": VERSION, "run_status": status, "experiment_complete": complete,
        "stop_reason": stop, "run_identity_hash": digest(identity), "run_identity": identity,
        "formal_allowed": False,
    }
    write(output / "summary.json", summary)
    write(output / "run_manifest.json", manifest)
    write(output / "metrics.json", metrics_for(results, plan))
    return manifest
