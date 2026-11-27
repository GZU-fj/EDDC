"""Independent read-only verification for persisted v2.3 endpoint runs."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from eddc_fixed_decision_xai.provenance_v2_1_2 import build_view, valid_hash

from . import endpoint, schema_v2_3 as schema
from .common import TRACK, VERSION, core, digest, load, read_objects
from .engine_v2_3 import (
    _attempts_bound,
    good_control,
    mask_plan,
    metrics_for,
    plan_for,
    selected_mask,
    source_provenance_ready,
    strict_posthoc,
    summary_for,
    validate_posthoc_schema,
)

ASSOCIATION_FIELDS = ("record_id", "episode", "step", "agent")
EFFECT_MAP = {
    "action_effect": "action_equivalence",
    "control_decision_effect": "control_decision_equivalence",
    "disposition_effect": "disposition_equivalence",
    "strict_decision_effect": "strict_decision_equivalence",
}

finalize_validation = schema.finalize_validation
validate_validation = schema.validate_validation


def _assoc(value: Mapping) -> dict:
    return {key: value.get(key) for key in ASSOCIATION_FIELDS}


def _result_source(output: Path, row: Mapping, record: Mapping, f_input: Mapping):
    view = row.get("_observed_decision_view")
    if not isinstance(view, Mapping) or not valid_hash(view):
        return False, None
    payload, checks = endpoint.observed_payload(output, row)
    if not checks or not all(item is True for item in checks.values()) or payload is None:
        return False, payload
    try:
        source = view["source"]
        path = (output / source["file"]).resolve()
        envelope = load(path)
        assoc = _assoc(record)
        rebuilt = build_view(
            row["observed_y"], payload, assoc, source,
            envelope["association"], envelope["input_proof"],
        )
        proof = envelope.get("input_proof") or {}
        ok = bool(
            rebuilt == view and envelope.get("pipeline_output") == row.get("raw_response")
            and envelope.get("selected_y") == row.get("observed_y")
            and envelope.get("association") == assoc
            and proof.get("association") == assoc
            and proof.get("f_input") == f_input
            and proof.get("f_input_hash") == digest(f_input)
            and proof.get("trial_id") == row.get("trial_id")
            and source_provenance_ready(row)
        )
        return ok, payload
    except (OSError, ValueError, KeyError, TypeError):
        return False, payload


def _exact_control_rows(results, plan, record_id):
    expected = {
        trial["kind"]: trial["trial_id"] for trial in plan
        if trial["record_id"] == record_id and trial["kind"] in ("baseline", "control")
    }
    rows = [
        row for row in results
        if row.get("record_id") == record_id and row.get("kind") in ("baseline", "control")
    ]
    if set(expected) != {"baseline", "control"} or len(rows) != 2:
        return None
    by_kind = {row.get("kind"): row for row in rows}
    if set(by_kind) != {"baseline", "control"}:
        return None
    if any(by_kind[kind].get("trial_id") != expected[kind] for kind in expected):
        return None
    return by_kind


def evaluate(output, records, certificates, historical_certificates, identity, imports=None):
    report = {
        "schema_version": schema.SCHEMAS["validation"],
        "version": VERSION, "status": "FAIL", "exit_code": 2,
        "structural_pass": False, "technical_complete": False,
        "action_endpoint_readiness": False,
        "strict_decision_consistency": False,
        "disposition_difference_count": 0,
        "reference_coverage": (identity or {}).get("reference_coverage") if isinstance(identity, Mapping) else None,
        "exploratory_success": False,
        "original_native_readiness": (identity or {}).get("original_native_readiness") if isinstance(identity, Mapping) else None,
        "formal_allowed": False, "errors": [], "metrics_status": "NOT_COMPUTED",
    }
    metrics = None

    def check(ok, code, subject=None):
        if not ok:
            report["errors"].append(code + ((":" + str(subject)) if subject is not None else ""))

    try:
        output = Path(output)
        identity = schema.with_identity_schema(identity)
        schema.validate_input_collections(records, certificates, historical_certificates)
        plan = plan_for(records)
        for trial in plan:
            schema.validate_trial(trial)
        check(identity.get("records_hash") == digest(records), "IDENTITY_RECORDS_HASH")
        check(identity.get("certificates_hash") == digest(certificates), "IDENTITY_CERTIFICATES_HASH")
        check(identity.get("historical_retention_certificates_hash") == digest(historical_certificates), "IDENTITY_HISTORICAL_CERTIFICATES_HASH")
        check(identity.get("plan_hash") == digest(plan), "IDENTITY_PLAN_HASH")
        check(load(output / "run_identity.json") == identity, "IDENTITY_MISMATCH")
        check(identity.get("version") == VERSION and identity.get("track") == TRACK, "CROSS_VERSION")
        frozen = (
            ("records", records), ("reference_certificates", certificates),
            ("historical_retention_certificates", historical_certificates),
            ("trial_plan", plan), ("trial_plan.lock", plan),
        )
        for name, data in frozen:
            check(read_objects(output / (name + ".jsonl")) == data, "FROZEN_" + name.upper() + "_MISMATCH")
        results = read_objects(output / "results.jsonl")
        attempts = read_objects(output / "attempts.jsonl")
        manifest = load(output / "run_manifest.json")
        if not isinstance(manifest, Mapping):
            raise ValueError("MANIFEST_OBJECT_REQUIRED")
        expected = {trial["trial_id"]: trial for trial in plan}
        by_id = {record["record_id"]: record for record in records}
        certs = {row["record_id"]: row for row in certificates}
        historical = {row["association"]["record_id"]: row for row in historical_certificates}
        for record in records:
            rebuilt = endpoint.historical_retention_certificate(record)
            check(historical[record["record_id"]] == rebuilt, "HISTORICAL_RETENTION_CERTIFICATE_MISMATCH", record["record_id"])
        for index, row in enumerate(results):
            try:
                schema.validate_result(row)
            except (ValueError, TypeError) as exc:
                check(False, "RESULT_SCHEMA_" + str(exc), index)
        summary = summary_for(results, plan, attempts)
        saved_summary = load(output / "summary.json")
        try:
            schema.validate_summary(saved_summary)
        except (ValueError, TypeError) as exc:
            check(False, "SUMMARY_SCHEMA_" + str(exc))
        check(saved_summary == summary, "SUMMARY_MISMATCH")
        check(
            not summary["duplicate_trial_ids"] and not summary["foreign_trial_ids"]
            and not summary.get("null_trial_id_count"),
            "TRIAL_IDENTITY_ERROR",
        )
        check(
            manifest.get("run_identity_hash") == digest(identity)
            and manifest.get("run_identity") == identity,
            "MANIFEST_IDENTITY",
        )
        usage = summary["usage"]
        check(
            not usage["identity_errors"] and not usage["foreign_attempt_ids"]
            and not any(usage["duplicate_attempt_ids"].values()),
            "ATTEMPT_IDENTITY",
        )
        started_attempts = [row for row in attempts if row.get("event") == "api_attempt_started"]
        for attempt in started_attempts:
            trial = expected.get(attempt.get("trial_id"))
            check(trial is not None, "ATTEMPT_FOREIGN_TRIAL", attempt.get("global_api_attempt"))
            if trial is not None:
                check(
                    all(attempt.get(key) == trial.get(key) for key in ASSOCIATION_FIELDS)
                    and all(attempt.get(key) == trial.get(key) for key in ("kind", "method", "replicate", "version", "track")),
                    "ATTEMPT_TRIAL_ASSOCIATION",
                    attempt.get("global_api_attempt"),
                )
        mask_rows = read_objects(output / "mask_plans.jsonl")
        masks = {(row.get("record_id"), row.get("method")): row for row in mask_rows}
        check(len(masks) == len(mask_rows), "DUPLICATE_MASK_PLAN")
        seen, used_masks, rebuilt_source = {}, set(), {}
        for index, row in enumerate(results):
            trial_id = row.get("trial_id")
            trial = expected.get(trial_id)
            if trial is None:
                continue
            record_id = trial["record_id"]
            record = by_id[record_id]
            kind, method = trial["kind"], trial["method"]
            check(all(row.get(key) == value for key, value in trial.items()), "RESULT_TRIAL_FIELDS", trial_id)
            check(row.get("run_identity_hash") == digest(identity), "RESULT_IDENTITY", trial_id)
            check(
                row.get("historical_y") == record["historical_y"]
                and row.get("source_input_hash") == record["input_hash"],
                "F_OR_Y_CHANGED", trial_id,
            )
            check(row.get("reference_certificate_hash") == certs[record_id]["certificate_hash"], "CERTIFICATE_REFERENCE", trial_id)
            check(row.get("historical_retention_certificate_hash") == historical[record_id]["certificate_hash"], "HISTORICAL_RETENTION_REFERENCE", trial_id)
            check(row.get("historical_decision_view_hash") == record["historical_decision_view"]["view_hash"], "HISTORICAL_VIEW_REFERENCE", trial_id)
            f_input = record["frozen_f_input"]
            controls = _exact_control_rows(list(seen.values()), plan, record_id)
            controls_ok = bool(
                controls and all(good_control(item) and _attempts_bound(item, attempts) for item in controls.values())
            )
            if kind not in ("baseline", "control") and not controls_ok:
                check(
                    row.get("status") == "BLOCKED" and row.get("executed_F") is False
                    and all(row.get(field) is None for field in schema.EFFECT_FIELDS),
                    "DEPENDENCY_BYPASS", trial_id,
                )
            if kind == "posthoc" and row.get("status") == core.VALID:
                parsed = row.get("parsed_response")
                try:
                    validate_posthoc_schema(parsed)
                except (ValueError, TypeError):
                    check(False, "POSTHOC_SCHEMA", trial_id)
                check(row.get("adapted_explanation") == strict_posthoc(parsed, record), "POSTHOC_ADAPTER_MISMATCH", trial_id)
                try:
                    raw_matches = bool(row.get("raw_response")) and json.loads(row["raw_response"][-1]) == parsed
                except (ValueError, TypeError, json.JSONDecodeError):
                    raw_matches = False
                check(raw_matches, "POSTHOC_RAW_MISMATCH", trial_id)
                if row.get("import_certificate"):
                    expected_import = (imports or {}).get(record_id)
                    check(
                        expected_import is not None
                        and all(row.get(key) == value for key, value in (expected_import or {}).items()),
                        "IMPORT_SOURCE_CHANGED", trial_id,
                    )
                    check(
                        not any(item.get("trial_id") == trial_id and item.get("event") == "api_attempt_started" for item in attempts),
                        "IMPORTED_USAGE_COUNTED_AS_NEW", trial_id,
                    )
                else:
                    returned = [item for item in attempts if item.get("trial_id") == trial_id and item.get("status") == "RETURNED"]
                    accepted = [
                        item for item in attempts if item.get("trial_id") == trial_id
                        and item.get("status") == "SCHEMA_VALIDATED"
                        and item.get("schema_validation_status") == "VALID"
                    ]
                    check(
                        bool(returned) and returned[-1].get("raw_response") == row["raw_response"][-1]
                        and len(accepted) == 1
                        and returned[-1].get("global_api_attempt") == accepted[0].get("global_api_attempt"),
                        "POSTHOC_ACCEPTED_SOURCE", trial_id,
                    )
            if kind in ("delete", "random_delete") and row.get("mask_plan_hash"):
                posthoc_rows = [
                    item for item in seen.values()
                    if item.get("record_id") == record_id and item.get("kind") == "posthoc"
                ]
                check(
                    controls_ok and len(posthoc_rows) == 1 and posthoc_rows[0].get("status") == core.VALID,
                    "DELETE_DEPENDENCY", trial_id,
                )
                if len(posthoc_rows) == 1:
                    ids = certs[record_id]["deletion_unit_ids"] if method == core.METHOD_NATIVE else posthoc_rows[0]["adapted_explanation"]["evidence_unit_ids"]
                    rebuilt_mask = mask_plan(record, ids, method)
                    saved_mask = masks.get((record_id, method))
                    used_masks.add((record_id, method))
                    check(saved_mask == rebuilt_mask and row.get("mask_plan_hash") == rebuilt_mask["mask_plan_hash"], "MASK_CHANGED", trial_id)
                    commits = [
                        (attempt_index, item) for attempt_index, item in enumerate(attempts)
                        if item.get("status") == "MASK_PLAN_COMMITTED"
                        and item.get("mask_plan_hash") == rebuilt_mask["mask_plan_hash"]
                    ]
                    starts = [
                        attempt_index for attempt_index, item in enumerate(attempts)
                        if item.get("trial_id") == trial_id and item.get("event") == "api_attempt_started"
                    ]
                    check(len(commits) == 1 and all(commits[0][0] < item for item in starts), "MASK_NOT_COMMITTED_BEFORE_API", trial_id)
                    transformed, removed_ids = selected_mask(record, trial, rebuilt_mask)
                    check(row.get("removed_ids") == removed_ids and row.get("k") == rebuilt_mask["k"], "MASK_IDS_CHANGED", trial_id)
                    if transformed["status"] == core.VALID:
                        f_input = transformed["input"]
                    else:
                        check(
                            row.get("status") == transformed["status"] and row.get("executed_F") is False
                            and all(row.get(field) is None for field in schema.EFFECT_FIELDS),
                            "INVALID_MASK_MEASURED", trial_id,
                        )
            check(row.get("transformed_input_hash") == digest(f_input), "TRANSFORMED_INPUT_HASH", trial_id)
            source_ok = False
            if row.get("executed_F") is True:
                check(_attempts_bound(row, attempts), "EXECUTED_F_ATTEMPT_MISSING", trial_id)
                source_ok, _ = _result_source(output, row, record, f_input)
                rebuilt_source[trial_id] = source_ok
                check(source_ok, "EXECUTED_F_SOURCE_INVALID", trial_id)
            elif row.get("observed_y") is not None or row.get("_observed_decision_view") is not None:
                check(False, "UNEXECUTED_F_HAS_DECISION_SOURCE", trial_id)
            if row.get("status") == core.VALID and kind != "posthoc":
                check(row.get("executed_F") is True and isinstance(row.get("observed_y"), Mapping), "VALID_F_RESULT_INCOMPLETE", trial_id)
                check(source_ok, "VALID_F_SOURCE_INVALID", trial_id)
            if row.get("executed_F") is True and isinstance(row.get("observed_y"), Mapping) and source_ok:
                expected_endpoint = endpoint.evaluate_f_result(
                    record, row, f_input, output, historical[record_id],
                    kind in ("baseline", "control"),
                )
                check(row.get("endpoint_comparison") == expected_endpoint["endpoint_comparison"], "ENDPOINT_COMPARISON", trial_id)
                check(row.get("observed_retention_certificate") == expected_endpoint["observed_retention_certificate"], "OBSERVED_RETENTION_CERTIFICATE", trial_id)
                check(row.get("action_endpoint_gate") == expected_endpoint["action_endpoint_gate"], "ENDPOINT_GATE", trial_id)
                strict = expected_endpoint["endpoint_comparison"]["strict_decision_equivalence"]
                check(
                    row.get("strict_decision_equivalence") == strict
                    and row.get("decision_equivalence") == strict,
                    "STRICT_COMPARISON_CHANGED", trial_id,
                )
                for field, comparison_field in EFFECT_MAP.items():
                    equivalent = expected_endpoint["endpoint_comparison"][comparison_field].get("equivalent")
                    expected_effect = (
                        int(not equivalent)
                        if kind in ("delete", "random_delete") and row.get("status") == core.VALID
                        and type(row.get("k")) is int and row["k"] > 0 and type(equivalent) is bool
                        else None
                    )
                    check(row.get(field) == expected_effect, field.upper() + "_MISMATCH", trial_id)
                check(row.get("effect") == row.get("action_effect"), "LEGACY_EFFECT_NOT_ACTION_ENDPOINT", trial_id)
            elif any(row.get(field) is not None for field in schema.EFFECT_FIELDS):
                check(False, "UNVERIFIED_EFFECT", trial_id)
            seen[trial_id] = row
        for record_id, method in set(masks) - used_masks:
            posthoc_rows = [item for item in seen.values() if item.get("record_id") == record_id and item.get("kind") == "posthoc"]
            controls = _exact_control_rows(list(seen.values()), plan, record_id)
            permitted = bool(
                record_id in by_id and method in (core.METHOD_NATIVE, core.METHOD_POSTHOC)
                and len(posthoc_rows) == 1 and posthoc_rows[0].get("status") == core.VALID
                and controls and all(good_control(item) and _attempts_bound(item, attempts) for item in controls.values())
            )
            check(permitted, "UNREFERENCED_MASK_PLAN", record_id + ":" + str(method))
            if permitted:
                ids = certs[record_id]["deletion_unit_ids"] if method == core.METHOD_NATIVE else posthoc_rows[0]["adapted_explanation"]["evidence_unit_ids"]
                rebuilt = mask_plan(by_id[record_id], ids, method)
                check(masks[(record_id, method)] == rebuilt, "PENDING_MASK_CHANGED", record_id)
                check(
                    sum(
                        item.get("status") == "MASK_PLAN_COMMITTED"
                        and item.get("mask_plan_hash") == rebuilt["mask_plan_hash"]
                        for item in attempts
                    ) == 1,
                    "PENDING_MASK_COMMIT_MISSING", record_id,
                )
        clean_trial_identity = bool(
            not summary["missing_trial_ids"] and not summary["duplicate_trial_ids"]
            and not summary["foreign_trial_ids"] and not summary.get("null_trial_id_count")
            and len(results) == len(plan)
        )
        controls_rebuilt = clean_trial_identity
        strict_rebuilt = clean_trial_identity
        for record_id in by_id:
            controls = _exact_control_rows(results, plan, record_id)
            record_ready = bool(
                controls and all(
                    good_control(row) and _attempts_bound(row, attempts)
                    and rebuilt_source.get(row["trial_id"]) is True
                    for row in controls.values()
                )
            )
            controls_rebuilt = controls_rebuilt and record_ready
            strict_rebuilt = strict_rebuilt and record_ready and all(
                (row.get("strict_decision_equivalence") or {}).get("equivalent") is True
                for row in (controls or {}).values()
            )
        check(summary["action_endpoint_readiness"] is controls_rebuilt, "ACTION_ENDPOINT_READINESS_REBUILD_MISMATCH")
        check(summary["strict_decision_consistency"] is strict_rebuilt, "STRICT_CONSISTENCY_REBUILD_MISMATCH")
        report["structural_pass"] = not report["errors"]
        if report["structural_pass"]:
            metrics = metrics_for(results, plan)
            saved_metrics = load(output / "metrics.json")
            try:
                schema.validate_metrics(saved_metrics)
            except (ValueError, TypeError) as exc:
                check(False, "METRICS_SCHEMA_" + str(exc))
            check(saved_metrics == metrics, "METRICS_MISMATCH")
            report["metrics_status"] = "DESCRIPTIVE_ACTION_ENDPOINT_ONLY"
        report["structural_pass"] = not report["errors"]
        legal_terminal = bool(results) and all(row.get("status") in schema.V23_TERMINAL_STATUSES for row in results)
        no_attempt_identity_error = bool(
            not usage["identity_errors"] and not usage["foreign_attempt_ids"]
            and not any(usage["duplicate_attempt_ids"].values())
        )
        all_executed_bound = all(
            _attempts_bound(row, attempts) and rebuilt_source.get(row.get("trial_id")) is True
            for row in results if row.get("executed_F") is True
        )
        terminal_complete = bool(
            report["structural_pass"] and records and clean_trial_identity and legal_terminal
            and summary["failure_count"] == 0 and summary["illegal_terminal_status_count"] == 0
            and usage["usage_status"] == "RECORDED" and no_attempt_identity_error
            and all_executed_bound and controls_rebuilt
            and manifest.get("run_status") == "completed"
            and manifest.get("experiment_complete") is True
        )
        report.update(
            summary_exact_match=saved_summary == summary, usage=usage,
            missing=len(summary["missing_trial_ids"]), run_status=manifest.get("run_status"),
            technical_complete=terminal_complete,
            action_endpoint_readiness=controls_rebuilt,
            strict_decision_consistency=strict_rebuilt,
            disposition_difference_count=summary["all_f_disposition_difference_count"],
            valid_action_effect_denominator=summary["action_effect_denominator"],
        )
        if metrics is not None and not terminal_complete:
            report["metrics_status"] = "PARTIAL_DIAGNOSTIC"
        report["exploratory_success"] = bool(
            terminal_complete and controls_rebuilt
            and summary["action_effect_denominator"] > 0
        )
        if report["exploratory_success"]:
            report.update(status="PASS", exit_code=0)
        if manifest.get("run_status") == "internal_error":
            report.update(status="FAIL", exit_code=3)
            report["errors"].append("RUN_INTERNAL_ERROR")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report["errors"].append("INPUT_OR_SCHEMA_ERROR:" + str(exc))
    except Exception as exc:
        report["exit_code"] = 3
        report["errors"].append("INTERNAL_ERROR:" + type(exc).__name__)
    report["errors"] = sorted(set(report["errors"]))
    if report["errors"]:
        report.update(
            structural_pass=False,
            technical_complete=False,
            exploratory_success=False,
            status="FAIL",
        )
    return schema.finalize_validation(report), metrics
