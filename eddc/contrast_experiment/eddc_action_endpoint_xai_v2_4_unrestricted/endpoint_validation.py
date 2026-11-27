"""Independent read-only validation for v2.4 endpoint runs."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eddc_action_endpoint_xai import endpoint as frozen_endpoint
from eddc_fixed_decision_xai.provenance_v2_1_2 import build_view, valid_hash

from .common import ROOT, TRACK, VERSION, digest, load, read_objects
from . import endpoint_runner as runner
from . import budget_validation


VALIDATION_SCHEMA = "eddc-action-endpoint-xai-validation-v2.4"
EFFECT_MAP = {
    "action_effect": "action_equivalence",
    "control_decision_effect": "control_decision_equivalence",
    "disposition_effect": "disposition_equivalence",
    "strict_decision_effect": "strict_decision_equivalence",
}


def _assoc(value: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value.get(key) for key in runner.ASSOCIATION_FIELDS}


def _result_source(
    output: Path,
    row: Mapping[str, Any],
    record: Mapping[str, Any],
    f_input: Mapping[str, Any],
) -> tuple[bool, Mapping[str, Any] | None]:
    view = row.get("_observed_decision_view")
    if not isinstance(view, Mapping) or not valid_hash(view):
        return False, None
    source = view.get("source")
    if not isinstance(source, Mapping):
        return False, None
    base = Path(output).resolve()
    path = frozen_endpoint._safe_source_path(
        base, source, base / "decision_sources"
    )
    if path is None or not path.is_file():
        return False, None
    try:
        envelope = load(path)
    except (OSError, ValueError, TypeError):
        return False, None
    if not isinstance(envelope, Mapping):
        return False, None
    payload, checks = frozen_endpoint.observed_payload(output, row)
    if (
        not checks
        or not all(item is True for item in checks.values())
        or payload is None
    ):
        return False, payload
    try:
        assoc = _assoc(record)
        envelope_association = envelope.get("association")
        proof = envelope.get("input_proof")
        if not isinstance(envelope_association, Mapping) or not isinstance(
            proof, Mapping
        ):
            return False, payload
        rebuilt = build_view(
            row["observed_y"],
            payload,
            assoc,
            source,
            envelope_association,
            proof,
        )
        ok = bool(
            rebuilt == view
            and envelope.get("pipeline_output") == row.get("raw_response")
            and envelope.get("selected_y") == row.get("observed_y")
            and envelope.get("association") == assoc
            and proof.get("association") == assoc
            and proof.get("f_input") == f_input
            and proof.get("f_input_hash") == digest(f_input)
            and proof.get("trial_id") == row.get("trial_id")
            and runner.source_provenance_ready(row)
        )
        return ok, payload
    except (OSError, ValueError, KeyError, TypeError):
        return False, payload


def _exact_controls(
    results: Sequence[Mapping[str, Any]],
    plan: Sequence[Mapping[str, Any]],
    record_id: str,
) -> dict[str, Mapping[str, Any]] | None:
    expected = {
        trial["kind"]: trial["trial_id"]
        for trial in plan
        if trial["record_id"] == record_id
        and trial["kind"] in ("baseline", "control")
    }
    rows = [
        row
        for row in results
        if row.get("record_id") == record_id
        and row.get("kind") in ("baseline", "control")
    ]
    if set(expected) != {"baseline", "control"} or len(rows) != 2:
        return None
    by_kind = {row.get("kind"): row for row in rows}
    if set(by_kind) != {"baseline", "control"}:
        return None
    if any(by_kind[kind].get("trial_id") != expected[kind] for kind in expected):
        return None
    return by_kind


def evaluate(
    output: Path,
    records: Sequence[Mapping[str, Any]],
    certificates: Sequence[Mapping[str, Any]],
    historical_certificates: Sequence[Mapping[str, Any]],
    identity: Mapping[str, Any],
    imports: Mapping[str, Mapping[str, Any]] | None = None,
    root: Path = ROOT,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    report: dict[str, Any] = {
        "schema_version": VALIDATION_SCHEMA,
        "version": VERSION,
        "status": "FAIL",
        "exit_code": 2,
        "structural_pass": False,
        "technical_complete": False,
        "shared_technical_complete": False,
        "shared_technical_details": None,
        "semantic_drift_only": False,
        "action_endpoint_readiness": False,
        "strict_decision_consistency": False,
        "disposition_difference_count": 0,
        "reference_coverage": identity.get("reference_coverage")
        if isinstance(identity, Mapping)
        else None,
        "exploratory_success": False,
        "original_native_readiness": identity.get("original_native_readiness")
        if isinstance(identity, Mapping)
        else None,
        "formal_allowed": True,
        "errors": [],
        "metrics_status": "NOT_COMPUTED",
        "budget_audit": None,
    }
    metrics = None

    def check(ok: Any, code: str, subject: Any = None) -> None:
        if ok is not True:
            report["errors"].append(
                code + ((":" + str(subject)) if subject is not None else "")
            )

    try:
        root = Path(root).resolve()
        output = Path(output).resolve()
        plan = runner.plan_for(records)
        runner.validate_run_inputs(
            records, certificates, historical_certificates, identity, plan, root
        )
        check(load(output / "run_identity.json") == identity, "IDENTITY_MISMATCH")
        check(
            identity.get("version") == VERSION
            and identity.get("track") == TRACK
            and identity.get("formal_allowed") is True,
            "CROSS_VERSION_OR_SCOPE",
        )
        for name, values in (
            ("records", records),
            ("reference_certificates", certificates),
            ("historical_retention_certificates", historical_certificates),
            ("trial_plan", plan),
            ("trial_plan.lock", plan),
        ):
            check(
                read_objects(output / (name + ".jsonl")) == list(values),
                "FROZEN_" + name.upper() + "_MISMATCH",
            )

        results = read_objects(output / "results.jsonl")
        attempts = read_objects(output / "attempts.jsonl")
        if identity.get("mock_only") is True:
            budget_audit = budget_validation.mock_audit(attempts, identity)
        else:
            budget_audit = budget_validation.evaluate(
                output, attempts, identity, root
            )
        report["budget_audit"] = budget_audit
        check(budget_audit.get("status") in {"PASS", "NOT_APPLICABLE_MOCK"}, "BUDGET_AUDIT_FAILED")
        mask_rows = read_objects(output / "mask_plans.jsonl")
        manifest = load(output / "run_manifest.json")
        saved_summary = load(output / "summary.json")
        saved_metrics = load(output / "metrics.json")
        if not isinstance(manifest, Mapping):
            raise ValueError("MANIFEST_OBJECT_REQUIRED")

        expected = {trial["trial_id"]: trial for trial in plan}
        by_id = {record["record_id"]: record for record in records}
        certs = {row["record_id"]: row for row in certificates}
        historical = {
            row["association"]["record_id"]: row
            for row in historical_certificates
        }
        check(len(expected) == len(plan), "DUPLICATE_PLAN_IDENTITY")
        check(len(by_id) == len(records), "DUPLICATE_RECORD_IDENTITY")
        check(len(certs) == len(records), "DUPLICATE_REFERENCE_CERTIFICATE")
        check(
            len(historical) == len(records),
            "DUPLICATE_HISTORICAL_RETENTION_CERTIFICATE",
        )
        for record in records:
            record_id = record["record_id"]
            check(
                historical.get(record_id)
                == frozen_endpoint.historical_retention_certificate(record, root),
                "HISTORICAL_RETENTION_CERTIFICATE_MISMATCH",
                record_id,
            )

        for index, row in enumerate(results):
            try:
                runner.validate_result(row)
            except (ValueError, TypeError) as exc:
                check(False, "RESULT_SCHEMA_" + str(exc), index)

        rebuilt_summary = runner.summary_for(results, plan, attempts)
        check(saved_summary == rebuilt_summary, "SUMMARY_MISMATCH")
        result_ids = [row.get("trial_id") for row in results]
        duplicate_results = sorted(
            key
            for key, count in Counter(result_ids).items()
            if key is not None and count > 1
        )
        check(None not in result_ids, "NULL_RESULT_TRIAL_ID")
        check(not duplicate_results, "DUPLICATE_RESULT_TRIAL_ID")
        check(not (set(result_ids) - set(expected)), "FOREIGN_RESULT_TRIAL_ID")

        usage = rebuilt_summary["usage"]
        check(
            not usage.get("identity_errors")
            and not usage.get("foreign_attempt_ids")
            and not any((usage.get("duplicate_attempt_ids") or {}).values()),
            "ATTEMPT_IDENTITY",
        )
        for attempt in (
            item for item in attempts if item.get("event") == "api_attempt_started"
        ):
            trial = expected.get(attempt.get("trial_id"))
            check(
                trial is not None,
                "ATTEMPT_FOREIGN_TRIAL",
                attempt.get("global_api_attempt"),
            )
            if trial is not None:
                check(
                    all(
                        attempt.get(key) == trial.get(key)
                        for key in (
                            *runner.ASSOCIATION_FIELDS,
                            "version",
                            "track",
                            "method",
                            "kind",
                            "replicate",
                        )
                    ),
                    "ATTEMPT_TRIAL_ASSOCIATION",
                    attempt.get("global_api_attempt"),
                )

        masks = {
            (row.get("record_id"), row.get("method")): row for row in mask_rows
        }
        check(len(masks) == len(mask_rows), "DUPLICATE_MASK_PLAN")
        seen: dict[str, Mapping[str, Any]] = {}
        rebuilt_sources: dict[str, bool] = {}
        for row in results:
            trial_id = row.get("trial_id")
            trial = expected.get(trial_id)
            if trial is None:
                continue
            record_id = trial["record_id"]
            record = by_id[record_id]
            kind, method = trial["kind"], trial["method"]
            check(
                all(row.get(key) == value for key, value in trial.items()),
                "RESULT_TRIAL_FIELDS",
                trial_id,
            )
            check(
                row.get("run_identity_hash") == digest(identity),
                "RESULT_IDENTITY",
                trial_id,
            )
            check(
                row.get("historical_y") == record["historical_y"]
                and row.get("source_input_hash") == record["input_hash"],
                "F_OR_Y_CHANGED",
                trial_id,
            )
            check(
                row.get("reference_certificate_hash")
                == certs[record_id]["certificate_hash"],
                "REFERENCE_CERTIFICATE_CHANGED",
                trial_id,
            )
            check(
                row.get("historical_retention_certificate_hash")
                == historical[record_id]["certificate_hash"],
                "HISTORICAL_RETENTION_REFERENCE_CHANGED",
                trial_id,
            )
            controls = _exact_controls(list(seen.values()), plan, record_id)
            controls_ok = bool(
                controls
                and all(
                    runner.good_control(item)
                    and runner._attempts_bound(item, attempts)
                    for item in controls.values()
                )
            )
            if kind not in ("baseline", "control") and not controls_ok:
                check(
                    row.get("status") == "BLOCKED"
                    and row.get("executed_F") is False
                    and all(row.get(field) is None for field in runner.EFFECT_FIELDS),
                    "DEPENDENCY_BYPASS",
                    trial_id,
                )
            if kind == "posthoc" and row.get("status") == "VALID":
                parsed = row.get("parsed_response")
                try:
                    runner.validate_posthoc_schema(parsed)
                except (ValueError, TypeError):
                    check(False, "POSTHOC_SCHEMA", trial_id)
                check(
                    row.get("adapted_explanation")
                    == runner.strict_posthoc(parsed, record),
                    "POSTHOC_ADAPTER_MISMATCH",
                    trial_id,
                )
                try:
                    raw_matches = bool(row.get("raw_response")) and json.loads(
                        row["raw_response"][-1]
                    ) == parsed
                except (ValueError, TypeError, json.JSONDecodeError):
                    raw_matches = False
                check(raw_matches, "POSTHOC_RAW_MISMATCH", trial_id)
                if not row.get("import_certificate"):
                    check(
                        runner._attempts_bound(row, attempts),
                        "FRESH_POSTHOC_ATTEMPT_MISSING",
                        trial_id,
                    )

                if row.get("import_certificate"):
                    imported = (imports or {}).get(record_id)
                    check(
                        imported is not None
                        and all(row.get(key) == value for key, value in (imported or {}).items()),
                        "IMPORT_SOURCE_CHANGED",
                        trial_id,
                    )
                    check(
                        not any(
                            item.get("trial_id") == trial_id
                            and item.get("event") == "api_attempt_started"
                            for item in attempts
                        ),
                        "IMPORTED_USAGE_COUNTED_AS_NEW",
                        trial_id,
                    )
            f_input = record["frozen_f_input"]
            if kind in ("delete", "random_delete") and row.get("mask_plan_hash"):
                posthoc_rows = [
                    item
                    for item in seen.values()
                    if item.get("record_id") == record_id
                    and item.get("kind") == "posthoc"
                ]
                check(
                    controls_ok
                    and len(posthoc_rows) == 1
                    and posthoc_rows[0].get("status") == "VALID",
                    "DELETE_DEPENDENCY",
                    trial_id,
                )
                if len(posthoc_rows) == 1:
                    ids = (
                        certs[record_id]["deletion_unit_ids"]
                        if method == "eddc_native"
                        else posthoc_rows[0]["adapted_explanation"]["evidence_unit_ids"]
                    )
                    rebuilt_mask = runner.mask_plan(record, ids, method)
                    saved_mask = masks.get((record_id, method))
                    check(
                        saved_mask == rebuilt_mask
                        and row.get("mask_plan_hash")
                        == rebuilt_mask["mask_plan_hash"],
                        "MASK_CHANGED",
                        trial_id,
                    )
                    commits = [
                        index
                        for index, item in enumerate(attempts)
                        if item.get("status") == "MASK_PLAN_COMMITTED"
                        and item.get("mask_plan_hash")
                        == rebuilt_mask["mask_plan_hash"]
                    ]
                    starts = [
                        index
                        for index, item in enumerate(attempts)
                        if item.get("trial_id") == trial_id
                        and item.get("event") == "api_attempt_started"
                    ]
                    check(
                        len(commits) == 1
                        and all(commits[0] < index for index in starts),
                        "MASK_NOT_COMMITTED_BEFORE_API",
                        trial_id,
                    )
                    transformed, removed_ids = runner.selected_mask(
                        record, trial, rebuilt_mask
                    )
                    check(
                        row.get("removed_ids") == removed_ids
                        and row.get("k") == rebuilt_mask["k"],
                        "MASK_IDS_CHANGED",
                        trial_id,
                    )
                    if transformed["status"] == "VALID":
                        f_input = transformed["input"]
                    else:
                        check(
                            row.get("status") == transformed["status"]
                            and row.get("executed_F") is False
                            and all(
                                row.get(field) is None
                                for field in runner.EFFECT_FIELDS
                            ),
                            "INVALID_MASK_MEASURED",
                            trial_id,
                        )
            check(
                row.get("transformed_input_hash") == digest(f_input),
                "TRANSFORMED_INPUT_HASH",
                trial_id,
            )
            source_ok = False
            if row.get("executed_F") is True:
                check(
                    runner._attempts_bound(row, attempts),
                    "EXECUTED_F_ATTEMPT_MISSING",
                    trial_id,
                )
                source_ok, _ = _result_source(output, row, record, f_input)
                rebuilt_sources[trial_id] = source_ok
                check(source_ok, "EXECUTED_F_SOURCE_INVALID", trial_id)
            elif row.get("observed_y") is not None or row.get(
                "_observed_decision_view"
            ) is not None:
                check(False, "UNEXECUTED_F_HAS_DECISION_SOURCE", trial_id)
            if (
                row.get("executed_F") is True
                and isinstance(row.get("observed_y"), Mapping)
                and source_ok
            ):
                endpoint = frozen_endpoint.evaluate_f_result(
                    record,
                    row,
                    f_input,
                    output,
                    historical[record_id],
                    kind in ("baseline", "control"),
                )
                check(
                    row.get("endpoint_comparison")
                    == endpoint["endpoint_comparison"],
                    "ENDPOINT_COMPARISON",
                    trial_id,
                )
                check(
                    row.get("observed_retention_certificate")
                    == endpoint["observed_retention_certificate"],
                    "OBSERVED_RETENTION_CERTIFICATE",
                    trial_id,
                )
                check(
                    row.get("action_endpoint_gate")
                    == endpoint["action_endpoint_gate"],
                    "ENDPOINT_GATE",
                    trial_id,
                )
                strict = endpoint["endpoint_comparison"][
                    "strict_decision_equivalence"
                ]
                check(
                    row.get("strict_decision_equivalence") == strict
                    and row.get("decision_equivalence") == strict,
                    "STRICT_COMPARISON_CHANGED",
                    trial_id,
                )
                for field, comparison_field in EFFECT_MAP.items():
                    equivalent = endpoint["endpoint_comparison"][comparison_field].get(
                        "equivalent"
                    )
                    expected_effect = (
                        int(not equivalent)
                        if kind in ("delete", "random_delete")
                        and row.get("status") == "VALID"
                        and type(row.get("k")) is int
                        and row["k"] > 0
                        and type(equivalent) is bool
                        else None
                    )
                    check(
                        row.get(field) == expected_effect,
                        field.upper() + "_MISMATCH",
                        trial_id,
                    )
                check(
                    row.get("effect") == row.get("action_effect"),
                    "LEGACY_EFFECT_NOT_ACTION_ENDPOINT",
                    trial_id,
                )
            elif any(row.get(field) is not None for field in runner.EFFECT_FIELDS):
                check(False, "UNVERIFIED_EFFECT", trial_id)
            seen[trial_id] = row

        expected_masks: dict[tuple[str, str], Mapping[str, Any]] = {}
        for record_id, record in by_id.items():
            posthoc_rows = [
                item
                for item in seen.values()
                if item.get("record_id") == record_id
                and item.get("kind") == "posthoc"
            ]
            controls = _exact_controls(list(seen.values()), plan, record_id)
            adapted = (
                posthoc_rows[0].get("adapted_explanation")
                if len(posthoc_rows) == 1
                and isinstance(posthoc_rows[0].get("adapted_explanation"), Mapping)
                else {}
            )
            eligible = bool(
                len(posthoc_rows) == 1
                and posthoc_rows[0].get("status") == "VALID"
                and adapted.get("status") in ("VALID", "EMPTY_EVIDENCE")
                and controls
                and all(
                    runner.good_control(item)
                    and runner._attempts_bound(item, attempts)
                    for item in controls.values()
                )
            )
            if eligible:
                for method, ids in (
                    ("eddc_native", certs[record_id]["deletion_unit_ids"]),
                    ("generic_llm_posthoc", adapted["evidence_unit_ids"]),
                ):
                    expected_masks[(record_id, method)] = runner.mask_plan(
                        record, ids, method
                    )

        check(set(masks) == set(expected_masks), "MASK_PLAN_SET_MISMATCH")
        commit_positions: dict[str, list[int]] = {
            rebuilt["mask_plan_hash"]: [
                index
                for index, item in enumerate(attempts)
                if item.get("status") == "MASK_PLAN_COMMITTED"
                and item.get("mask_plan_hash") == rebuilt["mask_plan_hash"]
            ]
            for rebuilt in expected_masks.values()
        }
        for key, rebuilt in expected_masks.items():
            check(masks.get(key) == rebuilt, "MASK_CHANGED", ":".join(key))
            check(
                len(commit_positions[rebuilt["mask_plan_hash"]]) == 1,
                "MASK_COMMIT_CARDINALITY",
                ":".join(key),
            )

        perturbation_starts = [
            index
            for index, item in enumerate(attempts)
            if item.get("event") == "api_attempt_started"
            and (expected.get(item.get("trial_id")) or {}).get("kind")
            in ("delete", "random_delete")
        ]
        if perturbation_starts:
            first_perturbation_start = min(perturbation_starts)
            check(bool(expected_masks), "PERTURBATION_API_WITHOUT_MASK_PLAN")
            for key, rebuilt in expected_masks.items():
                positions = commit_positions[rebuilt["mask_plan_hash"]]
                check(
                    len(positions) == 1
                    and positions[0] < first_perturbation_start,
                    "MASK_NOT_GLOBALLY_COMMITTED_BEFORE_FIRST_PERTURBATION_API",
                    ":".join(key),
                )

        clean_identity = bool(
            not rebuilt_summary["missing_trial_ids"]
            and not rebuilt_summary["duplicate_trial_ids"]
            and not rebuilt_summary["foreign_trial_ids"]
            and not rebuilt_summary["null_trial_id_count"]
            and len(results) == len(plan)
        )
        controls_rebuilt = clean_identity
        strict_rebuilt = clean_identity
        for record_id in by_id:
            controls = _exact_controls(results, plan, record_id)
            ready = bool(
                controls
                and all(
                    runner.good_control(row)
                    and runner._attempts_bound(row, attempts)
                    and rebuilt_sources.get(row["trial_id"]) is True
                    for row in controls.values()
                )
            )
            controls_rebuilt = controls_rebuilt and ready
            strict_rebuilt = strict_rebuilt and ready and all(
                (row.get("strict_decision_equivalence") or {}).get("equivalent")
                is True
                for row in (controls or {}).values()
            )
        check(
            rebuilt_summary["action_endpoint_readiness"] is controls_rebuilt,
            "ACTION_ENDPOINT_READINESS_REBUILD_MISMATCH",
        )
        check(
            rebuilt_summary["strict_decision_consistency"] is strict_rebuilt,
            "STRICT_CONSISTENCY_REBUILD_MISMATCH",
        )

        metrics = runner.metrics_for(results, plan)
        check(saved_metrics == metrics, "METRICS_MISMATCH")
        report["metrics_status"] = "DESCRIPTIVE_ACTION_ENDPOINT_ONLY"
        check(
            manifest.get("version") == VERSION
            and manifest.get("mode") == identity.get("mode")
            and manifest.get("run_identity_hash") == digest(identity)
            and manifest.get("run_identity") == identity
            and manifest.get("action_applied") is False
            and manifest.get("cyborg_connected") is False
            and manifest.get("formal_allowed") is True,
            "MANIFEST_IDENTITY",
        )

        report["structural_pass"] = not report["errors"]
        legal_terminal = bool(results) and all(
            row.get("status") in runner.TERMINAL_STATUSES for row in results
        )
        no_attempt_identity_error = bool(
            not usage.get("identity_errors")
            and not usage.get("foreign_attempt_ids")
            and not any((usage.get("duplicate_attempt_ids") or {}).values())
        )
        all_executed_bound = all(
            runner._attempts_bound(row, attempts)
            and rebuilt_sources.get(row.get("trial_id")) is True
            for row in results
            if row.get("executed_F") is True
        )
        shared_details = runner.shared_technical_classification(
            results,
            plan,
            attempts,
            [
                trial_id
                for trial_id, source_ok in rebuilt_sources.items()
                if source_ok is True
            ],
        )
        report["shared_technical_details"] = shared_details
        semantic_drift_only = bool(
            shared_details.get("status") == "PASS"
            and shared_details.get("semantic_drift_record_count", 0) > 0
        )
        technical_complete = bool(
            report["structural_pass"]
            and records
            and clean_identity
            and legal_terminal
            and rebuilt_summary["failure_count"] == 0
            and rebuilt_summary["illegal_terminal_status_count"] == 0
            and usage.get("usage_status") == "RECORDED"
            and budget_audit.get("usage_complete") is True
            and no_attempt_identity_error
            and all_executed_bound
            and controls_rebuilt
            and manifest.get("run_status") == "completed"
            and manifest.get("experiment_complete") is True
        )
        shared_technical_complete = bool(
            technical_complete
            or (
                report["structural_pass"]
                and records
                and clean_identity
                and legal_terminal
                and usage.get("usage_status") == "RECORDED"
                and budget_audit.get("usage_complete") is True
                and no_attempt_identity_error
                and all_executed_bound
                and semantic_drift_only
                and manifest.get("run_status") == "completed_with_failures"
                and manifest.get("experiment_complete") is False
            )
        )
        report.update(
            summary_exact_match=saved_summary == rebuilt_summary,
            usage=usage,
            missing=len(rebuilt_summary["missing_trial_ids"]),
            run_status=manifest.get("run_status"),
            technical_complete=technical_complete,
            shared_technical_complete=shared_technical_complete,
            semantic_drift_only=semantic_drift_only,
            action_endpoint_readiness=controls_rebuilt,
            strict_decision_consistency=strict_rebuilt,
            disposition_difference_count=rebuilt_summary[
                "all_f_disposition_difference_count"
            ],
            valid_action_effect_denominator=rebuilt_summary[
                "action_effect_denominator"
            ],
        )
        report["exploratory_success"] = bool(
            technical_complete
            and controls_rebuilt
            and rebuilt_summary["action_effect_denominator"] > 0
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
            status="FAIL",
            structural_pass=False,
            technical_complete=False,
            shared_technical_complete=False,
            semantic_drift_only=False,
            exploratory_success=False,
        )
    report["validation_hash"] = digest(report)
    return report, metrics


def audit_run(
    output: Path,
    records: Sequence[Mapping[str, Any]],
    certificates: Sequence[Mapping[str, Any]],
    historical_certificates: Sequence[Mapping[str, Any]],
    identity: Mapping[str, Any],
    imports: Mapping[str, Mapping[str, Any]] | None = None,
    root: Path = ROOT,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    return evaluate(
        output,
        records,
        certificates,
        historical_certificates,
        identity,
        imports,
        root,
    )


__all__ = ["VALIDATION_SCHEMA", "audit_run", "evaluate"]
