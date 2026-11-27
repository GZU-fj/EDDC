"""Independent, read-only validation of persisted v2.4 panel runs."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eddc_action_endpoint_xai import endpoint as frozen_endpoint
from eddc_action_endpoint_xai.history_audit_strict import _stage_trace
from eddc_fixed_decision_xai.core import METHOD_NATIVE, adapt_explanation
from eddc_fixed_decision_xai.native_evidence import native_raw
from eddc_fixed_decision_xai.telemetry import summarize_attempts

from . import budget_validation, panel
from .common import ROOT, TRACK, VERSION, digest, load, read_objects


VALIDATION_SCHEMA = "eddc-action-endpoint-xai-panel-validation-v2.4"


def _technical_row(
    row: Mapping[str, Any], attempts: Sequence[Mapping[str, Any]]
) -> bool:
    return panel._technical_success(row, attempts)


def _expected_adapted(
    row: Mapping[str, Any], record: Mapping[str, Any]
) -> Mapping[str, Any] | None:
    raw = row.get("raw_response")
    if not isinstance(raw, Mapping):
        return None
    return adapt_explanation(
        METHOD_NATIVE,
        native_raw(raw),
        record.get("evidence_universe") or [],
        int(record["step"]),
    )


def evaluate(
    output: Path,
    records: Sequence[Mapping[str, Any]],
    historical_source_certificates: Sequence[Mapping[str, Any]],
    identity: Mapping[str, Any],
    root: Path = ROOT,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Rebuild all claims from frozen inputs and immutable source envelopes."""
    report: dict[str, Any] = {
        "schema_version": VALIDATION_SCHEMA,
        "version": VERSION,
        "status": "FAIL",
        "exit_code": 2,
        "structural_pass": False,
        "technical_complete": False,
        "panel_success": False,
        "action_endpoint_readiness": None,
        "strict_decision_consistency": False,
        "disposition_difference_count": 0,
        "reference_coverage": identity.get("reference_coverage")
        if isinstance(identity, Mapping)
        else None,
        "exploratory_success": None,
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
        mode = identity.get("mode") if isinstance(identity, Mapping) else None
        plan_rows = panel.plan_for(records, mode)
        prepared = panel.validate_run_inputs(
            records,
            historical_source_certificates,
            identity,
            plan_rows,
            root,
        )
        check(load(output / "run_identity.json") == identity, "IDENTITY_MISMATCH")
        check(
            identity.get("version") == VERSION
            and identity.get("track") == TRACK
            and identity.get("formal_allowed") is True,
            "CROSS_VERSION_OR_SCOPE",
        )
        check(
            load(output / "selection_certificate.json")
            == prepared["selection_certificate"],
            "SELECTION_CERTIFICATE_MISMATCH",
        )
        check(
            load(output / "source_audit.json") == prepared["source_audit"],
            "SOURCE_AUDIT_MISMATCH",
        )
        check(
            load(output / "reference_audit.json") == prepared["reference_audit"],
            "REFERENCE_AUDIT_MISMATCH",
        )
        check(
            prepared["source_audit"].get("status") == "PASS",
            "SOURCE_AUDIT_NOT_PASS",
        )
        for name, values in (
            ("records", records),
            ("historical_source_certificates", historical_source_certificates),
            ("trial_plan", plan_rows),
            ("trial_plan.lock", plan_rows),
        ):
            check(
                read_objects(output / (name + ".jsonl")) == list(values),
                "FROZEN_" + name.upper() + "_MISMATCH",
            )

        results = read_objects(output / "results.jsonl")
        attempts = read_objects(output / "attempts.jsonl")
        manifest = load(output / "run_manifest.json")
        saved_summary = load(output / "summary.json")
        saved_metrics = load(output / "metrics.json")
        if not all(isinstance(item, Mapping) for item in [*results, *attempts]):
            raise ValueError("PANEL_JSONL_OBJECTS_REQUIRED")
        if not isinstance(manifest, Mapping):
            raise ValueError("PANEL_MANIFEST_OBJECT_REQUIRED")

        if identity.get("mock_only") is True:
            budget_audit = budget_validation.mock_audit(attempts, identity)
        else:
            budget_audit = budget_validation.evaluate(
                output, attempts, identity, root
            )
        report["budget_audit"] = budget_audit
        check(budget_audit.get("status") in {"PASS", "NOT_APPLICABLE_MOCK"}, "BUDGET_AUDIT_FAILED")

        expected = {row["trial_id"]: row for row in plan_rows}
        by_record = {row["record_id"]: row for row in records}
        historical = {
            row["association"]["record_id"]: row
            for row in historical_source_certificates
        }
        check(len(expected) == len(plan_rows), "DUPLICATE_PLAN_IDENTITY")
        check(len(by_record) == len(records), "DUPLICATE_RECORD_IDENTITY")
        check(len(historical) == len(records), "DUPLICATE_SOURCE_CERTIFICATE")

        for record in records:
            record_id = record["record_id"]
            check(
                panel.historical_source_certificate(record, root)
                == historical.get(record_id),
                "HISTORICAL_SOURCE_CERTIFICATE_MISMATCH",
                record_id,
            )

        result_ids = [row.get("trial_id") for row in results]
        duplicate_results = {
            key for key, count in Counter(result_ids).items() if count > 1
        }
        check(None not in result_ids, "NULL_RESULT_TRIAL_ID")
        check(not duplicate_results, "DUPLICATE_RESULT_TRIAL_ID")
        check(not (set(result_ids) - set(expected)), "FOREIGN_RESULT_TRIAL_ID")

        for index, row in enumerate(results):
            trial_id = row.get("trial_id")
            trial = expected.get(trial_id)
            if trial is None:
                continue
            record = by_record[trial["record_id"]]
            stage_attempts, accepted_outputs = _stage_trace(row.get("trace"))
            check(
                row.get("all_stage_attempts") == stage_attempts,
                "ALL_STAGE_ATTEMPTS_MISMATCH",
                trial_id,
            )
            check(
                row.get("unique_accepted_stage_outputs") == accepted_outputs,
                "ACCEPTED_STAGE_OUTPUTS_MISMATCH",
                trial_id,
            )
            try:
                panel.validate_result(row, mode)
            except (TypeError, ValueError) as exc:
                check(False, "RESULT_SCHEMA_" + str(exc), index)
                continue
            check(
                all(row.get(key) == value for key, value in trial.items()),
                "RESULT_TRIAL_FIELDS",
                trial_id,
            )
            check(
                row.get("run_identity_hash") == digest(identity),
                "RESULT_IDENTITY_HASH",
                trial_id,
            )
            check(
                row.get("source_input_hash") == record.get("input_hash")
                and row.get("transformed_input_hash")
                == digest(record.get("frozen_f_input"))
                and row.get("historical_y") == record.get("historical_y")
                and row.get("historical_decision_view_hash")
                == (record.get("historical_decision_view") or {}).get("view_hash"),
                "F_OR_HISTORICAL_Y_CHANGED",
                trial_id,
            )
            check(
                row.get("historical_source_certificate_hash")
                == historical[record["record_id"]].get("certificate_hash"),
                "HISTORICAL_SOURCE_REFERENCE",
                trial_id,
            )
            check(
                row.get("adapted_explanation") == _expected_adapted(row, record),
                "ADAPTED_EXPLANATION_MISMATCH",
                trial_id,
            )
            check(
                row.get("observed_source_certificate")
                == panel.observed_source_certificate(output, record, row),
                "OBSERVED_SOURCE_CERTIFICATE_MISMATCH",
                trial_id,
            )
            check(
                row.get("endpoint_comparison")
                == frozen_endpoint.compare_result(record, row),
                "ENDPOINT_COMPARISON_MISMATCH",
                trial_id,
            )
            check(
                row.get("zero_call_proof") == panel.zero_call_proof(row),
                "ZERO_CALL_PROOF_MISMATCH",
                trial_id,
            )
            check(
                row.get("technical_success") is panel._technical_success(row),
                "TECHNICAL_SUCCESS_FLAG_MISMATCH",
                trial_id,
            )
            check(
                panel._attempts_for_trial(row, attempts).get("status") == "PASS",
                "RESULT_ATTEMPT_BINDING",
                trial_id,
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
                            *panel.ASSOCIATION_FIELDS,
                            "version",
                            "track",
                            "mode",
                            "method",
                            "kind",
                            "replicate",
                        )
                    ),
                    "ATTEMPT_TRIAL_ASSOCIATION",
                    attempt.get("global_api_attempt"),
                )

        rebuilt_summary = panel.summary_for(results, plan_rows, attempts)
        check(saved_summary == rebuilt_summary, "SUMMARY_MISMATCH")
        rebuilt_metrics = panel.metrics_for(results, plan_rows)
        check(saved_metrics == rebuilt_metrics, "METRICS_MISMATCH")
        metrics = rebuilt_metrics
        report["metrics_status"] = "DESCRIPTIVE_UNPERTURBED_PANEL_ONLY"

        usage = summarize_attempts(attempts)
        check(
            not usage.get("identity_errors")
            and not usage.get("foreign_attempt_ids")
            and not any((usage.get("duplicate_attempt_ids") or {}).values()),
            "ATTEMPT_LEDGER_IDENTITY",
        )
        check(
            manifest.get("version") == VERSION
            and manifest.get("mode") == mode
            and manifest.get("run_identity_hash") == digest(identity)
            and manifest.get("run_identity") == identity
            and manifest.get("action_applied") is False
            and manifest.get("cyborg_connected") is False
            and manifest.get("formal_allowed") is True,
            "MANIFEST_IDENTITY_OR_SCOPE",
        )

        structural = not report["errors"]
        expected_count = 5 if mode == "panel-smoke" else 100
        complete_identity = bool(
            len(results) == len(plan_rows) == expected_count
            and set(result_ids) == set(expected)
            and not duplicate_results
        )
        all_technical = complete_identity and all(
            _technical_row(row, attempts) for row in results
        )
        technical_complete = bool(
            structural
            and all_technical
            and usage.get("usage_status") == "RECORDED"
            and budget_audit.get("usage_complete") is True
            and rebuilt_summary.get("technical_complete") is True
            and manifest.get("run_status") == "completed"
            and manifest.get("experiment_complete") is True
        )
        strict_consistency = bool(
            complete_identity
            and all(
                (
                    (row.get("endpoint_comparison") or {}).get(
                        "strict_decision_equivalence"
                    )
                    or {}
                ).get("equivalent")
                is True
                for row in results
            )
        )
        report.update(
            structural_pass=structural,
            technical_complete=technical_complete,
            panel_success=technical_complete,
            strict_decision_consistency=strict_consistency,
            disposition_difference_count=rebuilt_summary.get(
                "disposition_difference_count", 0
            ),
            terminal_records=len(set(result_ids) & set(expected)),
            planned_records=len(plan_rows),
            missing_records=len(set(expected) - set(result_ids)),
            run_status=manifest.get("run_status"),
            usage=usage,
            summary_exact_match=saved_summary == rebuilt_summary,
        )
        if technical_complete:
            report.update(status="PASS", exit_code=0)
        elif manifest.get("run_status") == "internal_error":
            report.update(exit_code=3)
            report["errors"].append("RUN_INTERNAL_ERROR")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report["errors"].append("INPUT_OR_SCHEMA_ERROR:" + str(exc))
    except Exception as exc:  # validator bugs are distinct from expected gates
        report["exit_code"] = 3
        report["errors"].append("INTERNAL_ERROR:" + type(exc).__name__)

    report["errors"] = sorted(set(report["errors"]))
    if report["errors"]:
        report.update(
            status="FAIL",
            structural_pass=False,
            technical_complete=False,
            panel_success=False,
        )
    report["validation_hash"] = digest(report)
    return report, metrics


def audit_run(
    output: Path,
    records: Sequence[Mapping[str, Any]],
    historical_source_certificates: Sequence[Mapping[str, Any]],
    identity: Mapping[str, Any],
    root: Path = ROOT,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Explicit name used by the CLI's read-only ``audit-run`` route."""
    return evaluate(output, records, historical_source_certificates, identity, root)


__all__ = ["VALIDATION_SCHEMA", "audit_run", "evaluate"]
