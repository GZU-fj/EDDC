#!/usr/bin/env python3
"""Hermetic audits plus explicitly authorized bounded server execution for v2.3."""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "eddc"), str(HERE.parent)]

from eddc_action_endpoint_xai.common import *
from eddc_action_endpoint_xai import budget, endpoint, engine, history_audit, references, validation
from eddc_fixed_decision_xai.network_denied import deny_network
from eddc_fixed_decision_xai.response_diagnostics import exception_diagnostics

PREFLIGHT_MESSAGES = [
    {"role": "user", "content": "Return JSON with one boolean field named ok."}
]


def _safe_directory(path, root=ROOT, must_exist=True):
    root = Path(root).resolve()
    candidate = Path(path)
    candidate = candidate if candidate.is_absolute() else root / candidate
    resolved = candidate.resolve(strict=must_exist)
    if resolved == root or root not in resolved.parents:
        raise ValueError("SOURCE_DIRECTORY_OUTSIDE_ROOT")
    if must_exist and (resolved.is_symlink() or not resolved.is_dir()):
        raise ValueError("SOURCE_REGULAR_DIRECTORY_REQUIRED")
    return resolved


def _relative(path, root=ROOT):
    return _safe_directory(path, root).relative_to(Path(root).resolve()).as_posix()


def prepare(selection_mode, limits=None, root=ROOT, import_source=None, run_stage=None):
    root = Path(root).resolve()
    if selection_mode not in ("smoke", "exploratory"):
        raise ValueError("INVALID_SELECTION_MODE")
    run_stage = run_stage or selection_mode
    if run_stage not in ("reference-audit", "dry-run", "backend-preflight", "smoke", "exploratory"):
        raise ValueError("INVALID_RUN_STAGE")
    panels, certificates, report = references.audit(root)
    selected = references.select_records(panels["main"], certificates["main"], selection_mode)
    cert_index = {row["record_id"]: row for row in certificates["main"]}
    selected_certificates = [cert_index[row["record_id"]] for row in selected]
    historical_certificates = [endpoint.historical_retention_certificate(row, root) for row in selected]
    bound = binding(root)
    bound["reference_audit_hash"] = digest(report)
    source = _safe_directory(
        Path(import_source) if import_source else root / legacy.OUTPUTS["smoke"],
        root,
    )
    imports = {}
    for record in selected:
        imported = engine.imported_posthoc(record, source, bound["original_backend"])
        if imported is not None:
            imports[record["record_id"]] = imported
    limits = limits or {
        "max_api_attempts": 240 if selection_mode == "smoke" else 6000,
        "max_total_tokens": 10_000_000,
    }
    if any(type(value) is not int or value <= 0 for value in limits.values()):
        raise ValueError("POSITIVE_EXPLICIT_BUDGET_REQUIRED")
    plan = engine.plan_for(selected)
    identity = {
        "version": VERSION,
        "track": TRACK,
        "mode": run_stage,
        "selection_mode": selection_mode,
        "binding": bound,
        "records_hash": digest(selected),
        "certificates_hash": digest(selected_certificates),
        "historical_retention_certificates_hash": digest(historical_certificates),
        "plan_hash": digest(plan),
        "budget_limits": limits,
        "reference_coverage": report["panel_statistics"],
        "original_native_readiness": report["original_native_readiness"],
        "historical_retention_status_counts": dict(Counter(row["status"] for row in historical_certificates)),
        "import_source": source.resolve().relative_to(root.resolve()).as_posix(),
        "imports_hash": digest(imports),
        "implementation_identity_hash": digest(bound),
        "post_hoc_protocol_revision": True,
        "formal_allowed": False,
        "mock_only": False,
    }
    return {
        "panels": panels,
        "certificates": certificates,
        "report": report,
        "records": selected,
        "selected_certificates": selected_certificates,
        "historical_certificates": historical_certificates,
        "identity": identity,
        "imports": imports,
        "plan": plan,
        "bounds": engine.bounds(plan, bound["original_backend"]["effective_parameters"]),
    }


def _safe_file(path, root=ROOT):
    root = Path(root).resolve()
    candidate = Path(path)
    candidate = candidate if candidate.is_absolute() else root / candidate
    resolved = candidate.resolve(strict=True)
    if resolved == root or root not in resolved.parents or not resolved.is_file():
        raise ValueError("SOURCE_REGULAR_FILE_WITHIN_ROOT_REQUIRED")
    return resolved


def _history_gate(report):
    unsigned = dict(report)
    claimed_hash = unsigned.pop("audit_hash", None)
    reconstruction = report.get("reference_reconstruction") or {}
    controls = report.get("control_records") or []
    checks = {
        "status_analyzed": report.get("status") == "ANALYZED",
        "source_files_unchanged": report.get("source_files_unchanged") is True,
        "summary_exact_match": report.get("summary_exact_match") is True,
        "structural_pass": report.get("structural_pass") is True,
        "reference_reconstruction": reconstruction.get("status") == "PASS"
        and reconstruction.get("audit_reran_from_frozen_sources") is True
        and reconstruction.get("source_provenance_reran") is True,
        "request_parameters": (report.get("request_parameter_audit") or {}).get("status") == "PASS",
        "old_preflight": (report.get("preflight_audit") or {}).get("status") == "PASS",
        "old_smoke_preflight_binding": report.get("smoke_identity_matches_preflight_binding") is True,
        "control_source_proofs": bool(controls) and all(
            (row.get("historical_source_proof") or {}).get("status") == "PASS"
            and (row.get("observed_source_proof") or {}).get("status") == "PASS"
            and row.get("ultimate_response_variation_cause") == "UNKNOWN"
            for row in controls
        ),
        "complete_terminal_set": report.get("planned_trials") == report.get("terminal_trials"),
        "no_duplicate_terminals": report.get("duplicate_terminal_trial_ids") == [],
        "usage_recorded": (report.get("usage_recomputed") or {}).get("usage_status") == "RECORDED",
        "self_hash_valid": claimed_hash == digest(unsigned),
        "formal_still_forbidden": report.get("formal_allowed") is False,
    }
    return checks, claimed_hash


def _revision_suffix(output):
    return "_rev2" if Path(output).name.endswith("_rev2") else ""


def _stage_output(stage, revision_suffix="", root=ROOT):
    relative = OUTPUTS[stage]
    if revision_suffix:
        relative = relative.with_name(relative.name + revision_suffix)
    return guard(Path(root).resolve() / relative, root, stage)


def prerequisite_gate(
    prepared,
    stages=("reference-audit", "dry-run"),
    root=ROOT,
    revision_suffix="",
):
    """Bind real execution to freshly recomputed, read-only source prerequisites."""
    root = Path(root).resolve()
    current_history = history_audit.audit(root)
    history_checks, history_hash = _history_gate(current_history)
    checks = {"historical_v2_2": history_checks}
    hashes = {"historical_v2_2_audit": history_hash}
    expected_status = {"reference-audit": "ANALYZED", "dry-run": "PASS"}
    expected_schema = {
        "reference-audit": "eddc-action-endpoint-xai-reference-audit-v2.3",
        "dry-run": "eddc-action-endpoint-xai-dry-run-v2.3",
    }
    report_name = {"reference-audit": "reference_audit.json", "dry-run": "dry_run_manifest.json"}
    for stage in stages:
        directory = _stage_output(stage, revision_suffix, root)
        try:
            identity_path = _safe_file(directory / "run_identity.json", root)
            report_path = _safe_file(directory / report_name[stage], root)
            historical_path = _safe_file(directory / "historical_v2_2_audit.json", root)
            identity = load(identity_path)
            report = load(report_path)
            saved_history = load(historical_path)
        except (OSError, ValueError, KeyError, TypeError):
            checks[stage] = {"required_artifacts_readable": False}
            hashes[stage] = {"directory": directory.relative_to(root).as_posix()}
            continue
        stage_checks = {
            "version": identity.get("version") == VERSION,
            "track": identity.get("track") == TRACK,
            "run_stage": identity.get("mode") == stage,
            "selection_mode": identity.get("selection_mode") == "smoke",
            "implementation_revision": identity.get("implementation_revision")
            == ("rev2" if revision_suffix else "base"),
            "binding": identity.get("binding") == prepared["identity"]["binding"],
            "reference_audit": identity.get("binding", {}).get("reference_audit_hash")
            == prepared["identity"]["binding"].get("reference_audit_hash"),
            "status": report.get("status") == expected_status[stage],
            "schema_version": report.get("schema_version") == expected_schema[stage],
            "endpoint_ready": report.get("exploratory_readiness") == "READY",
            "selected_records_present": isinstance(report.get("selected_record_count"), int)
            and report.get("selected_record_count") > 0,
            "historical_retention_pass": set(
                (report.get("historical_retention_status_counts") or {}).keys()
            ) <= {"PASS"}
            and (report.get("historical_retention_status_counts") or {}).get("PASS", 0) > 0,
            "no_network_backend": report.get("network_backend_instantiated") is False,
            "formal_still_forbidden": report.get("formal_allowed") is False,
            "history_copy_exact": saved_history == current_history,
            "history_hash": report.get("historical_v2_2_audit_hash") == history_hash,
        }
        checks[stage] = stage_checks
        hashes[stage] = {
            "directory": directory.relative_to(root).as_posix(),
            "run_identity_sha256": core.sha256_file(identity_path),
            "report_sha256": core.sha256_file(report_path),
            "historical_audit_sha256": core.sha256_file(historical_path),
        }
    failed = {
        group: sorted(key for key, value in values.items() if not value)
        for group, values in checks.items()
        if not all(values.values())
    }
    gate = {
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "source_hashes": hashes,
        "binding_hash": digest(prepared["identity"]["binding"]),
        "formal_allowed": False,
    }
    gate["gate_hash"] = digest(gate)
    if failed:
        raise GateError("REFERENCE_HISTORY_PREREQUISITE_FAILED", {"failed_checks": failed})
    return gate


def _expected_preflight_parameters(bound):
    effective = bound["original_backend"]["effective_parameters"]
    expected = {}
    for path, source_key in (("eddc_pipeline", "eddc_global"), ("posthoc", "posthoc")):
        source = effective[source_key]
        item = {
            "model": source.get("model"),
            "temperature": source.get("temperature"),
            "max_tokens": 64,
            "response_format": source.get("response_format"),
        }
        thinking = ((source.get("extra_generate_kwargs") or {}).get("extra_body") or {}).get("thinking")
        if thinking is not None:
            item["thinking"] = thinking
        expected[path] = item
    return expected


def _audit_preflight_ledger(ledger_path, backend_path, expected_parameters, receipt_row):
    """Independently recompute a one-call preflight path from its append-only ledger."""
    checks = {"ledger_file": Path(ledger_path).is_file()}
    ledger_rows = []
    if checks["ledger_file"]:
        try:
            ledger_rows = read_objects(ledger_path)
        except (OSError, ValueError, TypeError):
            checks["ledger_readable"] = False
    checks.setdefault("ledger_readable", bool(ledger_rows))
    events = [row.get("event") for row in ledger_rows]
    logical = [row for row in ledger_rows if row.get("event") == "logical_call_started"]
    generations = [row for row in ledger_rows if row.get("event") == "generation_started"]
    started = [row for row in ledger_rows if row.get("event") == "api_attempt_started"]
    usage_rows = [row for row in ledger_rows if row.get("event") == "api_usage"]
    checks.update(
        exact_event_sequence=events == [
            "logical_call_started", "generation_started",
            "api_attempt_started", "api_usage",
        ],
        one_logical_call=len(logical) == 1,
        one_generation=len(generations) == 1,
        one_api_start=len(started) == 1,
        one_api_usage=len(usage_rows) == 1,
        backend_path_bound=bool(ledger_rows)
        and all(row.get("backend_path") == backend_path for row in ledger_rows),
    )
    expected_reservation = (
        len(core.canonical_json(PREFLIGHT_MESSAGES).encode("utf-8"))
        + engine.old.MESSAGE_FRAMING_TOKEN_ALLOWANCE
        + 64
    )
    if len(started) == 1 and len(usage_rows) == 1:
        start, usage_row = started[0], usage_rows[0]
        call_id = start.get("logical_call_id")
        checks.update(
            attempt_identity=(
                start.get("global_api_attempt") == 1
                and usage_row.get("global_api_attempt") == 1
                and start.get("logical_call") == usage_row.get("logical_call") == 1
                and isinstance(call_id, str) and bool(call_id)
                and usage_row.get("logical_call_id") == call_id
            ),
            reservation_matches_64_token_call=(
                start.get("reserved_tokens") == expected_reservation
            ),
            usage_recorded=(
                usage_row.get("usage_status") == "RECORDED"
                and type(usage_row.get("prompt_tokens")) is int
                and usage_row.get("prompt_tokens") >= 0
                and type(usage_row.get("completion_tokens")) is int
                and usage_row.get("completion_tokens") >= 0
            ),
            response_received=(
                usage_row.get("response_received") is True
                and usage_row.get("content_present") is True
            ),
            request_parameters=(
                usage_row.get("request_parameters") == expected_parameters
                and usage_row.get("request_parameters_hash") == digest(expected_parameters)
            ),
            receipt_row_matches_ledger=(
                receipt_row.get("api_attempts") == 1
                and receipt_row.get("usage_status") == usage_row.get("usage_status")
                and receipt_row.get("response_nonempty") is usage_row.get("content_present")
                and receipt_row.get("request_parameters")
                == usage_row.get("request_parameters")
                and receipt_row.get("request_parameters_hash")
                == usage_row.get("request_parameters_hash")
            ),
        )
    else:
        for key in (
            "attempt_identity", "reservation_matches_64_token_call",
            "usage_recorded", "response_received", "request_parameters",
            "receipt_row_matches_ledger",
        ):
            checks[key] = False
    try:
        usage = engine.v22.summarize_attempts(ledger_rows)
    except (ValueError, TypeError, KeyError):
        usage = {}
    checks["ledger_summary"] = bool(
        usage.get("api_attempts") == 1
        and usage.get("logical_calls") == 1
        and usage.get("responses_received") == 1
        and usage.get("usage_status") == "RECORDED"
        and usage.get("schema_retries") == 0
        and usage.get("transport_retries") == 0
        and usage.get("unfinished_attempts") == []
        and usage.get("foreign_attempt_ids") == []
        and not any((usage.get("duplicate_attempt_ids") or {}).values())
        and usage.get("identity_errors") == []
    )
    return all(value is True for value in checks.values()), checks


def receipt_check(receipt, bound, source_gate, receipt_directory, root=ROOT):
    receipt_directory = guard(
        _safe_directory(receipt_directory, root), root, "backend-preflight"
    )
    expected_parameters = _expected_preflight_parameters(bound)
    unsigned_receipt = dict(receipt)
    claimed_receipt_hash = unsigned_receipt.pop("receipt_hash", None)
    paths = receipt.get("paths") or []
    path_index = {row.get("path"): row for row in paths if isinstance(row, dict)}
    checks = {
        "schema_version": receipt.get("schema_version")
        == "eddc-action-endpoint-xai-preflight-receipt-v2.3",
        "receipt_hash": claimed_receipt_hash == digest(unsigned_receipt),
        "version": receipt.get("version") == VERSION,
        "implementation_revision": receipt.get("implementation_revision")
        == ("rev2" if receipt_directory.name.endswith("_rev2") else "base"),
        "binding": receipt.get("binding") == bound,
        "status": receipt.get("status") == "PASS",
        "credential": receipt.get("credential_available") is True,
        "completion_cap": receipt.get("max_completion_tokens_per_call") == 64,
        "attempt_cap": receipt.get("max_api_attempts") == 2,
        "actual_attempts": receipt.get("actual_api_attempts") == 2,
        "two_unique_paths": len(paths) == 2 and set(path_index) == set(expected_parameters),
        "source_gate": receipt.get("source_prerequisite_gate") == source_gate,
        "source_directory": receipt.get("source_directory") == receipt_directory.relative_to(Path(root).resolve()).as_posix(),
        "formal_still_forbidden": receipt.get("formal_allowed") is False,
    }
    expected_ledgers = {name + "_attempts.jsonl" for name in expected_parameters}
    checks["attempt_ledger_set"] = (
        {path.name for path in receipt_directory.glob("*_attempts.jsonl")}
        == expected_ledgers
        and set(receipt.get("attempt_ledger_hashes") or {}) == expected_ledgers
    )
    ledger_checks = {}
    for name, expected in expected_parameters.items():
        row = path_index.get(name) or {}
        ledger_path = receipt_directory / (name + "_attempts.jsonl")
        ledger_ok, ledger_checks[name] = _audit_preflight_ledger(
            ledger_path, name, expected, row
        )
        checks[name] = (
            row.get("status") == "PASS"
            and row.get("usage_status") == "RECORDED"
            and row.get("response_nonempty") is True
            and row.get("api_attempts") == 1
            and row.get("request_parameters") == expected
            and row.get("request_parameters_hash") == digest(expected)
            and ledger_path.is_file()
            and (receipt.get("attempt_ledger_hashes") or {}).get(ledger_path.name)
            == core.sha256_file(ledger_path)
            and ledger_ok
        )
    cumulative = receipt.get("cumulative_budget") or {}
    used = cumulative.get("used_before") or {}
    authorization = cumulative.get("authorized_this_run") or {}
    remaining = cumulative.get("remaining_before_run") or {}
    preflight_cap = budget.CAPS["backend-preflight"]
    checks["cumulative_budget"] = (
        cumulative.get("stage") == "backend-preflight"
        and cumulative.get("caps") == preflight_cap
        and authorization.get("api_attempts") == 2
        and authorization.get("total_tokens") is None
        and authorization.get("binding_hash") == digest(bound)
        and isinstance(used.get("api_attempts"), int)
        and used.get("stage") == "backend-preflight"
        and used.get("api_attempts") + 2 <= preflight_cap["api_attempts"]
        and used.get("usage_complete") is True
        and (used.get("api_attempts_by_implementation") or {}).get(digest(bound), 0) + 2
        <= budget.MAX_PREFLIGHT_ATTEMPTS_PER_IMPLEMENTATION
        and remaining.get("api_attempts") == preflight_cap["api_attempts"] - used.get("api_attempts")
        and remaining.get("total_tokens") is None
    )
    failed = sorted(key for key, value in checks.items() if not value)
    if failed:
        raise GateError(
            "MATCHING_V2_3_PREFLIGHT_REQUIRED",
            {
                "failed_checks": failed,
                "ledger_failed_checks": {
                    name: sorted(key for key, value in values.items() if value is not True)
                    for name, values in ledger_checks.items()
                    if not all(value is True for value in values.values())
                },
            },
        )
    return {
        "status": "PASS", "checks": checks,
        "ledger_checks": ledger_checks, "receipt_hash": claimed_receipt_hash,
    }


def preflight(output, prepared, source_gate, factories=None):
    output = guard(Path(output), ROOT, "backend-preflight")
    assert_fresh(output)
    authorization = budget.authorize(
        "backend-preflight",
        2,
        None,
        ROOT,
        output,
        prepared["identity"]["binding"],
    )
    output.mkdir(parents=True)
    expected_parameters = _expected_preflight_parameters(prepared["identity"]["binding"])
    receipt = {
        "schema_version": "eddc-action-endpoint-xai-preflight-receipt-v2.3",
        "version": VERSION,
        "implementation_revision": prepared["identity"]["implementation_revision"],
        "binding": prepared["identity"]["binding"],
        "status": "FAIL",
        "paths": [],
        "max_api_attempts": 2,
        "max_completion_tokens_per_call": 64,
        "cumulative_budget": authorization,
        "credential_available": bool(os.environ.get("OPENAI_API_KEY")),
        "sdk_version": importlib.metadata.version("openai"),
        "source_prerequisite_gate": source_gate,
        "source_directory": output.relative_to(ROOT).as_posix(),
        "attempt_ledger_hashes": {},
        "formal_allowed": False,
        "time_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        protocol = load(_safe_file(ROOT / legacy.CONFIG.relative_to(legacy.ROOT), ROOT))
        pipeline_factory, posthoc_factory = (
            factories
            if factories is not None
            else engine.v22.parameters.real_factories(ROOT, protocol)
        )
        for name in ("eddc_pipeline", "posthoc"):
            ledger = engine.old.AttemptLedger(output / (name + "_attempts.jsonl"), 1, 2112, version=VERSION)
            ledger.set_context(backend_path=name)
            item = {
                "path": name,
                "status": "FAIL",
                "response_nonempty": False,
                "usage_status": "USAGE_NOT_RECORDED",
                "request_parameters": None,
                "request_parameters_hash": None,
            }
            try:
                backend = pipeline_factory(lambda _: None).llm_backend if name == "eddc_pipeline" else posthoc_factory()
                backend.backend.max_tokens = 64
                backend.set_api_attempt_guard(ledger.before_api_attempt)
                raw = backend.generate(PREFLIGHT_MESSAGES)
                attempt_rows = rows(ledger.path)
                usage = engine.v22.summarize_attempts(attempt_rows)
                usage_rows = [row for row in attempt_rows if row.get("event") == "api_usage"]
                actual_parameters = usage_rows[0].get("request_parameters") if len(usage_rows) == 1 else None
                actual_parameters_hash = (
                    usage_rows[0].get("request_parameters_hash") if len(usage_rows) == 1 else None
                )
                item.update(
                    usage_status=usage["usage_status"],
                    response_nonempty=isinstance(raw, str) and bool(raw.strip()),
                    api_attempts=usage["api_attempts"],
                    request_parameters=actual_parameters,
                    request_parameters_hash=actual_parameters_hash,
                )
                if (
                    item["response_nonempty"]
                    and usage["api_attempts"] == 1
                    and usage["responses_received"] == 1
                    and usage["usage_status"] == "RECORDED"
                    and actual_parameters == expected_parameters[name]
                    and actual_parameters_hash == digest(expected_parameters[name])
                ):
                    item["status"] = "PASS"
            except (Exception, engine.old.BudgetStopped, engine.old.BackendUnavailable) as exc:
                item["diagnostics"] = exception_diagnostics(exc)
            item["api_attempts"] = ledger.api_attempts
            receipt["paths"].append(item)
        if (
            receipt["credential_available"]
            and len(receipt["paths"]) == 2
            and all(row["status"] == "PASS" for row in receipt["paths"])
        ):
            receipt["status"] = "PASS"
    except Exception as exc:
        receipt["diagnostics"] = exception_diagnostics(exc)
    receipt["actual_api_attempts"] = sum(row.get("api_attempts", 0) for row in receipt["paths"])
    receipt["attempt_ledger_hashes"] = {
        path.name: core.sha256_file(path)
        for path in sorted(output.glob("*_attempts.jsonl"))
        if path.is_file()
    }
    receipt["receipt_hash"] = digest(receipt)
    write(output / "backend_preflight_receipt.json", receipt)
    return receipt


def save_audit(parent, report, metrics=None):
    parent = Path(parent).resolve()
    if ROOT not in parent.parents or ROOT / "runs" in parent.parents or parent == ROOT / "runs":
        raise ValueError("AUDIT_OUTPUT_MUST_BE_OUTSIDE_RUNS")
    destination = parent / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8])
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(report, report_directory=str(destination))
    finalize = getattr(validation, "finalize_validation", None)
    if callable(finalize):
        report = finalize(report)
    write(destination / "validation.json", report)
    if metrics is not None and report.get("structural_pass"):
        write(destination / "metrics.json", metrics)
    return report


def actual_api_called(output):
    output = Path(output) if output is not None else None
    if output is None or not output.is_dir():
        return False
    return any(
        any(row.get("event") == "api_attempt_started" for row in read_objects(path))
        for path in output.glob("*attempts.jsonl")
        if path.is_file()
    )


def _validate_prepared(output, stored):
    output = guard(Path(output), ROOT, stored.get("mode"))
    revision_suffix = _revision_suffix(output)
    expected_revision = "rev2" if revision_suffix else "base"
    if stored.get("implementation_revision") != expected_revision:
        raise GateError("VALIDATION_IMPLEMENTATION_REVISION_MISMATCH")
    selection_mode = stored.get("selection_mode")
    if stored.get("mode") not in ("smoke", "exploratory") or selection_mode != stored.get("mode"):
        raise GateError("VALIDATION_RUN_STAGE_OR_SELECTION_MODE_INVALID")
    prepared = prepare(
        selection_mode,
        stored["budget_limits"],
        import_source=ROOT / stored["import_source"],
        run_stage=stored["mode"],
    )
    prepared["identity"]["implementation_revision"] = expected_revision
    if stored.get("binding") != prepared["identity"]["binding"]:
        raise GateError("VALIDATION_IMPLEMENTATION_BINDING_MISMATCH")
    if stored.get("mock_only") is not True:
        current_gate = prerequisite_gate(prepared, revision_suffix=revision_suffix)
        if stored.get("source_prerequisite_gate") != current_gate:
            raise GateError("VALIDATION_PREREQUISITE_GATE_MISMATCH")
        receipt_source = stored.get("preflight_receipt_source")
        if not isinstance(receipt_source, str):
            raise GateError("VALIDATION_PREFLIGHT_SOURCE_MISSING")
        receipt_path = _safe_file(ROOT / receipt_source, ROOT)
        receipt = load(receipt_path)
        receipt_gate = receipt_check(
            receipt,
            prepared["identity"]["binding"],
            current_gate,
            receipt_path.parent,
        )
        if stored.get("preflight_receipt_hash") != receipt_gate["receipt_hash"]:
            raise GateError("VALIDATION_PREFLIGHT_HASH_MISMATCH")
    for key in (
        "cumulative_budget",
        "source_prerequisite_gate",
        "credential_available",
        "preflight_receipt_source",
        "preflight_receipt_hash",
        "real_smoke_control_attempt_gate",
    ):
        if key in stored:
            prepared["identity"][key] = stored[key]
    report, metrics = validation.evaluate(
        output,
        prepared["records"],
        prepared["selected_certificates"],
        prepared["historical_certificates"],
        prepared["identity"],
        prepared["imports"],
    )
    return prepared, report, metrics


def real_smoke_control_attempt_gate(smoke, expected_binding):
    smoke = guard(_safe_directory(smoke, ROOT), ROOT, "smoke")
    identity = load(_safe_file(smoke / "run_identity.json", ROOT))
    records = read_objects(_safe_file(smoke / "records.jsonl", ROOT))
    results = read_objects(_safe_file(smoke / "results.jsonl", ROOT))
    attempts = read_objects(_safe_file(smoke / "attempts.jsonl", ROOT))
    started = [row for row in attempts if row.get("event") == "api_attempt_started"]
    details = []
    for record in records:
        for kind in ("baseline", "control"):
            matches = [
                row for row in results
                if row.get("record_id") == record.get("record_id") and row.get("kind") == kind
            ]
            trial_id = matches[0].get("trial_id") if len(matches) == 1 else None
            calls = [row for row in started if row.get("trial_id") == trial_id] if trial_id else []
            details.append({
                "record_id": record.get("record_id"),
                "kind": kind,
                "result_count": len(matches),
                "trial_id": trial_id,
                "api_attempts": len(calls),
                "executed_F": matches[0].get("executed_F") if len(matches) == 1 else None,
                "status": matches[0].get("status") if len(matches) == 1 else None,
            })
    checks = {
        "identity_version": identity.get("version") == VERSION,
        "identity_mode": identity.get("mode") == "smoke",
        "identity_selection_mode": identity.get("selection_mode") == "smoke",
        "identity_revision": identity.get("implementation_revision")
        == ("rev2" if smoke.name.endswith("_rev2") else "base"),
        "identity_binding": identity.get("binding") == expected_binding,
        "not_mock": identity.get("mock_only") is False,
        "records_present": bool(records),
        "all_controls_unique": all(row["result_count"] == 1 for row in details),
        "all_controls_executed": all(row["executed_F"] is True for row in details),
        "all_controls_have_new_attempt": all(row["api_attempts"] > 0 for row in details),
    }
    gate = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "control_attempts": details,
        "attempts_file_sha256": core.sha256_file(smoke / "attempts.jsonl"),
        "formal_allowed": False,
    }
    gate["gate_hash"] = digest(gate)
    if gate["status"] != "PASS":
        raise GateError(
            "MATCHING_SUCCESSFUL_REAL_SMOKE_REQUIRED",
            {"failed_checks": sorted(key for key, value in checks.items() if not value), "controls": details},
        )
    return gate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["reference-audit", "dry-run", "backend-preflight", "smoke", "validate", "exploratory", "audit-run"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--smoke-dir", type=Path)
    parser.add_argument("--import-source", type=Path)
    parser.add_argument("--max-api-attempts", type=int)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--server-execute", action="store_true")
    args = parser.parse_args(argv)
    mode = args.mode
    real = mode in ("backend-preflight", "smoke", "exploratory")
    output = None
    with contextlib.nullcontext() if real else deny_network():
        try:
            if args.resume:
                raise ValueError("RESUME_UNSUPPORTED_USE_NEW_IDENTITY_DIRECTORY")
            if real and not args.server_execute:
                raise ValueError("EXPLICIT_USER_SERVER_EXECUTION_REQUIRED")
            if mode in ("validate", "audit-run"):
                output = guard(ROOT / (args.input_dir or args.output_dir or OUTPUTS["smoke"]))
                before = file_hashes(output)
                stored = load(output / "run_identity.json")
                if stored.get("version") != VERSION or stored.get("mode") not in ("smoke", "exploratory"):
                    raise ValueError("CROSS_VERSION_RESULTS_FORBIDDEN")
                _, report, metrics = _validate_prepared(output, stored)
                report["source_hashes"] = before
                report["source_files_unchanged"] = before == file_hashes(output)
                if not report["source_files_unchanged"]:
                    raise ValueError("AUDITED_SOURCE_CHANGED")
                report = save_audit(args.report_dir or HERE / "artifacts/audits", report, metrics)
            else:
                output = guard(ROOT / (args.output_dir or OUTPUTS[mode]), ROOT, mode)
                assert_fresh(output)
                revision_suffix = _revision_suffix(output)
                selected_mode = "exploratory" if mode == "exploratory" else "smoke"
                limits = {
                    "max_api_attempts": args.max_api_attempts if args.max_api_attempts is not None else (240 if selected_mode == "smoke" else 6000),
                    "max_total_tokens": args.max_total_tokens if args.max_total_tokens is not None else 10_000_000,
                }
                prepared = prepare(
                    selected_mode,
                    limits,
                    import_source=args.import_source,
                    run_stage=mode,
                )
                prepared["identity"]["implementation_revision"] = (
                    "rev2" if revision_suffix else "base"
                )
                if mode in ("reference-audit", "dry-run"):
                    if mode == "dry-run":
                        prerequisite_gate(
                            prepared,
                            stages=("reference-audit",),
                            revision_suffix=revision_suffix,
                        )
                    output.mkdir(parents=True)
                    for panel, certs in prepared["certificates"].items():
                        core.write_jsonl(output / (panel + "_reference_certificates.jsonl"), certs)
                    core.write_jsonl(output / "trial_plan.jsonl", prepared["plan"])
                    core.write_jsonl(output / "selected_records.jsonl", [{key: row[key] for key in ("record_id", "episode", "step", "agent")} for row in prepared["records"]])
                    core.write_jsonl(output / "historical_retention_certificates.jsonl", prepared["historical_certificates"])
                    write(output / "run_identity.json", prepared["identity"])
                    historical = history_audit.audit(ROOT)
                    write(output / "historical_v2_2_audit.json", historical)
                    report = {
                        **prepared["report"],
                        "schema_version": (
                            "eddc-action-endpoint-xai-reference-audit-v2.3"
                            if mode == "reference-audit"
                            else "eddc-action-endpoint-xai-dry-run-v2.3"
                        ),
                        "exit_code": 0,
                        "status": "ANALYZED" if mode == "reference-audit" else "PASS",
                        "selection_rule": "first eligible record_id per episode, maximum five, for smoke; all eligible main for exploratory",
                        "selected_record_count": len(prepared["records"]),
                        "bounds": prepared["bounds"],
                        "historical_retention_status_counts": prepared["identity"]["historical_retention_status_counts"],
                        "exploratory_readiness": "READY" if prepared["records"] and all(row["status"] == "PASS" for row in prepared["historical_certificates"]) else "NOT_READY",
                        "historical_v2_2_audit_hash": historical["audit_hash"],
                        "network_backend_instantiated": False,
                        "formal_allowed": False,
                    }
                    write(output / ("reference_audit.json" if mode == "reference-audit" else "dry_run_manifest.json"), report)
                elif not prepared["records"]:
                    output.mkdir(parents=True)
                    report = {"version": VERSION, "status": "NOT_MEASURABLE", "exit_code": 2, "reason": "ZERO_ELIGIBLE_RECORDS", "API_called": False, "formal_allowed": False}
                    write(output / "not_measurable.json", report)
                elif mode == "backend-preflight":
                    source_gate = prerequisite_gate(
                        prepared,
                        revision_suffix=revision_suffix,
                    )
                    report = preflight(output, prepared, source_gate)
                    report["exit_code"] = 0 if report["status"] == "PASS" else 2
                    report["API_called"] = actual_api_called(output)
                else:
                    source_gate = prerequisite_gate(
                        prepared,
                        revision_suffix=revision_suffix,
                    )
                    credential_available = bool(os.environ.get("OPENAI_API_KEY"))
                    if not credential_available:
                        raise GateError("CREDENTIAL_UNAVAILABLE", {"credential_available": False})
                    prepared["identity"]["cumulative_budget"] = budget.authorize(
                        mode,
                        limits["max_api_attempts"],
                        limits["max_total_tokens"],
                        ROOT,
                        output,
                        prepared["identity"]["binding"],
                    )
                    receipt_path = _safe_file(
                        ROOT / (
                            args.receipt
                            or _stage_output(
                                "backend-preflight", revision_suffix, ROOT
                            ) / "backend_preflight_receipt.json"
                        ),
                        ROOT,
                    )
                    receipt = load(receipt_path)
                    receipt_gate = receipt_check(
                        receipt,
                        prepared["identity"]["binding"],
                        source_gate,
                        receipt_path.parent,
                    )
                    prepared["identity"].update(
                        source_prerequisite_gate=source_gate,
                        credential_available=True,
                        preflight_receipt_source=receipt_path.relative_to(ROOT).as_posix(),
                        preflight_receipt_hash=receipt_gate["receipt_hash"],
                    )
                    if mode == "exploratory":
                        smoke = guard(
                            ROOT
                            / (
                                args.smoke_dir
                                or _stage_output("smoke", revision_suffix, ROOT)
                            ),
                            ROOT,
                            "smoke",
                        )
                        smoke_identity = load(_safe_file(smoke / "run_identity.json", ROOT))
                        _, smoke_report, _ = _validate_prepared(smoke, smoke_identity)
                        if smoke_report.get("exploratory_success") is not True:
                            raise GateError("MATCHING_SUCCESSFUL_REAL_SMOKE_REQUIRED", {
                                key: smoke_report.get(key) for key in (
                                    "status", "exit_code", "structural_pass", "technical_complete",
                                    "action_endpoint_readiness", "strict_decision_consistency",
                                    "disposition_difference_count", "exploratory_success", "errors"
                                )
                            })
                        prepared["identity"]["real_smoke_control_attempt_gate"] = (
                            real_smoke_control_attempt_gate(smoke, prepared["identity"]["binding"])
                        )
                    legacy_protocol = load(
                        _safe_file(ROOT / legacy.CONFIG.relative_to(legacy.ROOT), ROOT)
                    )
                    factories = engine.v22.parameters.real_factories(ROOT, legacy_protocol)
                    engine.execute(
                        output,
                        prepared["records"],
                        prepared["selected_certificates"],
                        prepared["historical_certificates"],
                        prepared["identity"],
                        *factories,
                        load(_safe_file(ROOT / legacy_protocol["posthoc_prompt"], ROOT)),
                        prepared["imports"],
                    )
                    report, metrics = validation.evaluate(
                        output,
                        prepared["records"],
                        prepared["selected_certificates"],
                        prepared["historical_certificates"],
                        prepared["identity"],
                        prepared["imports"],
                    )
                    report["API_called"] = actual_api_called(output)
                    report = save_audit(args.report_dir or HERE / "artifacts/audits", report, metrics)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            report = error_report(exc)
            report["API_called"] = actual_api_called(output)
        except Exception as exc:
            report = error_report(exc, True)
            report["API_called"] = actual_api_called(output)
        display = {key: value for key, value in report.items() if key not in ("original_native_readiness", "source_hashes", "binding", "preflight_receipt")}
        print(json.dumps(display, ensure_ascii=False, indent=2))
        return report.get("exit_code", 2)


if __name__ == "__main__":
    raise SystemExit(main())
