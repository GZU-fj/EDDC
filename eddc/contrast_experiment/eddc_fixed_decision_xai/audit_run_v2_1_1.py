"""Read historical runs without invoking their CLI or rewriting their artifacts."""
from collections import Counter
from pathlib import Path
from . import core
from .telemetry import summarize_attempts, connection_error
from .validation_v2_1_1 import load, save_report
from .response_diagnostics import content_diagnostics


def audit_run(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("audit output must be disjoint from historical input")
    names = ("run_manifest.json", "run_identity.json", "records.jsonl", "trial_plan.jsonl", "trial_plan.lock.jsonl", "results.jsonl", "attempts.jsonl", "summary.json")
    report = {"schema_version": "eddc-historical-audit-v2.1.1", "status": "REMOTE_EVIDENCE_REQUIRED", "exit_code": 2,
              "source_run": str(source), "historical_files_modified": False, "historical_success_reclassified": False, "formal_allowed": False,
              "API_called": False, "SSH_called": False, "files_uploaded": False, "remote_process_started": False}
    before = {name: core.sha256_file(source / name) for name in names if (source / name).is_file()}
    report.update(source_hashes=before, missing_files=[name for name in names if name not in before])
    if report["missing_files"]:
        return save_report(destination, report)
    try:
        manifest = load(source / "run_manifest.json")
        identity = load(source / "run_identity.json")
        records = core.read_jsonl(source / "records.jsonl")
        plan = core.read_jsonl(source / "trial_plan.jsonl")
        results = core.read_jsonl(source / "results.jsonl")
        attempts = core.read_jsonl(source / "attempts.jsonl")
        old_summary = load(source / "summary.json")
        usage = summarize_attempts(attempts)
        by_id = {r["record_id"]: r for r in records}
        targets = [r["trial_id"] for r in results if r.get("record_id") not in by_id or
                   core.canonical_hash(r.get("historical_y")) != core.canonical_hash(by_id[r["record_id"]]["historical_y"])]
        report.update(status="ANALYZED", exit_code=0, source_run_status=manifest.get("run_status"),
            source_experiment_complete=manifest.get("experiment_complete"), planned_trials=len(plan), terminal_trials=len(results),
            result_status_counts=dict(Counter(r.get("status") for r in results)), usage_recomputed=usage,
            source_identity_hash_verified=manifest.get("run_identity_hash") == core.canonical_hash(identity),
            plan_lock_verified=plan == core.read_jsonl(source / "trial_plan.lock.jsonl"),
            historical_y_identity_mismatch_trial_ids=targets,
            missing_trial_ids=sorted({r["trial_id"] for r in plan}-{r["trial_id"] for r in results}),
            source_summary_hash=core.canonical_hash(old_summary),
            source_summary_usage_exact_match=old_summary.get("usage") == usage,
            billing_status="BILLING_UNVERIFIABLE")
        streak = 0
        transport = []
        for row in attempts:
            if row.get("event") != "api_usage":
                continue
            chain = row.get("exception_chain") or []
            connected_error = connection_error(row.get("exception_type")) or any(connection_error(c.get("exception_type")) for c in chain)
            streak = streak + 1 if connected_error and not row.get("response_received") else 0
            # Allowlist only: never propagate exception text, headers, or raw output.
            item = {k: row.get(k, "NOT_RECORDED") for k in (
                "global_api_attempt", "logical_call_id", "schema_attempt", "transport_attempt", "response_received",
                "content_present", "content_length", "content_sha256", "finish_reason", "reasoning_fields", "reasoning_tokens",
                "usage_status", "prompt_tokens", "completion_tokens", "cache_hit_tokens", "exception_type", "failure_stage")}
            item["exception_chain"] = [{k: c.get(k) for k in ("exception_type", "module", "errno", "relation")} for c in chain]
            item["connection_error_streak"] = streak
            transport.append(item)
        report["transport_diagnostics"] = transport
        report["schema_diagnostics"] = [{k: r.get(k, "NOT_RECORDED") for k in (
            "global_api_attempt", "logical_call_id", "schema_attempt", "json_parse_status", "schema_validation_status", "failure_category")}
            for r in attempts if r.get("schema_validation_status") is not None]
        report["circuit_threshold_reached"] = any(r["connection_error_streak"] >= 3 for r in transport)
        report["response_classification_counts"] = dict(Counter((r.get("response_diagnostics") or {}).get("failure_category", "NOT_RECORDED") for r in attempts if r.get("status") == "RETURNED"))
        starts = [r for r in attempts if r.get("event") == "api_attempt_started"]
        # v2 logs explicitly saved posthoc_attempt but not modern schema_retry.
        # Keep this reconstruction separate from the old event counter totals.
        if starts and all(r.get("logical_call_id") is None for r in starts) and all(r.get("logical_call") is not None for r in starts):
            mapping = []
            for r in starts:
                key = (r.get("trial_id"), "posthoc") if r.get("method") == core.METHOD_POSTHOC else (r.get("trial_id"), "native", r["logical_call"])
                mapping.append({"global_api_attempt": r["global_api_attempt"], "reconstructed_logical_call_id": core.canonical_hash(key),
                                "schema_attempt": r.get("posthoc_attempt", 1), "method": r.get("method")})
            report["legacy_call_reconstruction"] = {"rule_version": "saved-posthoc-attempt-grouping-v2.1.1", "api_attempts": len(starts),
                "logical_calls": len({r["reconstructed_logical_call_id"] for r in mapping}),
                "schema_retries": sum(r["method"] == core.METHOD_POSTHOC and r["schema_attempt"] == 2 for r in mapping),
                "transport_retries": "NOT_RECORDED", "mapping": mapping}
        report["saved_response_diagnostics"] = [dict(content_diagnostics(r.get("raw_response"), "raw_response" in r,
              (r.get("response_diagnostics") or {}).get("finish_reason", "NOT_RECORDED")),
              global_api_attempt=r.get("global_api_attempt"), method=r.get("method")) for r in attempts if r.get("status") == "RETURNED"]
        if targets or not report["source_identity_hash_verified"] or not report["plan_lock_verified"]:
            report.update(status="FAIL", exit_code=2)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report.update(status="FAIL", exit_code=2, error_code="HISTORICAL_INPUT_OR_SCHEMA_ERROR", exception_type=type(exc).__name__)
    after = {name: core.sha256_file(source / name) for name in before}
    if after != before:
        raise RuntimeError("historical input changed during audit")
    report["historical_hashes_unchanged"] = True
    return save_report(destination, report)
