"""Total, read-only validation calculation with separate append-only reporting."""
import copy
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from pathlib import Path

from . import core
from .runner import recompute_summary
from . import release_v2_1_2 as release
from .native_evidence import readiness as native_readiness
from .provenance_v2_1_2 import (RULE_VERSION, ASSOCIATION_FIELDS, digest, valid_hash, build_view,
                             compare, readiness as semantic_readiness)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _base_report():
    return {"schema_version": "eddc-validation-v2.1.2", "status": "FAIL", "exit_code": 2,
            "structural_recomputation_pass": False, "technical_complete": False,
            "experiment_success": False, "decision_measurable": False,
            "native_ready": False, "formal_allowed": False, "metrics_status": "NOT_COMPUTED",
            "errors": [], "weighted_total_score": "NOT_MEASURED"}


def evaluate(output, identity, plan, records):
    report = _base_report()
    metrics = None
    def check(condition, code):
        if not condition:
            report["errors"].append(code)
    try:
        stored_identity = load(output / "run_identity.json")
        check(stored_identity == identity, "RUN_IDENTITY_MISMATCH")
        check(identity.get("runner_version") == release.RUNNER_VERSION and identity.get("protocol_version") == release.PROTOCOL_VERSION, "CROSS_VERSION_FORBIDDEN")
        check(identity.get("decision_semantic_rule") == RULE_VERSION, "SEMANTIC_RULE_MISMATCH")
        check(digest(core.read_jsonl(output / "records.jsonl")) == digest(records), "FROZEN_RECORDS_MISMATCH")
        check(digest(core.read_jsonl(output / "trial_plan.jsonl")) == digest(plan), "PLAN_MISMATCH")
        check(digest(core.read_jsonl(output / "trial_plan.lock.jsonl")) == digest(plan), "PLAN_LOCK_MISMATCH")
        results = core.read_jsonl(output / "results.jsonl")
        attempts = core.read_jsonl(output / "attempts.jsonl")
        if not all(isinstance(r, dict) for r in [*results, *attempts, *records, *plan]):
            raise ValueError("JSONL object rows required")
        manifest = load(output / "run_manifest.json")
        summary = recompute_summary(results, plan, attempts)
        report.update(summary_exact_match=load(output / "summary.json") == summary,
                      missing=len(summary["missing_trial_ids"]), duplicate=len(summary["duplicate_trial_ids"]),
                      foreign=len(summary["foreign_trial_ids"]), usage=summary["usage"], run_status=manifest.get("run_status"))
        check(report["summary_exact_match"], "SUMMARY_MISMATCH")
        check(not summary["duplicate_trial_ids"] and not summary["foreign_trial_ids"], "RESULT_TRIAL_IDENTITY_ERROR")
        check(manifest.get("run_identity") == identity and manifest.get("run_identity_hash") == digest(identity), "MANIFEST_IDENTITY_MISMATCH")
        usage = summary["usage"]
        check(not usage["identity_errors"] and not usage["foreign_attempt_ids"] and not any(usage["duplicate_attempt_ids"].values()), "ATTEMPT_IDENTITY_ERROR")
        expected = {t["trial_id"]: t for t in plan}
        by_id = {r["record_id"]: r for r in records}
        check(len(expected) == len(plan) and len(by_id) == len(records), "DUPLICATE_INPUT_IDENTITY")
        check(all(a.get("trial_id") in expected for a in attempts if a.get("event") == "api_attempt_started"), "ATTEMPT_TRIAL_MISMATCH")
        views = {}
        for v in core.read_jsonl(output / "decision_semantic_views.jsonl"):
            check(valid_hash(v) and v.get("rule_version") == RULE_VERSION, "VIEW_HASH_OR_RULE_MISMATCH")
            check(v.get("view_hash") not in views, "DUPLICATE_VIEW")
            views[v.get("view_hash")] = v
        historical = {r["record_id"]: r.get("historical_decision_view") for r in records}
        from .provenance_v2_1_2 import HistoricalSources
        from . import cli as legacy
        root = Path(__file__).resolve().parents[3]
        core.stage1_gate(root / legacy.DEFAULT_MANIFEST_DIR, root / legacy.DEFAULT_SOURCE_DIR, root)
        sources = HistoricalSources(root, root / legacy.DEFAULT_SOURCE_DIR, set(historical))
        for rid, view in historical.items():
            check(view is not None and views.get((view or {}).get("view_hash")) == view, "HISTORICAL_VIEW_MISMATCH")
            check(sources.view(by_id[rid]) == view, "HISTORICAL_SOURCE_PROOF_MISMATCH")
        observed_bad = []
        for r in results:
            t, record = expected.get(r.get("trial_id")), by_id.get(r.get("record_id"))
            if t is None or record is None:
                continue
            check(all(digest(r.get(k)) == digest(v) for k, v in t.items() if k != "schema_version"), "TRIAL_FIELDS_MISMATCH")
            check(r.get("schema_version") == release.RESULT_SCHEMA and r.get("run_identity_hash") == digest(identity), "RESULT_VERSION_OR_IDENTITY_MISMATCH")
            check(digest(r.get("historical_y")) == digest(record["historical_y"]), "HISTORICAL_Y_MISMATCH")
            check(r.get("source_input_hash") == record["input_hash"], "SOURCE_F_HASH_MISMATCH")
            hv = historical[r["record_id"]]
            check(r.get("historical_decision_view_hash") == (hv or {}).get("view_hash"), "HISTORICAL_VIEW_REFERENCE_MISMATCH")
            ov = views.get(r.get("observed_decision_view_hash"))
            if r.get("observed_y") is not None:
                check(ov is not None, "OBSERVED_VIEW_MISSING")
                if ov:
                    association = {k: r[k] for k in ASSOCIATION_FIELDS}
                    check(ov["association"] == association and ov["raw_y_hash"] == digest(r["observed_y"]), "OBSERVED_VIEW_ASSOCIATION_MISMATCH")
                    if r.get("kind") == "historical_native":
                        check(ov == hv, "HISTORICAL_NATIVE_VIEW_MISMATCH")
                    else:
                        source = ov["source"]
                        path = (output / source["file"]).resolve()
                        check(path.parent == (output / "decision_sources").resolve(), "SOURCE_PATH_OUTSIDE_OUTPUT")
                        if path.parent != (output / "decision_sources").resolve():
                            continue
                        envelope = load(path)
                        check(core.sha256_file(path) == source["file_sha256"] and digest(envelope) == source["row_hash"], "SOURCE_FILE_HASH_MISMATCH")
                        check(envelope.get("pipeline_output") == r.get("raw_response") and envelope.get("selected_y") == r.get("observed_y"), "SOURCE_RESPONSE_MISMATCH")
                        rebuilt = build_view(r["observed_y"], envelope["pipeline_output"], association, source, envelope["association"], envelope.get("input_proof"))
                        check(rebuilt == ov, "OBSERVED_VIEW_PROOF_MISMATCH")
                        proof = envelope.get("input_proof") or {}
                        check(proof.get("trial_id") == r["trial_id"] and proof.get("f_input_hash") == r.get("transformed_input_hash"), "OBSERVED_TRIAL_INPUT_MISMATCH")
                        if r.get("kind") == "semantic_invariant":
                            expected_input = core.semantic_invariant_transform(record["frozen_f_input"])["input"]
                        elif r.get("kind") in {"evidence_delete", "matched_random_delete"}:
                            expected_input = core.apply_evidence_mask(record, (r.get("intervention") or {}).get("removed_evidence_ids") or []).get("input")
                        else:
                            expected_input = record["frozen_f_input"]
                        check(proof.get("f_input") == expected_input, "OBSERVED_INPUT_NOT_PLANNED_TRANSFORM")
                    if r.get("status") == core.VALID and ov.get("status") != "MAPPED":
                        observed_bad.append(r["trial_id"])
            check(r.get("decision_equivalence") == compare(r.get("historical_y"), r.get("observed_y"), hv, ov), "DECISION_COMPARISON_MISMATCH")
        semantic = semantic_readiness(records)
        native = native_readiness(records)
        check(identity.get("decision_views_hash") == semantic["views_hash"], "SEMANTIC_IDENTITY_HASH_MISMATCH")
        check(identity.get("provenance_certificates_hash") == digest([r["historical_decision_view"]["certificate"] for r in records]), "PROVENANCE_IDENTITY_HASH_MISMATCH")
        report.update(decision_readiness=semantic, native_readiness=native,
                      decision_measurable=semantic["status"] == "READY" and not observed_bad,
                      observed_unmappable_trial_ids=observed_bad, native_ready=native["status"] == "READY")
        report["structural_recomputation_pass"] = not report["errors"]
        report["technical_complete"] = (not summary["missing_trial_ids"] and all(r.get("status") in core.SUCCESS_STATUSES for r in results)
            and manifest.get("run_status") == "completed" and manifest.get("experiment_complete") is True and usage["usage_status"] == "RECORDED")
        if report["structural_recomputation_pass"]:
            try:
                metrics = core.compute_metrics(results, records, core.TRACK_PRIMARY, decision_views=views)
                report["metrics_status"] = "COMPUTED" if report["technical_complete"] and report["decision_measurable"] else "PARTIAL_DIAGNOSTIC"
                metrics["measurement_scope"] = report["metrics_status"]
                metrics.update(schema_version="eddc-fixed-decision-xai-metrics-v2.1.2", runner_version=release.RUNNER_VERSION)
            except Exception as exc:
                report.update(exit_code=3, metrics_status="INTERNAL_ERROR", internal_exception_type=type(exc).__name__)
                report["errors"].append("METRIC_COMPUTATION_INTERNAL_ERROR")
        success = report["structural_recomputation_pass"] and report["technical_complete"] and report["decision_measurable"] and metrics is not None
        report["experiment_success"] = success and (identity.get("mode") != "formal" or report["native_ready"])
        report["formal_allowed"] = bool(report["experiment_success"] and report["native_ready"])
        if report["experiment_success"]:
            report.update(status="PASS", exit_code=0)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report["errors"].append("INPUT_OR_SCHEMA_ERROR")
        report["input_exception_type"] = type(exc).__name__
    except Exception as exc:
        report.update(exit_code=3, internal_exception_type=type(exc).__name__)
        report["errors"].append("VALIDATION_INTERNAL_ERROR")
    report["errors"] = sorted(set(report["errors"]))
    return report, metrics


def save_report(parent, report, metrics=None):
    # Every invocation gets a fresh directory; old summaries/receipts are inputs only.
    destination = parent / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8])
    destination.mkdir(parents=True, exist_ok=False)
    report = copy.deepcopy(report)
    report["report_directory"] = str(destination)
    core.write_json(destination / "validation.json", report)
    if metrics is not None and report.get("structural_recomputation_pass"):
        metrics = copy.deepcopy(metrics)
        core.write_jsonl(destination / "record_metrics.jsonl", metrics.pop("record_metrics"))
        core.write_json(destination / "metrics_summary.json", metrics)
    return report


def validate(output, identity, plan, records, write=True):
    report, metrics = evaluate(output, identity, plan, records)
    return save_report(output / "validation_reports", report, metrics) if write else report
