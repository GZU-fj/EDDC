#!/usr/bin/env python3
"""EDDC non-LIME v2.1 package; real modes are an explicit server-only boundary."""
import argparse
import copy
import importlib.metadata
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "eddc"), str(HERE.parent)]
from eddc_fixed_decision_xai import cli as legacy
from eddc_fixed_decision_xai.core import (RUNNER_VERSION, PROTOCOL_VERSION, TRACK_PRIMARY, SUCCESS_STATUSES, RESULT_SCHEMA,
    canonical_hash, build_records, build_plan, stage1_gate, summarize_plan, write_json, read_jsonl,
    sha256_file, compute_metrics, write_jsonl)
from eddc_fixed_decision_xai.runner import AttemptLedger, BudgetStopped, run_plan, recompute_summary
from eddc_fixed_decision_xai.native_evidence import readiness
from eddc_fixed_decision_xai.semantics import compare_decisions
from eddc_fixed_decision_xai.parameters import effective_parameters, real_factories
from eddc_fixed_decision_xai.input_representation import RULE_VERSION, transform
from eddc_fixed_decision_xai.response_diagnostics import exception_diagnostics
from eddc_fixed_decision_xai.telemetry import summarize_attempts
from eddc_fixed_decision_xai.cli_v2 import check_receipt

CONFIG = HERE / "protocol_config_v2_1.json"
SCRIPT = Path("eddc/scripts/running_script/cage4_experiment/run_eddc_v1_2_1_offline_xai_main_v2_1.sh")
PREFIX = Path("runs/contrast_experiment")
OUTPUTS = {mode: PREFIX / ("eddc_v1_2_1_fixed_decision_xai_" + name + "_v2_1")
           for mode, name in (("formal", "main"), ("smoke", "smoke"), ("backend-preflight", "backend_preflight"), ("dry-run", "dry_run"))}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def implementation_hashes(root):
    paths = list((root / HERE.relative_to(ROOT)).glob("*.py"))
    paths += [root / CONFIG.relative_to(ROOT), root / SCRIPT,
              root / load(root / CONFIG.relative_to(ROOT))["posthoc_prompt"],
              root / "eddc/contrast_experiment/data_preparation/core.py",
              root / "eddc/contrast_experiment/data_preparation/__init__.py"]
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(paths)}


def backend_binding(root, protocol):
    params = effective_parameters(root)
    return {"runner_version": RUNNER_VERSION, "protocol_version": PROTOCOL_VERSION,
            "effective_parameters": params, "config_hash": canonical_hash(protocol),
            "online_config_hash": sha256_file(root / protocol["online_config"]),
            "implementation_hashes": implementation_hashes(root)}


def guard_output(root, output):
    output = output.resolve()
    if output.parent != (root / PREFIX).resolve() or not output.name.startswith("eddc_v1_2_1_fixed_decision_xai_") or not output.name.endswith("_v2_1"):
        raise ValueError("output must be a separate v2.1 run directory ending _v2_1")
    return output


def preflight(root, protocol, binding, output):
    # Presence only; real_factories consumes credentials exclusively on user server execution.
    receipt = {"binding": binding, "time_utc": datetime.now(timezone.utc).isoformat(), "status": "FAIL",
               "credential_variable_present": protocol["credential_env"] in os.environ,
               "paths": [], "max_api_attempts": 2, "max_completion_tokens_per_call": 64,
               "billing_status": "BILLING_UNVERIFIABLE", "maximum_estimated_cost_usd": 0.0019712}
    try:
        receipt["sdk_version"] = importlib.metadata.version("openai")
        if not receipt["credential_variable_present"]:
            raise RuntimeError("CREDENTIAL_VARIABLE_ABSENT")
        pf, hf = real_factories(root, protocol)
        for name in ("eddc_pipeline", "posthoc"):
            ledger = AttemptLedger(output / (name + "_attempts.jsonl"), 1, 2112)
            ledger.set_context(backend_path=name)
            row = {"path": name, "status": "FAIL", "response_nonempty": False, "usage_status": "USAGE_NOT_RECORDED"}
            try:
                backend = pf(lambda _: None).llm_backend if name == "eddc_pipeline" else hf()
                backend.backend.max_tokens = 64
                backend.set_api_attempt_guard(ledger.before_api_attempt)
                raw = backend.generate([{"role": "user", "content": 'Return JSON {"ok":true}.'}])
                usage = summarize_attempts(read_jsonl(ledger.path))
                row.update(response_nonempty=isinstance(raw, str) and bool(raw.strip()), usage_status=usage["usage_status"])
                if row["response_nonempty"] and usage["responses_received"] == 1 and usage["usage_status"] == "RECORDED":
                    row["status"] = "PASS"
            except (Exception, BudgetStopped) as exc:
                row["exception_diagnostics"] = exception_diagnostics(exc)
            row["api_attempts"] = ledger.api_attempts
            receipt["paths"].append(row)
        if len(receipt["paths"]) == 2 and all(r["status"] == "PASS" for r in receipt["paths"]):
            receipt["status"] = "PASS"
    except Exception as exc:
        receipt["exception_diagnostics"] = exception_diagnostics(exc)
    receipt["actual_api_attempts"] = sum(r["api_attempts"] for r in receipt["paths"])
    write_json(output / "backend_preflight_receipt.json", receipt)
    return receipt


def validate(output, identity, plan, records, write=True):
    if load(output / "run_identity.json") != identity:
        raise ValueError("validation identity mismatch")
    if canonical_hash(read_jsonl(output / "records.jsonl")) != canonical_hash(records):
        raise ValueError("validation frozen records mismatch")
    if read_jsonl(output / "trial_plan.jsonl") != plan or read_jsonl(output / "trial_plan.lock.jsonl") != plan:
        raise ValueError("validation plan lock mismatch")
    results = read_jsonl(output / "results.jsonl") if (output / "results.jsonl").exists() else []
    attempts = read_jsonl(output / "attempts.jsonl") if (output / "attempts.jsonl").exists() else []
    summary = recompute_summary(results, plan, attempts)
    same = load(output / "summary.json") == summary
    manifest = load(output / "run_manifest.json")
    expected = {t["trial_id"]: t for t in plan}
    identity_ok = all(r.get("run_identity_hash") == canonical_hash(identity) and
                      r.get("schema_version") == RESULT_SCHEMA and
                      all(r.get(k) == v for k, v in expected.get(r["trial_id"], {}).items() if k != "schema_version") and
                      r.get("decision_equivalence") == compare_decisions(r.get("historical_y"), r.get("observed_y")) for r in results)
    identity_ok = identity_ok and manifest.get("run_identity") == identity and manifest.get("run_identity_hash") == canonical_hash(identity)
    attempt_ok = not summary["usage"]["identity_errors"] and all(
        r.get("trial_id") in expected for r in attempts if r.get("event") == "api_attempt_started")
    structural = same and identity_ok and attempt_ok and not summary["foreign_trial_ids"] and not summary["duplicate_trial_ids"]
    successful = structural and not summary["missing_trial_ids"] and all(r["status"] in SUCCESS_STATUSES for r in results)
    successful = successful and manifest.get("run_status") == "completed" and manifest.get("experiment_complete") is True
    usage = summary["usage"]
    successful = successful and usage["usage_status"] == "RECORDED" and not usage["foreign_attempt_ids"] and not any(usage["duplicate_attempt_ids"].values())
    if identity.get("mode") == "formal":
        successful = successful and readiness(records)["status"] == "READY"
    report = {"status": "PASS" if successful else "FAIL", "structural_recomputation_pass": bool(structural),
              "experiment_success": bool(successful), "summary_exact_match": same,
              "missing": len(summary["missing_trial_ids"]), "duplicate": len(summary["duplicate_trial_ids"]),
              "foreign": len(summary["foreign_trial_ids"]), "weighted_total_score": "NOT_MEASURED"}
    if write:
        if structural:
            metrics = compute_metrics(results, records, TRACK_PRIMARY)
            write_jsonl(output / "record_metrics.jsonl", metrics.pop("record_metrics"))
            write_json(output / "metrics_summary.json", metrics)
        write_json(output / "validation.json", report)
    return report


def enforce_formal_gate(audit, receipt, binding, smoke_check):
    check_receipt(receipt, binding)
    if audit["status"] != "READY":
        raise ValueError("EVIDENCE_PROTOCOL_BLOCKED: frozen source cannot support episode-level native evidence comparison")
    if not smoke_check():
        raise ValueError("matching successful v2.1 smoke required")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("dry-run", "backend-preflight", "smoke", "formal", "validate"))
    p.add_argument("--repo-root", type=Path, default=ROOT)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--receipt", type=Path)
    p.add_argument("--smoke-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-api-attempts", type=int)
    p.add_argument("--max-total-tokens", type=int)
    args = p.parse_args(argv)
    root = args.repo_root.resolve()
    output = guard_output(root, root / (args.output_dir or OUTPUTS["formal" if args.mode == "validate" else args.mode]))
    if args.resume and args.mode not in {"smoke", "formal"}:
        raise ValueError("resume is only permitted for identity-matched v2.1 smoke/formal")
    if args.mode != "validate" and output.exists() and not args.resume:
        raise FileExistsError("output exists and overwrite is forbidden")
    protocol = load(root / CONFIG.relative_to(ROOT))
    binding = backend_binding(root, protocol)
    gate = stage1_gate(root / legacy.DEFAULT_MANIFEST_DIR, root / legacy.DEFAULT_SOURCE_DIR, root)
    main_records = build_records(gate, root / legacy.DEFAULT_SOURCE_DIR, "formal")
    audit = readiness(main_records)
    existing = load(output / "run_identity.json") if args.mode == "validate" or args.resume else None
    if existing and (existing.get("runner_version") != RUNNER_VERSION or existing.get("protocol_version") != PROTOCOL_VERSION):
        raise ValueError("cross-version resume/validate forbidden")
    if args.resume and (read_jsonl(output / "records.jsonl") != (build_records(gate, root / legacy.DEFAULT_SOURCE_DIR, "smoke") if args.mode == "smoke" else main_records)):
        raise ValueError("resume records mismatch")
    panel = existing["mode"] if args.mode == "validate" else ("smoke" if args.mode == "smoke" else "formal")
    if panel not in {"formal", "smoke"}:
        raise ValueError("invalid panel identity")
    records = build_records(gate, root / legacy.DEFAULT_SOURCE_DIR, "smoke") if panel == "smoke" else main_records
    plan = build_plan(records, panel, TRACK_PRIMARY)
    bounds = summarize_plan(plan, binding["effective_parameters"])
    limits = {"max_api_attempts": args.max_api_attempts, "max_total_tokens": args.max_total_tokens}
    if args.mode == "validate": limits = existing["budget_limits"]
    for key, bound in (("max_api_attempts", bounds["api_attempt_upper_bound"]), ("max_total_tokens", bounds["token_upper_bound"])):
        if limits[key] is None: limits[key] = min(bound, protocol["default_" + key])
        if not 0 < limits[key] <= bound: raise ValueError("budget must stay within frozen upper bound")
    identity = {"schema_version": "eddc-fixed-decision-xai-run-identity-v2.1", "runner_version": RUNNER_VERSION, "protocol_version": PROTOCOL_VERSION, "backend_binding": binding,
                "stage1_identity": gate["stage1_run_identity_hash"], "stage1_artifacts": gate["stage1_artifact_hashes"],
                "protected_files": gate["protected_files"], "plan_hash": canonical_hash(plan), "mode": panel,
                "experiment_track": TRACK_PRIMARY, "readiness_hash": canonical_hash(audit), "budget_limits": limits,
                "input_representation_rule": RULE_VERSION, "records_hash": canonical_hash(records)}
    if existing and existing != identity:
        raise ValueError("resume/validation identity mismatch")
    if args.mode == "validate":
        report = validate(output, identity, plan, records)
        print(json.dumps(report, ensure_ascii=False, indent=2)); return 0 if report["status"] == "PASS" else 2
    if args.mode in {"smoke", "formal"}:
        receipt = load(root / (args.receipt or OUTPUTS["backend-preflight"] / "backend_preflight_receipt.json"))
        if args.mode == "smoke": check_receipt(receipt, binding)
        else:
            def smoke_check():
                smoke = guard_output(root, root / (args.smoke_dir or OUTPUTS["smoke"]))
                sid = load(smoke / "run_identity.json")
                sr = build_records(gate, root / legacy.DEFAULT_SOURCE_DIR, "smoke")
                sp = build_plan(sr, "smoke", TRACK_PRIMARY)
                expected = {**identity, "mode": "smoke", "plan_hash": canonical_hash(sp), "records_hash": canonical_hash(sr), "budget_limits": sid["budget_limits"]}
                return sid == expected and validate(smoke, sid, sp, sr, write=False)["experiment_success"]
            enforce_formal_gate(audit, receipt, binding, smoke_check)
    legacy._prepare_output(output, args.resume, False)
    if args.mode == "backend-preflight":
        write_json(output / "native_evidence_readiness.json", audit)
        report = preflight(root, protocol, binding, output)
        print(json.dumps(report, ensure_ascii=False, indent=2)); return 0 if report["status"] == "PASS" else 2
    legacy._write_package_inputs(output, records, plan, identity, args.resume)
    if args.resume and (read_jsonl(output / "records.jsonl") != records or read_jsonl(output / "trial_plan.jsonl") != plan):
        raise ValueError("resume records or plan mismatch")
    write_json(output / "native_evidence_readiness.json", audit)
    write_json(output / "effective_parameters.json", binding["effective_parameters"])
    from eddc_fixed_decision_xai.core import posthoc_input
    certificates = [transform(posthoc_input(r), r)[1] for r in records]
    write_jsonl(output / "input_equivalence_certificates.jsonl", certificates)
    if args.mode == "dry-run":
        report = {"runner_version": RUNNER_VERSION, "protocol_version": PROTOCOL_VERSION, "plan_hash": identity["plan_hash"],
                  "plan_summary": bounds, "budget_limits": limits, "native_evidence_status": audit["status"],
                  "network_backend_instantiated": False, "credentials_read": False, "API_called": False,
                  "experiment_complete": False, "formal_gate": "matching receipt + native readiness + successful matching smoke",
                  "maximum_log_estimate_usd": (bounds["token_upper_bound"] * 1.32 / 1_000_000),
                  "cost_basis": "conservative all-tokens-at-frozen-output-price upper bound; not forecast or bill",
                  "posthoc_completion_policy": binding["effective_parameters"]["posthoc_cap_source"]}
        write_json(output / "dry_run_manifest.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2)); return 0
    pf, hf = real_factories(root, protocol)
    manifest = run_plan(plan, records, output, identity, pf, hf, load(root / protocol["posthoc_prompt"]),
                        limits["max_api_attempts"], limits["max_total_tokens"], panel)
    stage1_gate(root / legacy.DEFAULT_MANIFEST_DIR, root / legacy.DEFAULT_SOURCE_DIR, root)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if manifest["run_status"] == "completed" and manifest["experiment_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
