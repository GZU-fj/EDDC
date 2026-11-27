#!/usr/bin/env python3
"""V2 non-LIME run package. Real transport exists only behind explicit server modes."""
import argparse
import copy
import importlib.metadata
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "eddc"))
sys.path.insert(0, str(HERE.parent))
from eddc_fixed_decision_xai import cli as legacy
from eddc_fixed_decision_xai.core import (RUNNER_VERSION, PROTOCOL_VERSION, TRACK_PRIMARY, canonical_hash,
    build_records, build_plan, stage1_gate, summarize_plan, write_json, read_jsonl, sha256_file, compute_metrics, write_jsonl)
from eddc_fixed_decision_xai.runner import AttemptLedger, BudgetStopped, run_plan, recompute_summary
from eddc_fixed_decision_xai.native_evidence import readiness
from eddc_fixed_decision_xai.semantics import compare_decisions

CONFIG = HERE / "protocol_config_v2.json"
SCRIPT = Path("eddc/scripts/running_script/cage4_experiment/run_eddc_v1_2_1_offline_xai_main_v2.sh")
PREFIX = Path("runs/contrast_experiment")
OUTPUTS = {"formal": PREFIX / "eddc_v1_2_1_fixed_decision_xai_main_v2",
           "smoke": PREFIX / "eddc_v1_2_1_fixed_decision_xai_smoke_v2",
           "dry-run": PREFIX / "eddc_v1_2_1_fixed_decision_xai_dry_run_v2",
           "backend-preflight": PREFIX / "eddc_v1_2_1_fixed_decision_xai_backend_preflight_v2"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def implementation_hashes(root):
    paths = [p for p in (root / HERE.relative_to(ROOT)).glob("*.py")]
    paths += [root / CONFIG.relative_to(ROOT), root / legacy.CONFIG_PATH, root / legacy.PROMPT_PATH,
              root / SCRIPT, root / "eddc/contrast_experiment/data_preparation/core.py",
              root / "eddc/contrast_experiment/data_preparation/__init__.py"]
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(paths)}


def backend_binding(root, protocol):
    import yaml
    online = yaml.safe_load((root / legacy.ONLINE_CONFIG).read_text(encoding="utf-8"))
    backend = online["backend"]
    paths = {}
    for name, config in (("eddc_pipeline", backend), ("posthoc", protocol["posthoc_backend"])):
        url = str(config.get("base_url") or protocol["posthoc_backend"]["base_url"])
        parsed = urlsplit(url)
        if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.scheme != "https":
            raise ValueError("backend URL must be credential-free HTTPS without query or fragment")
        paths[name] = {"backend_type": config.get("type", "openai_compatible"), "model": config["model"],
                       "base_url": url, "endpoint_domain": parsed.hostname}
    return {"runner_version": RUNNER_VERSION, "protocol_version": PROTOCOL_VERSION,
            "backends": paths, "config_hash": canonical_hash(protocol),
            "online_config_hash": sha256_file(root / legacy.ONLINE_CONFIG),
            "implementation_hashes": implementation_hashes(root)}


def check_receipt(receipt, binding):
    if receipt.get("binding") != binding or receipt.get("status") != "PASS":
        raise ValueError("matching successful backend-preflight receipt required")
    rows = receipt.get("paths") or []
    if len(rows) != 2 or {r.get("path") for r in rows} != {"eddc_pipeline", "posthoc"}:
        raise ValueError("preflight must cover both backend paths")
    if not all(r.get("status") == "PASS" and r.get("response_nonempty") and r.get("usage_status") == "RECORDED" and r.get("api_attempts") == 1 for r in rows):
        raise ValueError("preflight response/usage incomplete")


def preflight(root, protocol, binding, output):
    # Presence check does not retrieve credential values. Only server SDK construction consumes credentials.
    env_name = str(protocol["posthoc_backend"]["api_key_env"])
    receipt = {"binding": binding, "time_utc": datetime.now(timezone.utc).isoformat(), "status": "FAIL",
               "credential_variable_present": env_name in os.environ,
               "proxy_variables_set": {k: k in os.environ for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")},
               "paths": [], "max_api_attempts": 2, "max_completion_tokens_per_call": 64,
               "maximum_estimated_cost_usd": (2 * 2048 * 0.44 + 2 * 64 * 1.32) / 1_000_000,
               "pricing_basis": "frozen protocol peak cache-miss snapshot; not current tariff or final bill",
               "billing_status": "BILLING_UNVERIFIABLE"}
    try:
        receipt["sdk_version"] = importlib.metadata.version("openai")
        if not receipt["credential_variable_present"]:
            raise RuntimeError("CREDENTIAL_VARIABLE_ABSENT")
        pf, hf = legacy._real_factories(root, protocol)
        # Construct pipeline only to obtain its configured backend; do not execute pipeline.run.
        for name in ("eddc_pipeline", "posthoc"):
            ledger = AttemptLedger(output / (name + "_attempts.jsonl"), 1, 2112)
            row = {"path": name, "status": "FAIL", "response_nonempty": False, "usage_status": "USAGE_NOT_RECORDED"}
            try:
                backend = pf(lambda _: None).llm_backend if name == "eddc_pipeline" else hf()
                backend.backend.max_tokens = 64
                backend.set_api_attempt_guard(ledger.before_api_attempt)
                raw = backend.generate([{"role": "user", "content": 'Return JSON {"ok":true}.'}])
                usage = __import__("eddc_fixed_decision_xai.telemetry", fromlist=["summarize_attempts"]).summarize_attempts(read_jsonl(ledger.path))
                row.update(response_nonempty=isinstance(raw, str) and bool(raw.strip()), usage_status=usage["usage_status"])
                if row["response_nonempty"] and usage["responses_received"] == 1 and usage["usage_status"] == "RECORDED": row["status"] = "PASS"
            except (Exception, BudgetStopped) as exc:
                row["exception_type"] = type(exc).__name__
                row["cause_types"] = []
                cause = exc.__cause__
                while cause is not None and len(row["cause_types"]) < 5:
                    row["cause_types"].append(type(cause).__name__)
                    cause = cause.__cause__
            row["api_attempts"] = ledger.api_attempts
            receipt["paths"].append(row)
        if len(receipt["paths"]) == 2 and all(r["status"] == "PASS" for r in receipt["paths"]): receipt["status"] = "PASS"
    except Exception as exc:
        receipt["exception_type"] = type(exc).__name__
    receipt["actual_api_attempts"] = sum(r["api_attempts"] for r in receipt["paths"])
    write_json(output / "backend_preflight_receipt.json", receipt)
    return receipt


def validate(output, identity, plan, records):
    if load(output / "run_identity.json") != identity: raise ValueError("validation identity mismatch")
    results = read_jsonl(output / "results.jsonl")
    attempts = read_jsonl(output / "attempts.jsonl") if (output / "attempts.jsonl").exists() else []
    summary = recompute_summary(results, plan, attempts)
    same = load(output / "summary.json") == summary
    manifest = load(output / "run_manifest.json")
    structural = same and not summary["foreign_trial_ids"] and not summary["duplicate_trial_ids"]
    identities = all(r.get("run_identity_hash") == canonical_hash(identity) for r in results)
    expected = {t["trial_id"]: t for t in plan}
    identities = identities and all(all(r.get(k) == v for k, v in expected.get(r["trial_id"], {}).items()) for r in results)
    identities = identities and all(r.get("decision_equivalence") == compare_decisions(r.get("historical_y"), r.get("observed_y")) for r in results)
    successful = structural and identities and not summary["missing_trial_ids"] and manifest.get("run_status") == "completed" and manifest.get("experiment_complete") is True
    from eddc_fixed_decision_xai.core import SUCCESS_STATUSES
    successful = successful and all(r["status"] in SUCCESS_STATUSES for r in results)
    successful = successful and summary["usage"]["usage_status"] == "RECORDED"
    successful = successful and not summary["usage"]["foreign_attempt_ids"] and not any(summary["usage"]["duplicate_attempt_ids"].values())
    if structural and identities:
        metrics = compute_metrics(results, records, TRACK_PRIMARY)
        write_jsonl(output / "record_metrics.jsonl", metrics.pop("record_metrics"))
        write_json(output / "metrics_summary.json", metrics)
    report = {"status": "PASS" if successful else "FAIL", "structural_recomputation_pass": bool(structural and identities),
              "experiment_success": bool(successful), "missing": len(summary["missing_trial_ids"]),
              "duplicate": len(summary["duplicate_trial_ids"]), "foreign": len(summary["foreign_trial_ids"]),
              "summary_exact_match": same, "weighted_total_score": "NOT_MEASURED"}
    write_json(output / "validation.json", report)
    return report


def main(argv=None):
    if RUNNER_VERSION != "eddc-fixed-decision-xai-runner-v2.0.0":
        raise ValueError("v2 execution retired; historical outputs read-only; use cli_v2_1.py")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("dry-run", "backend-preflight", "smoke", "formal", "validate"))
    p.add_argument("--repo-root", type=Path, default=ROOT)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--receipt", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-api-attempts", type=int)
    p.add_argument("--max-total-tokens", type=int)
    args = p.parse_args(argv)
    root = args.repo_root.resolve()
    protocol = load(root / CONFIG.relative_to(ROOT))
    binding = backend_binding(root, protocol)
    gate = stage1_gate(root / legacy.DEFAULT_MANIFEST_DIR, root / legacy.DEFAULT_SOURCE_DIR, root)
    main_records = build_records(gate, root / legacy.DEFAULT_SOURCE_DIR, "formal")
    audit = readiness(main_records)
    panel = "smoke" if args.mode == "smoke" else "formal"
    records = build_records(gate, root / legacy.DEFAULT_SOURCE_DIR, "smoke") if panel == "smoke" else main_records
    plan = build_plan(records, panel, TRACK_PRIMARY)
    bounds = summarize_plan(plan)
    output = (root / (args.output_dir or OUTPUTS["formal" if args.mode == "validate" else args.mode])).resolve()
    # No user-supplied historical/source output can bypass the v2-only path boundary.
    if output.parent != (root / PREFIX).resolve() or not output.name.startswith("eddc_v1_2_1_fixed_decision_xai_") or not output.name.endswith("_v2"):
        raise ValueError("output must be a separate v2 run directory")
    limits = {"max_api_attempts": args.max_api_attempts, "max_total_tokens": args.max_total_tokens}
    if args.mode == "validate" and (output / "run_identity.json").exists(): limits = load(output / "run_identity.json")["budget_limits"]
    for key, bound in (("max_api_attempts", bounds["api_attempt_upper_bound"]), ("max_total_tokens", bounds["token_upper_bound"])):
        if limits[key] is None: limits[key] = min(bound, 6000 if key == "max_api_attempts" else 10_000_000)
        if not 0 < limits[key] <= bound: raise ValueError("budget must stay within frozen upper bound")
    identity = {"runner_version": RUNNER_VERSION, "protocol_version": PROTOCOL_VERSION, "backend_binding": binding,
                "stage1_identity": gate["stage1_run_identity_hash"], "stage1_artifacts": gate["stage1_artifact_hashes"],
                "protected_files": gate["protected_files"], "plan_hash": canonical_hash(plan), "mode": panel,
                "experiment_track": TRACK_PRIMARY, "readiness_hash": canonical_hash(audit), "budget_limits": limits}
    if args.mode == "validate":
        report = validate(output, identity, plan, records)
        print(json.dumps(report, ensure_ascii=False, indent=2)); return 0 if report["status"] == "PASS" else 2
    if args.mode in {"smoke", "formal"}:
        receipt_path = root / (args.receipt or (OUTPUTS["backend-preflight"] / "backend_preflight_receipt.json"))
        check_receipt(load(receipt_path), binding)
        if args.mode == "formal" and audit["status"] != "READY":
            raise ValueError("EVIDENCE_PROTOCOL_BLOCKED: frozen source cannot support episode-level native evidence comparison")
        if args.mode == "formal":
            smoke = root / OUTPUTS["smoke"]
            smoke_identity = load(smoke / "run_identity.json")
            smoke_records = build_records(gate, root / legacy.DEFAULT_SOURCE_DIR, "smoke")
            smoke_plan = build_plan(smoke_records, "smoke", TRACK_PRIMARY)
            expected_smoke = {**identity, "mode": "smoke", "plan_hash": canonical_hash(smoke_plan), "budget_limits": smoke_identity["budget_limits"]}
            if smoke_identity != expected_smoke or not validate(smoke, smoke_identity, smoke_plan, smoke_records)["experiment_success"]:
                raise ValueError("matching successful v2 smoke required; FAILED_BACKEND is forbidden")
    legacy._prepare_output(output, args.resume, False)
    if args.mode == "backend-preflight":
        if args.resume: raise ValueError("preflight does not resume")
        write_json(output / "native_evidence_readiness.json", audit)
        report = preflight(root, protocol, binding, output)
        print(json.dumps(report, ensure_ascii=False, indent=2)); return 0 if report["status"] == "PASS" else 2
    legacy._write_package_inputs(output, records, plan, identity, args.resume)
    write_json(output / "native_evidence_readiness.json", audit)
    if args.mode == "dry-run":
        report = {"runner_version": RUNNER_VERSION, "protocol_version": PROTOCOL_VERSION, "plan_hash": identity["plan_hash"],
                  "plan_summary": bounds, "native_evidence_status": audit["status"], "network_backend_instantiated": False,
                  "credentials_read": False, "API_called": False, "experiment_complete": False,
                  "backend_preflight_max_calls": 2, "backend_preflight_max_estimated_usd": 0.0019712,
                  "formal_gate": "receipt + native evidence per episode + identity-matched successful smoke"}
        write_json(output / "dry_run_manifest.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2)); return 0
    pf, hf = legacy._real_factories(root, protocol)
    manifest = run_plan(plan, records, output, identity, pf, hf, load(root / legacy.PROMPT_PATH),
                        limits["max_api_attempts"], limits["max_total_tokens"], panel)
    stage1_gate(root / legacy.DEFAULT_MANIFEST_DIR, root / legacy.DEFAULT_SOURCE_DIR, root)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if manifest["run_status"] == "completed" and manifest["experiment_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
