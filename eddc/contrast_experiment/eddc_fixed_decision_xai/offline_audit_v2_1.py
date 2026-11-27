"""Read-only source audits; all derived evidence is written outside historical runs."""
import collections
import hashlib
import json
import re
import subprocess
from pathlib import Path
from . import core, cli
from .input_representation import transform
from .native_evidence import readiness, MAPPING_VERSION, map_native
from .response_diagnostics import content_diagnostics
from .telemetry import summarize_attempts

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = HERE / "repair_v2_1_artifacts"
SMOKE = Path("runs/contrast_experiment/eddc_v1_2_1_fixed_decision_xai_smoke_v2")


def historical_regression(root=ROOT):
    path = root / SMOKE / "attempts.jsonl"
    rows = core.read_jsonl(path)
    starts = [r for r in rows if r.get("event") == "api_attempt_started"]
    usage = {r["global_api_attempt"]: r for r in rows if r.get("event") == "api_usage"}
    samples, mapping = [], []
    current = None
    for line, row in enumerate(rows, 1):
        if row.get("event") == "api_attempt_started":
            current = row
            key = (row["trial_id"], "posthoc") if row["method"] == core.METHOD_POSTHOC else (row["trial_id"], "historical_generate", row["logical_call"])
            mapping.append({"source_line": line, "global_api_attempt": row["global_api_attempt"],
                            "reconstructed_logical_call_id": core.canonical_hash(key),
                            "schema_attempt": row.get("posthoc_attempt", 1), "method": row["method"],
                            "basis": "same posthoc trial groups first/correction; native stage corroborated by following TRACE"})
        elif row.get("status") == "TRACE" and current and current["method"] == core.METHOD_NATIVE:
            mapping[-1]["native_stage"] = row.get("step_name") or row.get("llm_step")
            mapping[-1]["native_trace_line"] = line
        elif row.get("status") == "RETURNED" and row.get("method") == core.METHOD_POSTHOC:
            raw = row["raw_response"]
            samples.append({"source_path": path.relative_to(root).as_posix(), "source_sha256": core.sha256_file(path),
                            "source_line": line, "global_api_attempt": current["global_api_attempt"],
                            "trial_id": row["trial_id"], "schema_attempt": row["posthoc_attempt"],
                            "raw_response": raw, "diagnostics": content_diagnostics(raw),
                            "finish_reason": "NOT_RECORDED", "reasoning_fields": "NOT_RECORDED", "reasoning_tokens": None,
                            "usage": usage[current["global_api_attempt"]],
                            "historical_schema_status": "FAILED_SCHEMA"})
    report = {"source_sha256": core.sha256_file(path), "reconstruction_rule": "historical-smoke-v2-logical-reconstruction-v2.1",
              "api_attempts": len(starts), "logical_calls": len({r["reconstructed_logical_call_id"] for r in mapping}),
              "schema_retries": sum(r["method"] == core.METHOD_POSTHOC and r["schema_attempt"] == 2 for r in mapping),
              "transport_retries_recorded": sum(bool(r.get("retry")) for r in starts),
              "posthoc_logical_calls": len({r["trial_id"] for r in starts if r["method"] == core.METHOD_POSTHOC}),
              "native_logical_calls": sum(r["method"] == core.METHOD_NATIVE for r in mapping),
              "usage_recomputed": summarize_attempts(rows), "responses": len(samples),
              "content_lengths": dict(collections.Counter(len(r["raw_response"]) for r in samples)),
              "completion_tokens": dict(collections.Counter(r["usage"]["completion_tokens"] for r in samples)),
              "history_modified": False, "mapping": mapping}
    assert (report["api_attempts"], report["logical_calls"], report["schema_retries"]) == (20, 14, 6)
    assert {len(r["raw_response"]) for r in samples} == {0, 253}
    assert len(samples) == 12 and sum(not r["raw_response"] for r in samples) == 11
    assert all(r["usage"]["completion_tokens"] == 2048 for r in samples)
    assert all(r.get("native_stage") for r in mapping if r["method"] == core.METHOD_NATIVE)
    return samples, report


def representation_audit(records):
    certificates = [transform(core.posthoc_input(r), r)[1] for r in records]
    counts = collections.Counter(c["status"] for c in certificates)
    before = sum(c["before_utf8_bytes"] for c in certificates)
    after = sum(c["after_utf8_bytes"] for c in certificates)
    return certificates, {"records": len(records), "counts": dict(counts), "before_utf8_bytes": before,
                          "after_utf8_bytes": after, "saved_utf8_bytes": before-after,
                          "reduction_fraction": (before-after)/before, "bytes_are_not_tokens": True,
                          "exact_roundtrip_all": all(c["restored_hash"] == c["before_hash"] for c in certificates)}


def raw_native_review(root, records):
    """Search actual saved model output only, never inputs/normalized added facts."""
    selected = {(r["episode"], r["step"], r["agent"]): r for r in records}
    io_path = root / cli.DEFAULT_SOURCE_DIR / "llm_io.jsonl"
    references, sources, counts = [], [], collections.Counter()

    def leaves(value, path=""):
        if isinstance(value, dict):
            for key, val in value.items(): yield from leaves(val, path + "/" + key)
        elif isinstance(value, list):
            for i, val in enumerate(value): yield from leaves(val, path + "/" + str(i))
        elif isinstance(value, str): yield path, value

    for line, row in core.iter_jsonl(io_path):
        record = selected.get((row.get("episode"), row.get("step"), row.get("agent")))
        if record is None: continue
        raw = row.get("raw_output")
        locator = {"record_id": record["record_id"], "episode": record["episode"], "step": record["step"], "agent": record["agent"],
                   "source_path": io_path.relative_to(root).as_posix(), "source_line": line,
                   "llm_step": row.get("llm_step"), "schema_attempt": row.get("attempt"),
                   "raw_output_hash": core.canonical_hash(raw)}
        sources.append(locator)
        counts["saved_llm_outputs"] += 1
        try: parsed = json.loads(raw)
        except (ValueError, TypeError):
            counts["raw_json_unparseable"] += 1
            continue
        for path, text in leaves(parsed):
            hits = []
            for unit in record["evidence_universe"]:
                entity = str(unit.get("entity") or "")
                uid = unit["unit_id"]
                match = "exact_evidence_id" if uid in text else ("exact_entity_token" if entity and re.search(r"(?<![\w-])"+re.escape(entity)+r"(?![\w-])",text) else None)
                closure = unit.get("source_closure") or {}
                hashes = [v["hash"] for v in closure.get("history_event_hashes", [])] + closure.get("graph_signal_hashes", [])
                if not match and any(h in text for h in hashes): match = "exact_closure_hash"
                if match: hits.append({"unit_id": uid, "match_basis": match})
            if hits:
                action_only = any(k in path.split("/") for k in ("action", "original_action", "recommended_action", "action_type", "audit_target", "replacement_action", "selected_action", "strategy", "required_changes", "retarget_candidate_impacts"))
                whole = map_native(record["historical_native_raw"], record["evidence_universe"], record["step"])
                already_resolved = all(h["unit_id"] in whole.get("uniquely_resolved_before_hard_gate", []) for h in hits)
                references.append({**locator, "json_pointer": path, "reference_text": text, "matches": hits,
                                   "unique": len(hits)==1, "action_field_only": action_only,
                                   "already_uniquely_resolved_by_existing_rule": already_resolved,
                                   "whole_record_status": whole["status"], "unresolved_reference_count": len(whole["invalid_reference_ids"]),
                                   "verdict": "ACTION_IDENTITY_NOT_EVIDENCE_CITATION" if action_only else ("ALREADY_RESOLVED_BUT_RECORD_HARD_GATE_BLOCKED" if already_resolved else "REQUIRES_MAPPING_REVIEW")})
    return {"review_rule_version": "raw-native-exact-reference-audit-v2.1", "mapping_rule_version": MAPPING_VERSION,
            "source_sha256": core.sha256_file(io_path), "counts": dict(counts), "sources": sources,
            "reference_candidates": references, "unique_non_action_candidates": sum(r["unique"] and not r["action_field_only"] for r in references),
            "no_resampling": True, "no_regeneration": True}


def provenance(root):
    history = json.loads((root / SMOKE / "run_identity.json").read_text(encoding="utf-8"))
    hashes = history["backend_binding"]["implementation_hashes"]
    rows = []
    for path, old in hashes.items():
        item = {"path": path, "historical_declared_sha256": old, "working_sha256": core.sha256_file(root / path)}
        proc = subprocess.run(["git", "show", "HEAD:"+path], cwd=root, capture_output=True, check=False)
        item["head_sha256"] = hashlib.sha256(proc.stdout).hexdigest() if proc.returncode == 0 else "NOT_IN_HEAD"
        item["historical_source_recovered"] = item["head_sha256"] == old
        rows.append(item)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    return {"head": head, "historical_runner_version": history["runner_version"], "files": rows,
            "warning": "matching content hashes identify bytes only; differing HEAD cannot establish historical code behavior"}


def run_audits(root=ROOT, artifacts=ARTIFACTS):
    samples, history = historical_regression(root)
    core.write_jsonl(artifacts / "historical_posthoc_regression.jsonl", samples)
    core.write_json(artifacts / "historical_retry_usage_reconstruction.json", history)
    core.write_json(artifacts / "code_provenance.json", provenance(root))
    gate = core.stage1_gate(root / cli.DEFAULT_MANIFEST_DIR, root / cli.DEFAULT_SOURCE_DIR, root)
    main = core.build_records(gate, root / cli.DEFAULT_SOURCE_DIR, "formal")
    # Stage-1 panels are independently frozen; smoke need not be a main subset.
    smoke = core.build_records(gate, root / cli.DEFAULT_SOURCE_DIR, "smoke")
    assert len(main) == 100 and len(smoke) == 10
    stats = {}
    for name, records in (("main", main), ("smoke", smoke)):
        certs, stats[name] = representation_audit(records)
        core.write_jsonl(artifacts / (name + "_input_equivalence_certificates.jsonl"), certs)
    core.write_json(artifacts / "input_representation_summary.json", stats)
    audit = readiness(main)
    core.write_json(artifacts / "native_evidence_readiness_v2_1.json", audit)
    core.write_jsonl(artifacts / "native_mapping_diagnostics.jsonl", [{"record_id":r["record_id"],
        "original_native_hash":core.canonical_hash(r["historical_native_raw"]),
        "mapping":map_native(r["historical_native_raw"],r["evidence_universe"],r["step"])} for r in main])
    review = raw_native_review(root, main)
    core.write_json(artifacts / "native_raw_reference_review.json", review)
    return {"history": {k:history[k] for k in ("api_attempts","logical_calls","schema_retries","content_lengths")},
            "representation": stats, "native_readiness": audit["counts"], "raw_native_candidates": review["unique_non_action_candidates"]}
