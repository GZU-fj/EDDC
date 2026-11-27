"""Identity checks and new-output-only native scoring; no model imports."""
import json
from pathlib import Path

from .artifacts import file_hash, new_directory, read_jsonl, write_json, write_jsonl
from .contracts import digest
from .projection import load_panel
from .minimum_projection import qualification
from .minimum_scoring import VERSION, evidence_catalog, native_fields, report_table1, score_texts


def indexed(rows, key="sample_id"):
    result = {}
    for row in rows:
        if row[key] in result:
            raise ValueError(f"duplicate {key}")
        result[row[key]] = row
    return result


def load_run(panel, run_root):
    rows, contexts, sources, pm = load_panel(panel)
    by_id = indexed(rows)
    manifest = json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
    config_path = run_root / "config.json"
    if not config_path.exists() or digest(json.loads(config_path.read_text(encoding="utf-8"))) != manifest["config_hash"]:
        raise ValueError("run config identity mismatch")
    ids = manifest["sample_ids"]
    if len(ids) != len(set(ids)) or set(ids)-set(by_id):
        raise ValueError("duplicate/orphan assigned ID")
    selected = [by_id[sid] for sid in ids]
    if manifest["panel_manifest_hash"] != digest(pm) or manifest["input_set_hash"] != digest(sorted((r["sample_id"], r["input_hash"]) for r in selected)):
        raise ValueError("run/panel identity mismatch")
    path = run_root / "raw/results.jsonl"
    results = indexed(read_jsonl(path)) if path.exists() else {}
    if set(results)-set(ids):
        raise ValueError("orphan result")
    for sid, result in results.items():
        if (result["input_hash"] != by_id[sid]["input_hash"] or result["method_id"] != manifest["method"]
                or result["method_identity"] != manifest["identity"]
                or result["result_hash"] != digest({k: v for k, v in result.items() if k != "result_hash"})):
            raise ValueError("result identity/hash mismatch")
        if result.get("source", {}).get("capture_record_id") != sources[sid]["capture_record_id"]:
            raise ValueError("result source capture mismatch")
    return selected, contexts, sources, pm, manifest, results


def bind_source(source, sources):
    expected = {x["source_sha256"] for x in sources.values()}
    if expected != {file_hash(source)}:
        raise ValueError("Full-F source file identity mismatch")
    raw = indexed(read_jsonl(source), "capture_record_id")
    for sid, src in sources.items():
        record = raw[src["capture_record_id"]]
        if (record["input_hash"] != src["capture_input_hash"] or record["input_hash"] != digest(record["frozen_f_input"])
                or record["episode"] != src["source_episode"] or digest([src["source_sha256"], record["capture_record_id"]]) != sid):
            raise ValueError("Full-F record binding mismatch")
    return raw


def terminal_calls(run_root):
    """Collapse STARTED/terminal snapshots by call ID without counting twice."""
    path = run_root / "raw/calls.jsonl"
    if not path.exists():
        return None
    calls = {}
    for row in read_jsonl(path):
        key = row["call_id"]
        previous = calls.get(key)
        if previous and previous["status"] != "STARTED" and previous != row:
            raise ValueError("conflicting terminal call snapshots")
        if previous and previous["status"] == "STARTED" and previous.get("context") != row.get("context"):
            raise ValueError("call binding changed")
        calls[key] = row
    return list(calls.values())


def score_native(panel, run_root, source, output):
    rows, contexts, sources, pm, manifest, results = load_run(panel, run_root)
    method = manifest["method"]
    if method not in {"eddc", "castro", "hammar"}:
        raise ValueError("not a table 1 method")
    raw = bind_source(source, sources)
    calls = terminal_calls(run_root)
    original_native = indexed(read_jsonl(panel / "native/eddc.jsonl")) if method == "eddc" else {}
    model_path = run_root / "model_identity.json"
    model_identity = json.loads(model_path.read_text(encoding="utf-8")) if model_path.exists() else None
    scored = []
    for row in rows:
        sid = row["sample_id"]
        result = results.get(sid)
        frozen = raw[sources[sid]["capture_record_id"]]["frozen_f_input"]
        native = (result or {}).get("native_output") or {}
        q = qualification(contexts[sid]) if method == "castro" else {"state": "APPLICABLE", "checks": {}}
        state = "COMPLETED" if result and result["status"] == "VALID" else (result or {}).get("status", "NOT_MEASURED")
        parse = "VALID" if state == "COMPLETED" else "NOT_MEASURED"
        own_calls = [c for c in calls or [] if c.get("context", {}).get("sample_id") == sid]
        if method == "hammar" and state == "COMPLETED":
            if (not own_calls or own_calls[-1]["status"] != "COMPLETED"
                    or own_calls[-1].get("context", {}).get("input_hash") != row["input_hash"]
                    or own_calls[-1].get("text") != native.get("raw_response")
                    or model_identity is None or own_calls[-1].get("model_identity_hash") != digest(model_identity)
                    or own_calls[-1].get("messages_hash") != digest(own_calls[-1].get("messages"))):
                state, parse = "TERMINAL_CALL_UNPROVEN", "NOT_MEASURED"
        if method == "eddc" and state == "COMPLETED":
            if (native != original_native[sid]["captured_result"] or native.get("capture_record_id") != sources[sid]["capture_record_id"]
                    or native.get("output_hash") != digest(native.get("pipeline_output"))):
                raise ValueError("EDDC capture/output hash mismatch")
        fields = native_fields(method, native) if state == "COMPLETED" else []
        if method in {"castro", "hammar"} and state == "COMPLETED" and not fields:
            parse = "NATIVE_REASON_UNMAPPABLE"
        evidence = evidence_catalog(frozen, native_context=None if method == "eddc" else contexts[sid])
        if method == "castro":
            # Author formatter does not expose file names/process identities or
            # connection ports. Never verify those from fields it did not render.
            evidence = [e for e in evidence if e["entity"] == "observation"]
        facts = score_texts(fields, evidence, row["decision_step"]) if parse == "VALID" else {"claims": [], "excluded": [], "extraction_coverage": "NOT_MEASURED"}
        scored.append({"source_panel_id": digest(pm), "evaluation_version": VERSION,
            "run_id": digest(manifest), "sample_id": sid, "episode_id": row["episode_id"], "method_id": method,
            "source": sources[sid], "input_hash": row["input_hash"], "context_hash": contexts[sid]["context_hash"],
            "output_origin": "reused_saved_native_output", "result_hash": (result or {}).get("result_hash"),
            "eligibility": q["state"], "eligibility_checks": q["checks"],
            "dependency_state": "MISSING_OR_UNKNOWN" if "setup" in str((result or {}).get("reason")) else "NOT_SEPARATELY_RECORDED",
            "generation_state": state, "historical_status": (result or {}).get("status"),
            "reason": (result or {}).get("reason", "missing_result" if not result else None),
            "parse_state": parse, "scoring_state": "SCORED" if parse == "VALID" else "NOT_MEASURED",
            "decision_object": "upstream_execution_eligibility" if method == "eddc" else "native_action_selection",
            "original_action": row["proposed_action"], "final_action": (result or {}).get("final_action"),
            "native_reason_fields": fields, "cost": (result or {}).get("cost"), **facts})
    root = new_directory(output, protected_inputs=[panel, run_root, source])
    write_jsonl(root / "records.jsonl", scored)
    write_jsonl(root / "claims.jsonl", ({"sample_id": r["sample_id"], "method_id": method, **claim} for r in scored for claim in r["claims"]))
    summary = report_table1(scored)
    from .minimum_cost import cost_report
    summary["generation_cost"] = cost_report(run_root, summary["assigned"], summary["applicable"], summary["completed"])
    summary.update(method=method, evaluation_version=VERSION, method_identity=manifest["identity"],
                   historical_generation_cost="NOT_MEASURED" if method == "eddc" else "see_all_attempt_ledger",
                   additional_generation_calls=0, retrospective=True, cross_episode_inference=False)
    write_json(root / "summary.json", summary)
    identities = {"run_manifest": manifest, "panel_manifest_sha256": file_hash(panel / "panel_manifest.json"),
                  "source_sha256": file_hash(source), "code": {p.name: file_hash(p) for p in Path(__file__).parent.glob("minimum_*.py")}}
    for name in ("config.json", "model_identity.json", "runtime_identity.json"):
        p = run_root / name
        identities[name] = {"sha256": file_hash(p), "value": json.loads(p.read_text(encoding="utf-8"))} if p.exists() else {"status": "NOT_MEASURED"}
    write_json(root / "identity.json", identities)
    write_json(root / "completion.json", {"status": "SCORING_ACCOUNTING_COMPLETE", "assigned": len(rows),
        "files": {p.name: file_hash(p) for p in root.iterdir() if p.is_file()}, "cross_method_comparison_established": False})
