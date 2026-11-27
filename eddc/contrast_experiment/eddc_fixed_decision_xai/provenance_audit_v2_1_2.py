"""Pure offline source audit; independent append-only output, no credential access."""
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import core, cli as legacy
from .provenance_v2_1_2 import HistoricalSources, build_records, readiness, digest
from .native_evidence import map_native, readiness as native_readiness
from .validation_v2_1_1 import save_report

AUDIT_RULE = "accepted-native-source-audit-v2.1.2"


def accepted_raw(trace, matches, successful_count):
    """No failed-retry selection and no repair of malformed JSON."""
    if len(matches) != 1: return None, "SOURCE_NOT_UNIQUE"
    if successful_count != 1: return None, "ACCEPTED_STAGE_NOT_UNIQUE"
    if trace.get("exception") or trace.get("parse_error") or trace.get("final_parse_error"):
        return None, "UNACCEPTED_ATTEMPT"
    try:
        raw = json.loads(trace.get("raw_output"))
    except (ValueError, TypeError): return None, "RAW_JSON_INVALID"
    if not isinstance(raw, dict): return None, "RAW_JSON_NOT_OBJECT"
    return raw, "UNIQUE_SUCCESSFUL_CAPTURED_TRACE"


def native_source_audit(records, sources):
    keys = {(r["episode"], r["step"], r["agent"]): r for r in records}
    index = defaultdict(list)
    path = sources.source / "llm_io.jsonl"
    file_hash = core.sha256_file(path)
    for n, row in core.iter_jsonl(path):
        key = (row.get("episode"), row.get("step"), row.get("agent"))
        if key in keys:
            index[(key, row.get("step_name"), row.get("attempt"), digest(row.get("raw_output")))].append((n,row))
    events, per_record = [], []
    for record in records:
        rid = record["record_id"]; nr, result = sources.results[rid]
        traces = result.get("trace") or []
        successful = Counter(t.get("step_name") for t in traces if not any(t.get(k) for k in ("parse_error","final_parse_error","exception")))
        accepted = {}
        for nt, trace in enumerate(traces):
            stage = trace.get("step_name")
            key = ((record["episode"],record["step"],record["agent"]),stage,trace.get("attempt"),digest(trace.get("raw_output")))
            matches = index.get(key, [])
            raw, status = accepted_raw(trace, matches, successful[stage])
            event = {"rule_version":AUDIT_RULE,"record_id":rid,"stage":stage,"schema_attempt":trace.get("attempt"),
                "raw_output_hash":digest(trace.get("raw_output")),"source_status":status,
                "captured_trace_source":sources.descriptor("frozen_f_results.jsonl",nr,result,"/trace/"+str(nt)),
                "source_match_count":len(matches)}
            if len(matches)==1:
                n,row=matches[0]
                event["llm_source"]={"file":path.relative_to(sources.root).as_posix(),"file_sha256":file_hash,
                    "line":n,"row_hash":digest(row),"pointer":"/raw_output"}
                event["normalized_outputs_agree"] = trace.get("normalized_output") == row.get("normalized_output")
                if not event["normalized_outputs_agree"]:raw=None;event["source_status"]="NORMALIZED_SOURCE_CONFLICT"
            if raw is not None: accepted[stage]=raw
            events.append(event)
        original = record["historical_native_raw"]
        # Additional raw output can only add verified references; no original
        # unresolved citation is discarded to make the hard gate pass.
        combined = copy.deepcopy(original)
        combined["source_verified_accepted_raw"] = accepted
        raw_map = map_native({**accepted,"_native_route":original.get("_native_route")},record["evidence_universe"],record["step"])
        old_map = map_native(original,record["evidence_universe"],record["step"])
        combined_map = map_native(combined,record["evidence_universe"],record["step"])
        per_record.append({"record_id":rid,"association":{k:record[k] for k in ("episode","step","agent")},
            "original_native_hash":digest(original),"evidence_universe_hash":digest(record["evidence_universe"]),
            "accepted_raw_hash":digest(accepted),"accepted_stage_count":len(accepted),
            "original_mapping_status":old_map["status"],"accepted_raw_mapping_status":raw_map["status"],
            "combined_mapping_status":combined_map["status"],
            "raw_unique_references_before_gate":raw_map.get("uniquely_resolved_before_hard_gate",[]),
            "combined_unique_references_before_gate":combined_map.get("uniquely_resolved_before_hard_gate",[]),
            "all_original_unresolved_references_retained":True,
            "can_recover_under_unchanged_gate":combined_map["status"]=="VALID" and old_map["status"]!="VALID"})
    return {"rule_version":AUDIT_RULE,"status":"ANALYZED","events":events,"records":per_record,
        "counts":dict(Counter(e["source_status"] for e in events)),
        "recoverable_records":sum(r["can_recover_under_unchanged_gate"] for r in per_record),
        "native_readiness":native_readiness(records),"input_text_used_as_citation":False,
        "failed_attempts_used":False,"API_called":False}


def calculate(root):
    gate=core.stage1_gate(root/legacy.DEFAULT_MANIFEST_DIR,root/legacy.DEFAULT_SOURCE_DIR,root)
    ids={str(r["record_id"]) for p in ("main","smoke") for r in gate["panels"][p]}
    sources=HistoricalSources(root,root/legacy.DEFAULT_SOURCE_DIR,ids)
    panels={p:build_records(gate,root/legacy.DEFAULT_SOURCE_DIR,m,sources) for p,m in (("main","formal"),("smoke","smoke"))}
    native=native_source_audit(panels["main"],sources)
    return panels,native,sources


def audit_provenance(root, destination):
    root,destination=Path(root).resolve(),Path(destination).resolve()
    if root not in destination.parents or root/"runs" == destination or root/"runs" in destination.parents:
        raise ValueError("PROVENANCE_AUDIT_REQUIRES_INDEPENDENT_OUTPUT_OUTSIDE_RUNS")
    report={"schema_version":"eddc-provenance-audit-v2.1.2","status":"FAIL","exit_code":2,
            "formal_allowed":False,"API_called":False,"SSH_called":False,"files_uploaded":False,"remote_process_started":False}
    panels=native=None
    try:
        panels,native,sources=calculate(root)
        panel_summary={p:{"decision_readiness":readiness(rows),
            "recovered_actions":sum(r["historical_decision_view"]["certificate"]["action_recovered"] for r in rows)} for p,rows in panels.items()}
        report.update(panel_summary=panel_summary,native_readiness=native["native_readiness"],
                      native_source_counts=native["counts"],source_files=sources.hashes,
                      native_recoverable_records=native["recoverable_records"])
        if native["recoverable_records"]:
            # Never silently promote an unimplemented native adapter change.
            report["reason"]="SOURCE_PROVEN_NATIVE_REPAIR_REQUIRED"
        elif all(readiness(rows)["status"]=="READY" for rows in panels.values()):
            report.update(status="ANALYZED",exit_code=0,source_provenance_complete=True)
        else: report["reason"]="UNRESOLVED_DECISION_PROVENANCE"
    except (OSError,ValueError,KeyError,TypeError) as exc:
        report.update(reason="SOURCE_INPUT_ERROR",exception_type=type(exc).__name__)
    except Exception as exc:
        report.update(reason="INTERNAL_ERROR",exit_code=3,exception_type=type(exc).__name__)
    saved=save_report(destination,report)
    output=Path(saved["report_directory"])
    if panels:
        for name,records in panels.items():
            core.write_jsonl(output/(name+"_decision_semantic_views.jsonl"),[r["historical_decision_view"] for r in records])
    if native:
        core.write_json(output/"native_source_audit.json",native)
    return saved
