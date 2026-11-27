"""Conservative, same-record native citation audit. No model inference."""
import copy
import re
from collections import Counter, defaultdict

MAPPING_VERSION = "native-evidence-exact-reference-v2"
STAGES = ("kill_chain_context", "impact_analysis", "original_action_audit",
          "generated_strategy", "generated_strategy_audit")


def native_raw(payload):
    # Do not mistake action semantics policy prose or generator inputs for LLM evidence.
    report = payload.get("explanation_report") or {}
    security = payload.get("security_report") or {}
    stages = {k: copy.deepcopy(payload.get(k) or security.get(k) or report.get(k)) for k in STAGES}
    diagnostics = report.get("llm_diagnostics") or security.get("llm_diagnostics") or {}
    has_calls = any(v.get("attempts") for v in diagnostics.values() if isinstance(v, dict))
    deterministic = (payload.get("audit_executed") is False and not has_calls
                     and report.get("selection_reason") == "low_risk_auto_approve")
    stages["_native_route"] = "deterministic" if deterministic else ("llm_audited" if payload.get("audit_executed") or has_calls else "unknown")
    return stages


def map_native(raw, universe, step):
    from .core import canonical_hash
    result = {"adapter_version": MAPPING_VERSION, "method": "eddc_native", "status": "EMPTY_EVIDENCE",
              "reason": "no_traceable_reference", "evidence_unit_ids": [], "invalid_reference_ids": [],
              "proposition_ids": [], "future_reference_ids": [], "claim_counts": {}, "raw_preserved": copy.deepcopy(raw)}
    if raw.get("_native_route") == "deterministic":
        result.update(status="N/A", reason="deterministic_auto_approve_has_no_native_llm_explanation")
        return result
    mapped, unresolved, props = set(), [], set()
    reference_audit = []
    # Universe is supplied from one joined record; reject mixed record universes.
    if len({u.get("record_id") for u in universe}) > 1:
        result.update(status="UNMAPPABLE", reason="mixed_record_universe")
        return result
    valid = [u for u in universe if (u.get("time_or_window") or {}).get("step") == step]

    def resolve(ref, text=False, path=""):
        matches = []
        for unit in valid:
            entity = str(unit.get("entity") or "")
            if text:
                ok = bool(entity and re.search(r"(?<![\w-])" + re.escape(entity) + r"(?![\w-])", ref))
            else:
                uid = ref.get("unit_id") or ref.get("evidence_unit_id")
                host = ref.get("hostname") or ref.get("host") or ref.get("entity")
                ok = bool((uid and uid == unit["unit_id"]) or (host and host == entity))
                for key in ("record_id", "episode", "agent"):
                    if key in ref and ref[key] != unit.get(key): ok = False
                if "step" in ref and ref["step"] != step: ok = False
                source = ref.get("source")
                values = unit.get("value_or_polarity") or []
                if source and source not in [v.get("source") for v in values]: ok = False
                event_hash = ref.get("event_hash") or ref.get("signal_hash")
                closure = unit.get("source_closure") or {}
                hashes = [x["hash"] for x in closure.get("history_event_hashes", [])] + closure.get("graph_signal_hashes", [])
                if event_hash and event_hash not in hashes: ok = False
            if ok: matches.append(unit["unit_id"])
        matches.sort()
        reference_audit.append({"source_pointer": path, "reference": copy.deepcopy(ref), "candidate_unit_ids": matches,
                                "unique_match": len(matches) == 1, "rule_version": MAPPING_VERSION})
        if len(matches) == 1: mapped.add(matches[0])
        else: unresolved.append(ref)

    def walk(value, key="", path=""):
        if isinstance(value, dict):
            if any(k in value for k in ("unit_id", "evidence_unit_id", "hostname", "host", "entity")):
                resolve(value, path=path)
            for k in sorted(value):
                if k not in {"_native_route", "action", "action_type", "recommended_action"}: walk(value[k], k, path + "/" + k)
        elif isinstance(value, list):
            for i, v in enumerate(value): walk(v, key, path + "/" + str(i))
        elif isinstance(value, str) and value.strip():
            if key in {"evidence_unit_ids", "evidence_id", "evidence_unit_id"}: resolve({"unit_id": value}, path=path)
            elif key in {"affected_hosts", "hostname", "host", "entity"}: resolve({"host": value}, path=path)
            elif key in {"evidence", "rationale", "reasoning", "reason", "decision_basis", "explanation_text"}:
                props.add(canonical_hash(" ".join(value.lower().split())))
                # Exact entity mention is a citation to its entire host closure, never to an invented event.
                resolve(value, text=True, path=path)
    walk(raw)
    result.update(evidence_unit_ids=sorted(mapped), invalid_reference_ids=unresolved, proposition_ids=sorted(props))
    result.update(reference_diagnostics_version="native-reference-diagnostics-v2.1", reference_audit=reference_audit,
                  uniquely_resolved_before_hard_gate=sorted(mapped))
    if unresolved:
        result.update(status="UNMAPPABLE", reason="ambiguous_or_insufficient_reference", evidence_unit_ids=[])
    elif mapped:
        result.update(status="VALID", reason="unique_exact_reference_to_same_record_host_closure")
    return result


def readiness(records):
    from .core import canonical_hash
    rows, episodes = [], defaultdict(Counter)
    for record in records:
        raw = record["historical_native_raw"]
        mapped = map_native(raw, record["evidence_universe"], record["step"])
        route = raw.get("_native_route", "unknown")
        group = "mapped" if mapped["status"] == "VALID" else ("empty" if mapped["status"] == "EMPTY_EVIDENCE" else "unmappable")
        if route == "deterministic": group = "deterministic"
        episodes[record["episode"]][group] += 1
        episodes[record["episode"]]["total"] += 1
        if route == "llm_audited": episodes[record["episode"]]["llm_audited"] += 1
        rows.append({k: record[k] for k in ("record_id", "episode", "step", "agent")})
        rows[-1].update(route=route, status=mapped["status"], reason=mapped["reason"],
                        evidence_unit_ids=mapped["evidence_unit_ids"], original_explanation_hash=canonical_hash(raw),
                        original_pipeline_output_hash=record.get("historical_pipeline_output_hash"),
                        evidence_universe_hash=canonical_hash(record["evidence_universe"]))
    blocked = [ep for ep in range(5) if not any(r["episode"] == ep and r["route"] == "llm_audited" and r["status"] == "VALID" for r in rows)]
    counts = Counter()
    for values in episodes.values(): counts.update(values)
    for key in ("total", "deterministic", "llm_audited", "mapped", "empty", "unmappable"):
        counts.setdefault(key, 0)
        for values in episodes.values(): values.setdefault(key, 0)
    return {"mapping_rule_version": MAPPING_VERSION, "status": "EVIDENCE_PROTOCOL_BLOCKED" if blocked else "READY",
            "counts": dict(counts), "by_episode": {str(k): dict(v) for k,v in sorted(episodes.items())},
            "blocked_episodes": blocked, "records": rows, "API_called": False}
