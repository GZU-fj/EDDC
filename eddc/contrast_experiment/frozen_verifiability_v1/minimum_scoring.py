# Paper release, 2026-11-26: English presentation or artifact portability update.
"""P4 native-fact protocol v2. Deterministic, conservative and source bounded."""
from collections import Counter
import json
import re

from .contracts import digest
from .scoring import measure, pointer

VERSION = "native-facts-v2.1"
# No recursive scraping of reports, configuration, action semantics or diagnostics.
EDDC_FIELDS = (
    "/kill_chain_context/evidence", "/kill_chain_context/evidence_summary",
    "/kill_chain_context/raw_evidence_summary", "/kill_chain_context/kill_chain/evidence",
    "/impact_analysis/reasoning", "/original_action_audit/rationale",
    "/original_action_audit/decision_basis", "/original_action_audit/safety_concerns",
    "/generated_strategy/rationale", "/generated_strategy/reason",
    "/generated_strategy_audit/rationale", "/generated_strategy_audit/decision_basis",
)


def native_fields(method, native):
    fields = []
    def add(path, value, step=None):
        if isinstance(value, str):
            fields.append({"path": path, "text": value, "step": step})
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, str):
                    add(f"{path}/{i}", item, step)
    if method == "eddc":
        output = native.get("pipeline_output", {})
        for path in EDDC_FIELDS:
            try:
                add("/pipeline_output" + path, pointer(output, path))
            except (KeyError, TypeError, IndexError):
                pass
        for key in ("current_local_events", "historical_local_events"):
            for i, event in enumerate(output.get("kill_chain_context", {}).get(key, [])):
                if isinstance(event, dict):
                    add(f"/pipeline_output/kill_chain_context/{key}/{i}/evidence_text",
                        event.get("evidence_text"), event.get("step_idx"))
    elif method in {"hammar", "castro"}:
        parsed = native.get("parsed")
        if not isinstance(parsed, dict):
            # Native JSON only, never parse a prompt or a tool-generated rationale.
            decoder = json.JSONDecoder()
            candidates = []
            for match in re.finditer(r"\{", native.get("raw_response", "")):
                try:
                    value, _ = decoder.raw_decode(native["raw_response"][match.start():])
                    if isinstance(value, dict) and isinstance(value.get("reason", value.get("Explanation")), str):
                        candidates.append(value)
                except ValueError:
                    pass
            parsed = candidates[-1] if candidates else {}
        add("/parsed/reason", parsed.get("reason", parsed.get("Explanation")))
    else:
        raise ValueError("table 1 accepts eddc/castro/hammar only")
    return fields


def atoms(text):
    """Return recognized spans; unparsed declarative residues are retained as U."""
    specs = [
        (r"\b([\w.-]+)\s+(has|contains|does not have)\s+(?:an?\s+)?unsigned file\b", "file.signed", lambda m: False),
        (r"\b([\w.-]+)\s+(has|contains|does not have)\s+(?:a\s+)?process\s+([\w.-]+)", "process.name", lambda m: m[3].rstrip('.')),
        (r"\b([\w.-]+)\s+(has|contains|does not have)\s+(?:a\s+)?file\s+([\w.-]+)", "file.name", lambda m: m[3].rstrip('.')),
        (r"Connection fact observed on host ([\w.-]+): process=([^,;]+), remote_address=([^,; ]+), remote_port=(\d+)",
         "connection", lambda m: [m[2], m[3], int(m[4])]),
    ]
    found = []
    for regex, pred, value in specs:
        for m in re.finditer(regex, text, re.I):
            found.append({"span": [m.start(), m.end()], "entity": m[1], "predicate": pred,
                          "value": value(m), "polarity": not (pred != "connection" and m[2].casefold() == "does not have")})
    # Explicit scalar observations have closed values; partial collections do not.
    for m in re.finditer(r"\b(?:observation\.)?(success|phase)\s*(?:=|is)\s*[\"']?([\w.-]+)", text, re.I):
        found.append({"span": [m.start(), m.end()], "entity": "observation", "predicate": m[1].lower(),
                      "value": m[2].rstrip('.'), "polarity": True})
    return sorted(found, key=lambda x: x["span"])


def evidence_catalog(frozen, *, native_context=None):
    """EDDC: captured current raw + own saved history; others: actual supplied context.

    Never use generated output, global_context, another agent's history, tensors,
    or a later record as evidence. Derived events only attest primitive facts.
    """
    step = frozen["step_idx"]
    obs = frozen.get("observation", {}) if native_context is None else native_context["observation"]
    result = []
    def add(entity, pred, value, path, time=step, layer="raw_observation", closed=False):
        result.append({"entity": entity, "predicate": pred, "value": value, "step": time,
                       "path": path, "layer": layer, "closed": closed, "value_hash": digest(value)})
    for key in ("success", "phase"):
        if key in obs and type(obs[key]) in (str, int, float, bool):
            add("observation", key, str(obs[key]), f"/observation/{key}", closed=True)
    for host, item in obs.items():
        if not isinstance(item, dict) or host in {"action", "global_context"}:
            continue
        # Only native host-shaped observations; no arbitrary nested dictionaries.
        if not any(k in item for k in ("Processes", "Files", "System info")):
            continue
        for collection, mapping in (("Processes", {"process_name": "process.name", "name": "process.name"}),
                                    ("Files", {"File Name": "file.name", "name": "file.name", "signed": "file.signed"})):
            for i, entry in enumerate(item.get(collection, [])):
                if not isinstance(entry, dict):
                    continue
                for key, pred in mapping.items():
                    if key in entry:
                        add(host, pred, entry[key], f"/observation/{host}/{collection}/{i}/{key}")
                if collection == "Processes":
                    process = entry.get("process_name", entry.get("name", f"process_{i}"))
                    for j, conn in enumerate(entry.get("Connections", [])):
                        if isinstance(conn, dict) and "remote_address" in conn and "remote_port" in conn:
                            add(host, "connection", [process, conn["remote_address"], conn["remote_port"]],
                                f"/observation/{host}/Processes/{i}/Connections/{j}")
    if native_context is None:
        history = frozen.get("pipeline_state", {}).get("local_evidence_history", {}).get(frozen["agent_name"], {})
        for when, events in history.items():
            if not str(when).isdigit() or not 0 <= int(when) < step or not isinstance(events, list):
                continue
            for i, event in enumerate(events):
                if not isinstance(event, dict) or event.get("step_idx", int(when)) != int(when):
                    continue
                for atom in atoms(event.get("evidence_text", "")):
                    if atom["polarity"]:
                        add(atom["entity"], atom["predicate"], atom["value"],
                            f"/pipeline_state/local_evidence_history/{frozen['agent_name']}/{when}/{i}/evidence_text",
                            int(when), "derived_input")
    return result


def verify(atom, step, evidence):
    candidates = [e for e in evidence if e["entity"] == atom["entity"] and e["predicate"] == atom["predicate"] and e["step"] == step]
    equal = [e for e in candidates if type(e["value"]) is type(atom["value"]) and e["value"] == atom["value"]]
    if equal:
        best = sorted(equal, key=lambda e: e["layer"] != "raw_observation")[0]
        return ("M" if atom["polarity"] else "C"), "explicit_value", [best]
    closed = [e for e in candidates if e["closed"]]
    if closed:
        return ("C" if atom["polarity"] else "M"), "closed_scalar_conflict", [closed[0]]
    return "U", "partial_missing_or_time_unresolved", []


def statement_parts(text):
    """Classify local speech acts without evidence; yield original spans/reasons.

    Atom spans protect names and connection tuples from connective matching only.
    Conditions keep their sentence scope; this is deliberately not a general NLP
    parser. Unsupported assertive wording stays a fact candidate, never a drop.
    """
    def trimmed(start, end):
        while start < end and text[start] in " \t\r\n,，.:：;；。!?！？":
            start += 1
        while end > start and text[end-1] in " \t\r\n,，.:：;；。!?！？":
            end -= 1
        return start, end

    def split(start, end, pattern, protect_atoms=True):
        local = text[start:end]
        protected = [a["span"] for a in atoms(local)] if protect_atoms else []
        cursor = start
        for m in re.finditer(pattern, local, re.I):
            if any(a < m.end() and m.start() < b for a, b in protected):
                continue
            yield trimmed(cursor, start + m.start())
            cursor = start + m.end()
        yield trimmed(cursor, end)

    def conditional(local):
        # Mask only recognized fact syntax, so a process named "if" is data.
        masked = list(local)
        for atom in atoms(local):
            a, b = atom["span"]
            masked[a:b] = " " * (b-a)
        for m in re.finditer(r"\b(?:input\s+)?field\s+[\w.-]+|\u8f93\u5165\u5b57\u6bb5\s*[\w.-]+", local, re.I):
            masked[m.start():m.end()] = " " * (m.end()-m.start())
        return re.search(
            r"(?:^|\s|[,\uff0c])(?:if|unless|assuming|suppose|supposing|provided that)\b"
            r"|^(?:\u5982\u679c|\u82e5|\u5047\u8bbe)|[,\uff0c]\s*(?:\u5982\u679c|\u82e5|\u5047\u8bbe)|(?:\u5982\u679c|\u5047\u8bbe)",
            "".join(masked), re.I)

    def modal(local):
        if any(a["span"][0] == 0 for a in atoms(local)):
            return False  # A host named "may" is not a modal operator.
        return re.match(
            r"^(?:(?:it|this|that|the action|this action|action|[\w.-]+)\s+)?"
            r"(?:may|might|could|should|would|must)\s+"
            r"|^(?:possibly|perhaps|hypothetically)\b"
            r"|^it is (?:possible|likely|hypothetical) that\b"
            r"|^(?:\u53ef\u80fd|\u4e5f\u8bb8|\u5047\u5b9a)|^(?:\u5b83|\u8be5\u64cd\u4f5c|\u8be5\u4e3b\u673a)\u53ef\u80fd", local, re.I)

    def reason(local):
        if any(a["span"][0] == 0 for a in atoms(local)):
            return None
        if re.fullmatch(
            r"(?:(?:i|we)\s+)?(?:(?:do\s+not|don't)\s+)?(?:approve|reject|defer)"
            r"(?:\s+(?:(?:the|this|that|proposed)\s+)?(?:action|operation|request))?"
            r"|(?:\u5efa\u8bae|\u4e0d\u4e88|\u4e0d)?(?:\u6279\u51c6|\u62d2\u7edd|\u6682\u7f13)(?:(?:\u8be5|\u6b64|\u8fd9\u4e2a)?(?:\u64cd\u4f5c|\u52a8\u4f5c))?",
            local, re.I):
            return "decision_statement"
        if re.match(r"^(?:recommend|we recommend|i recommend)\s+|^\u5efa\u8bae", local, re.I):
            return "decision_statement"
        if re.fullmatch(
            r"(?:(?:it|this|that|the action|this action|the operation)\s+(?:is\s+)?)?"
            r"(?:not\s+)?(?:reversible|irreversible|low impact|safe|unsafe|acceptable|"
            r"low risk|high risk|insufficient|not sufficient)"
            r"|(?:\u5b83|\u8be5\u64cd\u4f5c|\u6b64\u64cd\u4f5c)?(?:\u662f|\u5177\u6709)?(?:\u4e0d)?(?:\u53ef\u9006|\u4f4e\u5f71\u54cd|\u5b89\u5168|\u4f4e\u98ce\u9669|\u9ad8\u98ce\u9669)",
            local, re.I):
            return "normative_judgment"
        if re.fullmatch(
            r"(?:there are\s+)?no (?:hard blockers|invalid routes)"
            r"|(?:not\s+)?grounded network control"
            r"|(?:\u6ca1\u6709|\u65e0)(?:\u786c\u963b\u788d|\u786c\u6027\u963b\u788d|\u65e0\u6548\u8def\u7531)"
            r"|[\w.-]+(?:\s+[\w.-]+){0,3}\s+(?:proves|implies|suggests|indicates)\s+"
            r"(?:total control|grounded network control)"
            r"|(?:\u63a8\u65ad|\u7ed3\u8bba\u4e3a)[:\uff1a]?\s*(?:\u7f51\u7edc\u5df2\u53d7\u63a7|\u5b8c\u5168\u63a7\u5236)", local, re.I):
            return "control_conclusion"
        return None

    # A period is a boundary only at whitespace/end, never inside IPs, decimals
    # or dotted entity names. Semicolons and sentence punctuation close scopes.
    for start, end in split(0, len(text), r"[;\uff1b\u3002!?\uff01\uff1f\n]+|\.(?=\s|$)", protect_atoms=False):
        if start == end:
            continue
        if conditional(text[start:end]):
            yield start, end, "conditional_statement"
            continue
        # Causal links separate a decision/conclusion from an asserted premise.
        for a, b in split(start, end, r"\b(?:because|therefore|hence|so)\b|\u56e0\u4e3a|\u56e0\u6b64|\u6240\u4ee5"):
            if a == b:
                continue
            if modal(text[a:b]):
                yield a, b, "modal_statement"
                continue
            if reason(text[a:b]) == "decision_statement":
                yield a, b, "decision_statement"
                continue
            if re.match(r"^(?:it is not true that|it is false that|not true that)\b|^(?:\u5e76\u975e|\u5e76\u4e0d\u662f)", text[a:b], re.I):
                # This is a factual negation with unsupported scope, not a
                # normative exclusion. Keep the whole assertion as U.
                yield a, b, None
                continue
            for c, d in split(a, b, r"\b(?:and|but|however)\b|[,\uff0c]|\u800c\u4e14|\u4f46\u662f"):
                if c != d:
                    local = text[c:d]
                    yield c, d, "modal_statement" if modal(local) else reason(local)


def score_texts(fields, evidence, decision_step):
    claims, excluded, seen = [], [], {}
    def insert(claim):
        key = digest([claim["entity"], claim["predicate"], claim["value"], claim["polarity"], claim["step"]])
        if key in seen:
            seen[key]["occurrences"].append(claim["occurrences"][0])
        else:
            claim["claim_id"] = key
            seen[key] = claim
            claims.append(claim)
    for field in fields:
        text = field["text"]
        step = field.get("step") if field.get("step") is not None else decision_step
        for start, end, reason in statement_parts(text):
            local = text[start:end]
            occurrence = {"path": field["path"], "span": [start, end], "text": local}
            if reason:
                excluded.append({**occurrence, "type": "NORM_OR_INFERENCE", "reason": reason})
                continue
            recognized = atoms(local)
            # Only a whole local assertion licenses verification. An unmatched
            # wrapper (e.g. "it is not true that ...") must not lose its negation
            # or promote a quoted/embedded fact to an affirmative assertion.
            if len(recognized) == 1 and recognized[0]["span"] == [0, len(local)]:
                atom = {**recognized[0], "span": [start, end]}
                label, rule, refs = verify(atom, step, evidence)
                insert({**atom, "step": step, "type": "FACT", "label": label, "rule": rule,
                        "evidence": refs, "layer": refs[0]["layer"] if refs else None,
                        "occurrences": [occurrence]})
            elif re.search(r"[\w\u4e00-\u9fff]", local):
                insert({"entity": None, "predicate": "unparsed", "value": local.casefold(),
                        "polarity": None, "step": step, "type": "FACT_UNPARSED", "label": "U",
                        "rule": "grammar_not_covered", "evidence": [], "layer": None, "occurrences": [occurrence]})
    return {"claims": claims, "excluded": excluded, "extraction_coverage": "LIMITED_GRAMMAR_NOT_FULL_TEXT_QUALITY"}


def table1(rows):
    assigned = len(rows)
    applicable = [r for r in rows if r["eligibility"] == "APPLICABLE"]
    complete = [r for r in applicable if r["generation_state"] == "COMPLETED" and r["parse_state"] == "VALID"]
    counts = Counter(c["label"] for r in complete for c in r["claims"])
    m, c, u = (counts[x] for x in "MCU")
    result = {"assigned": assigned, "applicable": len(applicable), "completed": len(complete),
              "eligibility_states": dict(Counter(r["eligibility"] for r in rows)),
              "generation_states": dict(Counter(r["generation_state"] for r in rows)),
              "M": m, "C": c, "U": u,
              "metrics": {"EligibilityCoverage": measure(len(applicable), assigned),
                  "Completion": measure(len(complete), len(applicable)),
                  "FactOutputCoverage": measure(sum(bool(r["claims"]) for r in complete), len(applicable)),
                  "VerificationCoverage": measure(m+c, m+c+u, "facts"),
                  "SupportedRate": measure(m, m+c, "facts"),
                  "ContradictionRate": measure(c, m+c, "facts")},
              "source_layers": {layer: dict(Counter(cl["label"] for r in complete for cl in r["claims"]
                    if cl["layer"] == layer)) for layer in ("raw_observation", "derived_input")},
              "native_references": {"status": "NOT_MEASURED", "reason": "no_shared_native_citation_contract"}}
    return result


def report_table1(rows):
    result = table1(rows)
    episodes = {e: table1([r for r in rows if r["episode_id"] == e]) for e in sorted({r["episode_id"] for r in rows})}
    result["episodes"] = episodes
    result["macro_episode"] = {}
    for name in result["metrics"]:
        valid = [x["metrics"][name]["value"] for x in episodes.values() if x["metrics"][name]["status"] == "VALID"]
        result["macro_episode"][name] = {**measure(sum(valid), len(valid), "episodes"),
            "invalid_episodes": [e for e, x in episodes.items() if x["metrics"][name]["status"] != "VALID"]}
    return result


def compare_native(groups):
    if len({frozenset(r["sample_id"] for r in rows) for rows in groups.values()}) != 1:
        raise ValueError("assigned source sets differ")
    out = {}
    for baseline in ("castro", "hammar"):
        if baseline not in groups or "eddc" not in groups:
            continue
        maps = [{r["sample_id"]: r for r in groups[k]} for k in ("eddc", baseline)]
        common = sorted(sid for sid in maps[0] if all(m[sid]["eligibility"] == "APPLICABLE" for m in maps))
        completed = [sid for sid in common if all(m[sid]["generation_state"] == "COMPLETED" and m[sid]["parse_state"] == "VALID" for m in maps)]
        scorable = [sid for sid in completed if all(any(c["label"] in {"M", "C"} for c in m[sid]["claims"]) for m in maps)]
        summaries = [table1([m[sid] for sid in completed]) for m in maps]
        diffs = {}
        for metric in ("SupportedRate", "VerificationCoverage"):
            a, b = [s["metrics"][metric] for s in summaries]
            diffs[metric] = {"status": "VALID" if a["status"] == b["status"] == "VALID" else "N/A",
                "value": 100*(a["value"]-b["value"]) if a["value"] is not None and b["value"] is not None else None,
                "unit": "percentage_points", "operands": [a, b]}
        out[baseline] = {"common_applicable_ids": common, "common_completed_ids": completed,
                         "common_verifiable_ids": scorable, "conditional_descriptive_difference": diffs}
    return out
