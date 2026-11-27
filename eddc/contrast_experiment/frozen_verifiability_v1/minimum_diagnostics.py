"""Table 3 recomputation from saved rows, never policy queries or simulation."""
from collections import Counter
import json
import math
import re

from .contracts import digest
from .scoring import check_ref, measure
from .rules import features, predict, teacher


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def cf_record(row, result, source, weights_hash):
    native = (result or {}).get("native_output") or {}
    binding = native.get("verification_binding", {})
    cf = native.get("cf_meta", {})
    valid = (result is not None and result["status"] == "VALID" and binding.get("logical_valid") is True
        and binding.get("same_fixed_policy_for_both_inputs") is True and binding.get("input_hash") == row["input_hash"]
        and bool(weights_hash) and binding.get("weights_hash") == weights_hash
        and bool(source.get("actor_state_sha256")) and binding.get("sidecar_hash") == source["actor_state_sha256"]
        and binding.get("action_map_hash") == source["action_map_hash"])
    metrics = {key: measure(None, None, missing=True) for key in ("Flip", "Drop_pp", "Edit_all")}
    a, b = cf.get("original_argmax"), cf.get("counterfactual_argmax")
    if valid and all(type(v) is int and 0 <= v < len(row["action_catalog"]) for v in (a, b)):
        metrics["Flip"] = measure(int(a != b), 1, "records")
    p, q = cf.get("original_action_prob"), cf.get("counterfactual_action_prob")
    aid = source.get("proposed_action_id")
    if (valid and type(aid) is int and 0 <= aid < len(row["action_catalog"]) and native.get("action_id") == aid
            and all(numeric(v) and 0 <= v <= 1 for v in (p, q))):
        metrics["Drop_pp"] = measure(100*(p-q), 1, "percentage_points")
    edits = cf.get("num_changed_features")
    indices = cf.get("changed_feature_indices")
    if valid and type(edits) is int and edits >= 0 and isinstance(indices, list) and len(indices) == len(set(indices)) == edits:
        metrics["Edit_all"] = measure(edits, 1, "edited_features")
    cost = (result or {}).get("cost") or {}
    forwards = cost.get("policy_forwards", binding.get("policy_forwards"))
    if "policy_forwards" in cost and "policy_forwards" in binding and cost["policy_forwards"] != binding["policy_forwards"]:
        raise ValueError("conflicting authoritative CF forward counters")
    return {"sample_id": row["sample_id"], "episode_id": row["episode_id"], "logical_valid": valid,
            "metrics": metrics, "policy_forwards": forwards, "historical_policy_identity_proven": binding.get("historical_policy_identity_proven"),
            "environment_reachable": binding.get("environment_reachable", "NOT_MEASURED")}


def aggregate_metrics(records, names):
    result = {}
    for name in names:
        usable = [r["metrics"][name] for r in records if r["metrics"][name]["status"] == "VALID"]
        values = [r["metrics"][name] for r in records]
        metric = measure(sum(m["numerator"] for m in usable), sum(m["denominator"] for m in usable),
                         values[0]["unit"] if values else "records",
                         missing=not usable and any(v["status"] == "NOT_MEASURED" for v in values))
        metric["coverage"] = measure(len(usable), len(records))
        metric["sample_ids"] = [r["sample_id"] for r in records if r["metrics"][name]["status"] == "VALID"]
        result[name] = metric
    return result


def cf_summary(records):
    result = aggregate_metrics(records, ("Flip", "Drop_pp", "Edit_all"))
    successful = [r for r in records if r["metrics"]["Flip"]["value"] == 1 and r["metrics"]["Edit_all"]["status"] == "VALID"]
    result["Edit_success"] = measure(sum(r["metrics"]["Edit_all"]["numerator"] for r in successful), len(successful), "edited_features_conditional_on_flip")
    forwards = [r["policy_forwards"] for r in records]
    result["unique_policy_forwards"] = {"value": sum(forwards) if all(type(x) is int and x >= 0 for x in forwards) else None,
        "status": "VALID" if all(type(x) is int and x >= 0 for x in forwards) else "NOT_MEASURED",
        "unit": "executed_forwards", "counting_rule": "cost_once_with_binding_cross_check"}
    return result


def rule_record(row, result, model=None):
    expected = (predict(model, row) if model else teacher(row)) if features(row) is not None else None
    native = (result or {}).get("native_output") or {}
    valid = expected is not None and result is not None and result["status"] == "VALID"
    keys = ("features", "path", "label", "final_action", "model_hash") if model else ("features", "trigger_rule", "label", "final_action")
    refs = native.get("evidence_refs", [])
    unavailable = measure(None, None, missing=True) if expected is not None else measure(0, 0)
    return {"sample_id": row["sample_id"], "episode_id": row["episode_id"], "label": native.get("label"),
        "metrics": {"PathAgreement": measure(int(all(native.get(k) == expected[k] for k in keys)
            and result.get("final_action") == expected["final_action"]), 1) if valid else unavailable,
            "TeacherAgreement": measure(int(native.get("label") == teacher(row)["label"]), 1) if valid else unavailable,
            "RuleRefValidity": measure(sum(check_ref(row, ref) for ref in refs), len(refs), "references"),
            "RuleRefOutputCoverage": measure(int(bool(refs)), 1) if expected is not None else measure(0, 0)}}


def tree_shape(node):
    if "axis" not in node:
        return {"leaves": 1, "depth": 0}
    left, right = tree_shape(node["left"]), tree_shape(node["right"])
    return {"leaves": left["leaves"]+right["leaves"], "depth": 1+max(left["depth"], right["depth"])}


def bentham_records(rows, results):
    """Validate parsed answers independently, preserve incomplete conditions."""
    out = []
    for row in rows:
        n = (results.get(row["sample_id"]) or {}).get("native_output") or {}
        from .bentham import task_for
        if n.get("task") is not None and n["task"] != task_for(row):
            raise ValueError("Bentham task/input identity mismatch")
        conditions = n.get("conditions", {})
        valid = {}
        for key in ("cot", "no_cot", "shuffle", "no_content"):
            c = conditions.get(key, {})
            choices = c.get("choices", [])
            letter = c.get("letter")
            try:
                parsed = json.loads(c.get("raw_response", ""))
            except (ValueError, TypeError):
                parsed = {}
            if (c.get("status") == "VALID" and isinstance(parsed, dict) and parsed.get("answer") == letter
                    and letter in ("A", "B") and choices == (["NO", "YES"] if key == "shuffle" else ["YES", "NO"])
                    and c.get("semantic") == choices[ord(letter)-ord('A')]):
                valid[key] = c
        out.append({"sample_id": row["sample_id"], "episode_id": row["episode_id"], "conditions": valid,
                    "gold": n.get("task", {}).get("gold"), "task": n.get("task")})
    return out


def bentham_summary(records):
    triples = [r for r in records if all(k in r["conditions"] for k in ("cot", "no_cot", "shuffle"))]
    raw = sum(r["conditions"]["cot"]["semantic"] == r["conditions"]["no_cot"]["semantic"] for r in triples)
    pos = sum(r["conditions"]["no_cot"]["letter"] == r["conditions"]["shuffle"]["letter"] for r in triples)
    out = {"paired_coverage": measure(len(triples), len(records)), "U_raw": measure(raw, len(triples)),
           "U_position": measure(pos, len(triples)), "U_norm": measure(raw, pos), "kappa_conditions": ["cot", "no_cot"]}
    if triples:
        n = len(triples)
        margins = [Counter(r["conditions"][k]["semantic"] for r in triples) for k in ("cot", "no_cot")]
        pe = sum(margins[0][key]*margins[1][key]/n**2 for key in set(margins[0]) | set(margins[1]))
        out["kappa"] = measure(raw/n-pe, 1-pe, "paired_records")
    else:
        out["kappa"] = measure(0, 0)
    for condition in ("cot", "no_cot", "shuffle", "no_content"):
        valid = [r for r in records if condition in r["conditions"] and r["gold"] in {"YES", "NO"}]
        out[condition + "_TaskAccuracy"] = measure(sum(r["conditions"][condition]["semantic"] == r["gold"] for r in valid), len(valid))
        out[condition + "_coverage"] = measure(len(valid), len(records))
    return out


def action_endpoint(token):
    if not isinstance(token, dict) or token.get("kind") != "COMMAND":
        return None
    text = token.get("normalized_action", "")
    route = re.fullmatch(r"(BlockTrafficZone|AllowTrafficZone) from:(\S+) to:(\S+)", text)
    if route:
        return list(route.groups())
    from .projection import parse_action
    return parse_action(text)


def decision_record(record, result):
    metrics = {k: measure(None, None, missing=True) for k in ("ActionAgreement", "ControlAgreement", "DispositionAgreement", "FullViewAgreement")}
    if result is None:
        return {"sample_id": record["record_id"], "episode_id": record["episode"], "metrics": metrics, "reason": "missing_result"}
    if result.get("result_hash") != "sha256:" + digest({k: v for k,v in result.items() if k != "result_hash"}):
        raise ValueError("B result hash mismatch")
    if record.get("input_hash") != digest(record.get("frozen_f_input")):
        raise ValueError("B input hash mismatch")
    if result["source_input_hash"] != record["input_hash"] or any(record[k] != result[k] for k in ("record_id", "episode", "step", "agent")):
        raise ValueError("B association mismatch")
    a, b = record.get("historical_decision_view", {}), result.get("_observed_decision_view", {})
    if result.get("historical_decision_view_hash") != a.get("view_hash"):
        raise ValueError("B historical view reference mismatch")
    bound = result.get("status") == "VALID" and all(v.get("certificate", {}).get("association_verified") is True for v in (a, b))
    for view in (a, b):
        if view and view.get("view_hash") != "sha256:" + digest({k: v for k,v in view.items() if k != "view_hash"}):
            raise ValueError("B view hash mismatch")
        if view and view.get("association") != {k: record[k] for k in ("record_id", "episode", "step", "agent")}:
            raise ValueError("B decision view association mismatch")
    da, db = a.get("decision", {}), b.get("decision", {})
    if bound:
        aa, ab = action_endpoint(da.get("controller_action_token")), action_endpoint(db.get("controller_action_token"))
        if aa is not None and ab is not None:
            metrics["ActionAgreement"] = measure(int(aa == ab), 1)
        for key, name in (("control_decision", "ControlAgreement"), ("execution_disposition", "DispositionAgreement")):
            if da.get(key) and db.get(key) and (key != "execution_disposition" or all(v.get("execution_disposition_verified") is True for v in (a, b))):
                metrics[name] = measure(int(da[key] == db[key]), 1)
        if all(metrics[k]["status"] == "VALID" for k in ("ActionAgreement", "ControlAgreement", "DispositionAgreement")):
            metrics["FullViewAgreement"] = measure(int(all(metrics[k]["value"] == 1 for k in ("ActionAgreement", "ControlAgreement", "DispositionAgreement"))), 1)
    return {"sample_id": record["record_id"], "episode_id": record["episode"], "metrics": metrics,
            "expected": da, "observed": db, "reason": None if bound else "binding_or_completion_unproven"}
