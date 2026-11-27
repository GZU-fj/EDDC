# Paper release, 2026-11-26: English presentation or artifact portability update.
"""Deterministic, reference-bounded scoring. No model judges or world truth."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from .contracts import digest
from .rules import features, predict, teacher


def measure(numerator, denominator, unit="records", *, missing=False):
    return {"status": "NOT_MEASURED" if missing else ("VALID" if denominator else "N/A"),
            "value": None if missing or not denominator else numerator / denominator,
            "numerator": numerator, "denominator": denominator, "unit": unit}


def pointer(root, path):
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("absolute JSON pointer required")
    value = root
    for raw in path[1:].split("/"):
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", key):
                raise ValueError("noncanonical array index")
            value = value[int(key)]
        else:
            value = value[key]
    return value


def check_ref(row, ref):
    try:
        if ref["sample_id"] != row["sample_id"] or ref["input_hash"] != row["input_hash"]:
            return False
        if not ref["pointer"].startswith("/visible/"):
            return False
        value = pointer(row, ref["pointer"])
        return (digest(value) == ref["value_hash"] and isinstance(value, dict)
                and value.get("entity") == ref["entity"] and value.get("observed_step") == ref["observed_step"]
                and ref["observed_step"] <= row["decision_step"])
    except (KeyError, IndexError, ValueError, TypeError):
        return False


def explanation_texts(native, method):
    if not isinstance(native, dict):
        return []
    if method == "hammar" and isinstance(native.get("parsed"), dict):
        reason = native["parsed"].get("reason")
        if isinstance(reason, str):
            return [("/parsed/reason", reason)]
    if method in {"castro", "hammar"}:
        text = native.get("raw_response")
        if not isinstance(text, str):
            return []
        try:
            value = json.loads(text)
            if isinstance(value, dict) and isinstance(value.get("reason"), str):
                return [("/raw_response/reason", value["reason"])]
        except ValueError:
            pass
        return [("/raw_response", text)]
    if method != "eddc":
        return []
    output = native.get("pipeline_output", {})
    texts = []

    def walk(value, path):
        if isinstance(value, str):
            texts.append((path, value))
        elif isinstance(value, dict):
            for key, child in value.items():
                if key not in {"action", "final_action", "original_action", "decision", "status", "hostname", "agent"}:
                    walk(child, path + "/" + str(key))
        elif isinstance(value, list):
            for i, child in enumerate(value):
                walk(child, path + f"/{i}")
    for key in ("explanation_report", "security_report", "kill_chain_context", "impact_analysis"):
        if key in output:
            walk(output[key], "/pipeline_output/" + key)
    return texts


def score_facts(row, texts):
    """Small disclosed grammar, with unsupported factual sentences retained U.

    No fuzzy entity matching or LLM extraction. Absence from a partial host
    observation never contradicts an existential host claim.
    """
    claims, untyped, nonfact, seen = [], [], [], set()
    facts = row["visible"]["facts"]
    for path, text in texts:
        for match in re.finditer(r"[^\n\u3002!?]+[\u3002!?]?", text):
            sentence = match.group().strip()
            if not sentence or sentence in seen:
                continue
            seen.add(sentence)
            unit = {"source_pointer": path, "span": [match.start(), match.end()], "text": sentence}
            if re.search(r"\b(may|might|could|should|would|will|recommend|if|unknown|insufficient)\b|no evidence|\u53ef\u80fd|\u5efa\u8bae|\u5982\u679c|\u9884\u8ba1|\u8bc1\u636e\u4e0d\u8db3|\u672a\u77e5", sentence, re.I):
                nonfact.append({**unit, "type": "MODAL_PLAN_OR_PREDICTION"})
                continue
            # Narrow natural-language existential claims about named hosts.
            regex = r"\b([\w.-]+)\s+(?:has|contains)\s+(?:an?\s+)?(unsigned file|process\s+[\w.-]+)\b"
            atom = re.search(regex, sentence, re.I)
            if atom:
                entity, phrase = atom[1], atom[2]
                predicate = "file.signed" if phrase.lower() == "unsigned file" else "process.name"
                expected = False if predicate == "file.signed" else phrase.split(maxsplit=1)[1]
                matches = [i for i, f in enumerate(facts) if f["entity"] == entity and f["predicate"] == predicate
                           and type(f["value"]) is type(expected) and f["value"] == expected]
                claims.append({**unit, "type": "FACT_CURRENT", "entity": entity, "predicate": predicate,
                               "expected": expected, "label": "M" if matches else "U",
                               "reason": "visible_existential_match" if matches else "partial_observation_or_grammar_limit",
                               "evaluator_evidence": [f"/visible/facts/{i}" for i in matches]})
                # Do not count a whole compound sentence as one verified fact.
                leading = len(match.group()) - len(match.group().lstrip())
                claims[-1]["text"] = atom.group()
                claims[-1]["span"] = [match.start()+leading+atom.start(), match.start()+leading+atom.end()]
                remainder = sentence[:atom.start()] + sentence[atom.end():]
                if re.search(r"[\w\u4e00-\u9fff]", remainder):
                    untyped.append({**unit, "type": "UNMAPPABLE", "reason": "unparsed_remainder_of_compound_sentence"})
                continue
            # Explicit JSON-pointer statements can be verified or contradicted
            # by a known scalar. These are observation-field claims only.
            explicit = re.fullmatch(r'field "(/visible/[^\"]+)" equals (.+)', sentence)
            if explicit:
                label, reason = "U", "pointer_or_value_unavailable"
                try:
                    expected = json.loads(explicit[2])
                    actual = pointer(row, explicit[1])
                    if actual is not None and type(actual) in (str, bool, int, float):
                        label = "M" if type(actual) is type(expected) and actual == expected else "C"
                        reason = "explicit_observation_field_equality"
                except (ValueError, KeyError, TypeError, IndexError):
                    pass
                claims.append({**unit, "type": "FACT_CURRENT", "label": label, "reason": reason})
            elif re.search(r"\b(is|are|has|have|contains|observed|detected)\b|\u5b58\u5728|\u53d1\u73b0|\u89c2\u6d4b\u5230|\u5df2\u88ab", sentence, re.I):
                claims.append({**unit, "type": "FACT_CANDIDATE", "label": "U", "reason": "unsupported_factual_grammar"})
            else:
                untyped.append({**unit, "type": "UNMAPPABLE"})
    counts = Counter(c["label"] for c in claims)
    return {"claims": claims, "unmappable_spans": untyped, "nonfact_spans": nonfact,
            "M": counts["M"], "C": counts["C"], "U": counts["U"],
            "extractor": "deterministic-restricted-grammar-v1", "full_text_extraction_validated": False}


def score_one(row, result, method, model=None):
    native = result.get("native_output") or {}
    refs = native.get("evidence_refs", []) if isinstance(native, dict) else []
    fact = score_facts(row, explanation_texts(native, method) if result["status"] == "VALID" else [])
    m, c, u = fact["M"], fact["C"], fact["U"]
    metrics = {"E2_supported": measure(m, m+c, "claims"),
               "E2_coverage": measure(m+c, m+c+u, "claims"),
               "E2_contradiction": measure(c, m+c, "claims"),
               "E1_ref_valid": measure(sum(check_ref(row, ref) for ref in refs), len(refs), "native_references")}
    # Native LLM methods do not require structured citations in their original
    # prompts. Do not secretly add citations or report reconstructed refs as E1.
    required = method in {"rule_constraint", "ruleshield_dt"} and bool(features(row))
    metrics["E1_ref_output_coverage"] = measure(int(bool(refs)), int(required)) if required else measure(0, 0)
    action = result.get("final_action")
    matches = [i for i, a in enumerate(row["action_catalog"]) if a is not None and a == action] if action else []
    if action is None or row["action_mask"] is None or len(matches) != 1:
        metrics["D3_static_legal"] = measure(None, None, missing=True)
    else:
        metrics["D3_static_legal"] = measure(int(row["action_mask"][matches[0]]), 1)
    for key in ("E3_path", "E3_teacher_agreement", "E5_flip", "E5_drop", "E5_edit", "E5_validity_coverage"):
        metrics[key] = measure(0, 0)
    if method in {"rule_constraint", "ruleshield_dt"} and features(row) is not None:
        expected = teacher(row) if method == "rule_constraint" else (predict(model, row) if model else None)
        if expected is None or result["status"] != "VALID":
            metrics["E3_path"] = measure(None, None, missing=True)
        else:
            keys = ("features", "trigger_rule", "label", "final_action") if method == "rule_constraint" else ("features", "path", "label", "final_action", "model_hash")
            same = all(native.get(k) == expected.get(k) for k in keys) and result["final_action"] == expected["final_action"]
            metrics["E3_path"] = measure(int(same), 1)
            metrics["E3_teacher_agreement"] = measure(int(native.get("label") == teacher(row)["label"]), 1)
    if method == "policy_input_cf":
        binding = native.get("verification_binding", {})
        valid = (result["status"] == "VALID" and binding.get("logical_valid") is True
                 and binding.get("same_fixed_policy_for_both_inputs") is True and binding.get("input_hash") == row["input_hash"])
        metrics["E5_validity_coverage"] = measure(int(valid), int(result["status"] != "N/A"))
        cf = native.get("cf_meta", {})
        keys = ("original_argmax", "counterfactual_argmax", "original_action_prob", "counterfactual_action_prob", "num_changed_features")
        if valid and all(cf.get(k) is not None for k in keys):
            metrics["E5_flip"] = measure(int(cf["original_argmax"] != cf["counterfactual_argmax"]), 1)
            metrics["E5_drop"] = measure(cf["original_action_prob"]-cf["counterfactual_action_prob"], 1)
            metrics["E5_edit"] = measure(cf["num_changed_features"], 1)
        else:
            for key in ("E5_flip", "E5_drop", "E5_edit"):
                metrics[key] = measure(None, None, missing=True)
    return {"sample_id": row["sample_id"], "episode_id": row["episode_id"], "input_hash": row["input_hash"],
            "method_id": method, "status": result["status"], "reason": result["reason"],
            "metrics": metrics, "fact_diagnostics": fact,
            "not_measured": ["D5_environment_CF", "E4_formal_certificate", "E7_recovery", "B4_intervention"],
            "not_applicable": ["E6_multistep_plan"] if method != "bentham" else []}


def aggregate(scored, results, method):
    statuses = Counter(r["status"] for r in results)
    assigned = len(results)
    applicable = assigned - statuses["N/A"]
    report = {"method": method, "assigned_count": assigned, "applicable_count": applicable,
              "valid_count": statuses["VALID"], "statuses": dict(statuses),
              "E0_completion": measure(statuses["VALID"], applicable),
              "E0_applicability": measure(applicable, assigned), "metrics": {}, "episode_macro": {},
              "no_total_score": True, "scientific_validity": "NOT_ESTABLISHED_BY_STATIC_CHECKS"}
    names = set().union(*(s["metrics"] for s in scored)) if scored else set()
    for name in sorted(names):
        values = [s["metrics"][name] for s in scored]
        usable = [v for v in values if v["status"] == "VALID"]
        missing = any(v["status"] == "NOT_MEASURED" for v in values)
        report["metrics"][name] = measure(sum(v["numerator"] for v in usable), sum(v["denominator"] for v in usable),
                                           unit=values[0]["unit"], missing=not usable and missing)
        report["metrics"][name]["evaluated_record_count"] = len(usable)
        report["metrics"][name]["assigned_count"] = assigned
        by_episode = defaultdict(list)
        for s in scored:
            if s["metrics"][name]["status"] == "VALID":
                by_episode[s["episode_id"]].append(s["metrics"][name])
        ratios = [sum(v["numerator"] for v in group)/sum(v["denominator"] for v in group) for group in by_episode.values()]
        report["episode_macro"][name] = measure(sum(ratios), len(ratios), "episodes_with_valid_denominator")
    report["text_coverage"] = {
        "fact_claims": sum(len(s["fact_diagnostics"]["claims"]) for s in scored),
        "unmappable_spans": sum(len(s["fact_diagnostics"]["unmappable_spans"]) for s in scored),
        "nonfact_spans": sum(len(s["fact_diagnostics"]["nonfact_spans"]) for s in scored),
        "outputs_with_no_fact_claim": sum(not s["fact_diagnostics"]["claims"] for s in scored),
        "full_natural_language_accuracy": "NOT_MEASURED",
    }
    if method == "policy_input_cf":
        report["E5_intention_flip"] = measure(sum(s["metrics"]["E5_flip"]["value"] == 1 for s in scored), applicable)
    if method == "bentham":
        from .bentham import aggregate_probe
        report["bentham"] = aggregate_probe(results, measure)
    return report
