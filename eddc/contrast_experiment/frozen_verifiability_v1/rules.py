"""Explicit custom rules and a small CART distillation; not Rieder/LEGIBLE."""
from __future__ import annotations

from collections import Counter

from .contracts import digest


RULE_VERSION = "RuleConstraint-trace-v1.1-visible-projection"
PROCESS_TOKENS = ("malware", "mimikatz", "meterpreter", "reverse_shell", "rootkit")
SESSION_TOKENS = ("red", "attacker", "adversary")


def features(row):
    action = row["proposed_action"]
    if row["projection_status"] != "VALID":
        return None
    if action is None or action["type"] not in {"Remove", "Restore"}:
        return None
    target = action["target"]
    refs, count, visible = [], 0, False
    for i, f in enumerate(row["visible"]["facts"]):
        if f["entity"] != target:
            continue
        if f["predicate"] == "host.hostname":
            visible = True
        value = f["value"]
        indicator = (
            (f["predicate"] in {"session.agent", "session.type", "session.username"}
             and any(t in str(value).lower() for t in SESSION_TOKENS))
            or (f["predicate"] == "process.name" and any(t in str(value).lower() for t in PROCESS_TOKENS))
            or (f["predicate"] == "file.signed" and value is False)
        )
        if indicator:
            count += 1
            refs.append({"sample_id": row["sample_id"], "input_hash": row["input_hash"],
                         "pointer": f"/visible/facts/{i}", "value_hash": digest(f),
                         "entity": f["entity"], "observed_step": f["observed_step"]})
    # Count predicate observations, not distinct attacks. Unlike old R0-R7,
    # projected fields cannot always recover entry IDs; disclose v1.1 change.
    return [int(action["type"] == "Restore"), int(visible), min(count, 2)], refs


def label_action(row, label):
    if label == "approve":
        return row["proposed_action"]
    return {"type": "Remove" if label == "remove" else "Analyse", "target_type": "host",
            "target": row["proposed_action"]["target"]}


def teacher(row):
    extracted = features(row)
    if extracted is None:
        return None
    vector, refs = extracted
    restore, visible, count = vector
    if not visible:
        trigger, label = "R2_TARGET_NOT_VISIBLE", "analyse"
    elif not restore:
        trigger, label = ("R3_REMOVE_EVIDENCE", "approve") if count else ("R4_REMOVE_EVIDENCE_GAP", "analyse")
    elif count >= 2:
        trigger, label = "R5_RESTORE_STRONG_EVIDENCE", "approve"
    elif count == 1:
        trigger, label = "R6_RESTORE_DOWNGRADE_REMOVE", "remove"
    else:
        trigger, label = "R7_RESTORE_EVIDENCE_GAP", "analyse"
    return {"ruleset_version": RULE_VERSION, "features": vector,
            "feature_names": ["is_restore", "target_visible", "indicator_predicate_count_capped_2"],
            "trigger_rule": trigger, "label": label, "decision": "approve" if label == "approve" else "downgrade",
            "final_action": label_action(row, label), "evidence_refs": refs,
            "formal_safety_guarantee": False, "teacher_is_human_gold": False}


def fit_tree(rows, dev_rows, *, max_depth=3, min_leaf=5):
    """Fit only train. Dev diagnoses agreement; it never selects thresholds."""
    if type(max_depth) is not int or max_depth < 1 or type(min_leaf) is not int or min_leaf < 1:
        raise ValueError("invalid tree limits")
    train_eps, dev_eps = {r["episode_id"] for r in rows}, {r["episode_id"] for r in dev_rows}
    if not train_eps or not dev_eps or train_eps & dev_eps:
        raise ValueError("nonempty disjoint train/dev required")
    examples = [(features(r)[0], teacher(r)["label"]) for r in rows if features(r) is not None]
    if not examples:
        raise ValueError("no applicable training rows")

    def impurity(items):
        counts = Counter(y for _, y in items)
        return len(items) * (1 - sum((n / len(items)) ** 2 for n in counts.values()))

    def build(items, depth):
        label = min(Counter(y for _, y in items).items(), key=lambda pair: (-pair[1], pair[0]))[0]
        leaf = {"label": label, "count": len(items)}
        if depth >= max_depth or impurity(items) == 0:
            return leaf
        best = None
        for axis in range(3):
            for threshold in sorted({x[axis] for x, _ in items})[:-1]:
                left = [item for item in items if item[0][axis] <= threshold]
                right = [item for item in items if item[0][axis] > threshold]
                if min(len(left), len(right)) < min_leaf:
                    continue
                score = (impurity(left) + impurity(right), axis, threshold)
                if best is None or score < best[0]:
                    best = score, left, right
        if best is None or best[0][0] >= impurity(items):
            return leaf
        return {"axis": best[0][1], "threshold": best[0][2],
                "left": build(best[1], depth + 1), "right": build(best[2], depth + 1)}

    model = {"method": "RuleShield-DT-custom-v1", "ruleset_version": RULE_VERSION,
             "tree": build(examples, 0), "max_depth": max_depth, "min_leaf": min_leaf,
             "train_episode_ids": sorted(train_eps), "dev_episode_ids": sorted(dev_eps),
             "train_input_hash": digest(sorted((r["sample_id"], r["input_hash"]) for r in rows)),
             "dev_input_hash": digest(sorted((r["sample_id"], r["input_hash"]) for r in dev_rows))}
    judged = [(predict(model, r)["label"], teacher(r)["label"]) for r in dev_rows if features(r) is not None]
    model["dev_teacher_agreement"] = {"numerator": sum(a == b for a, b in judged), "denominator": len(judged)}
    model["model_hash"] = digest(model)
    return model


def predict(model, row):
    vector, refs = features(row)
    node, path = model["tree"], []
    while "axis" in node:
        value = vector[node["axis"]]
        direction = "left" if value <= node["threshold"] else "right"
        path.append({"axis": node["axis"], "threshold": node["threshold"], "value": value, "direction": direction})
        node = node[direction]
    return {"features": vector, "path": path, "label": node["label"],
            "final_action": label_action(row, node["label"]), "evidence_refs": refs,
            "model_hash": model.get("model_hash"), "formal_safety_guarantee": False}
