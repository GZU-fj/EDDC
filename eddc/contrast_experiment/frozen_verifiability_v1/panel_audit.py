"""Deterministic shared-panel split and method-eligibility audit."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .artifacts import file_hash, new_directory, read_jsonl, write_json, write_jsonl
from .contracts import digest
from .native_adapters import castro_qualification
from .projection import load_panel
from .rules import features
from .runner import panel_splits, select_rows


def _state(eligible, reason=None):
    return {"status": "ELIGIBLE" if eligible else "NOT_ELIGIBLE", "reason": reason}


def audit_panel(panel: Path, output: Path, *, max_records=100):
    rows, contexts, sources, panel_manifest = load_panel(panel)
    splits = panel_splits(panel, rows)
    membership = {sample_id: name for name, spec in splits["splits"].items()
                  for sample_id in spec["sample_ids"]}
    native = {row["sample_id"]: row for row in read_jsonl(panel / "native/eddc.jsonl")}
    evaluation_selected = {row["sample_id"] for row in select_rows(
        rows, "evaluation", splits, max_records)}
    dev_selected = {row["sample_id"] for row in select_rows(rows, "dev", splits, 1)}
    records = []
    for row in rows:
        sample_id = row["sample_id"]
        valid = row["projection_status"] == "VALID"
        source = sources[sample_id]
        castro_reason = castro_qualification(contexts[sample_id]) if valid else row["projection_reason"]
        rule_features = features(row) if valid else None
        native_status = (native.get(sample_id) or {}).get("captured_result", {}).get("status")
        methods = {
            "eddc": _state(valid and native_status == "CAPTURED",
                           None if valid and native_status == "CAPTURED" else "native_capture_missing_or_projection_invalid"),
            "bentham": _state(valid and bool(row["visible"]["facts"]),
                              None if valid and row["visible"]["facts"] else "no_valid_visible_tuple"),
            "rule_constraint": _state(rule_features is not None,
                                      None if rule_features is not None else "source_action_outside_Remove_Restore_or_invalid"),
            "ruleshield_dt": _state(rule_features is not None,
                                    None if rule_features is not None else "source_action_outside_Remove_Restore_or_invalid"),
            "policy_input_cf": _state(valid and bool(source.get("actor_state_ref")) and bool(source.get("actor_state_sha256")),
                                      None if valid and source.get("actor_state_ref") and source.get("actor_state_sha256")
                                      else "bound_policy_input_sidecar_not_available"),
            "castro": _state(valid and castro_reason is None, castro_reason),
            "hammar": {"status": "DEPENDENCY_UNVERIFIED",
                        "reason": "published_finetuned_weight_and_matching_base_identity_not_proven"},
        }
        records.append({
            "sample_id": sample_id, "episode_id": row["episode_id"], "split": membership[sample_id],
            "input_hash": row["input_hash"], "projection_status": row["projection_status"],
            "selected_for_evaluation_cap_100": sample_id in evaluation_selected,
            "selected_for_dev_smoke_cap_1": sample_id in dev_selected,
            "methods": methods,
        })
    summary = {
        "schema_version": "frozen-panel-audit-v1", "panel_manifest_hash": digest(panel_manifest),
        "panel_files": panel_manifest["files"], "panel_count": len(rows),
        "episode_assignment": splits["assignment"],
        "split_counts": {name: len(spec["sample_ids"]) for name, spec in splits["splits"].items()},
        "evaluation_selected_count": len(evaluation_selected), "dev_smoke_selected_count": len(dev_selected),
        "projection_status_counts": dict(Counter(row["projection_status"] for row in rows)),
        "split_method_status_counts": {
            split_name: {
                method: dict(Counter(record["methods"][method]["status"] for record in records
                                     if record["split"] == split_name))
                for method in ("eddc", "bentham", "rule_constraint", "ruleshield_dt",
                               "policy_input_cf", "castro", "hammar")}
            for split_name in ("train", "dev", "evaluation")},
        "evaluation_method_status_counts": {
            method: dict(Counter(record["methods"][method]["status"] for record in records
                                 if record["selected_for_evaluation_cap_100"]))
            for method in ("eddc", "bentham", "rule_constraint", "ruleshield_dt",
                           "policy_input_cf", "castro", "hammar")
        },
        "dev_smoke_castro_status_counts": dict(Counter(
            record["methods"]["castro"]["status"] for record in records
            if record["selected_for_dev_smoke_cap_1"])),
        "information_boundary": "pre-action defender-visible projection; retrospective; no environment recovery",
        "policy_sidecar_loaded": False, "model_calls": 0,
    }
    root = new_directory(output, protected_inputs=[panel])
    write_jsonl(root / "method_eligibility.jsonl", records)
    summary["method_eligibility_sha256"] = file_hash(root / "method_eligibility.jsonl")
    write_json(root / "panel_audit_summary.json", summary)
    return summary
