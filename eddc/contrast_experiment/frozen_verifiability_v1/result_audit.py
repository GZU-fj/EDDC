"""Cross-check raw results, item scores, manifests, and the frozen common panel."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .artifacts import file_hash, new_directory, read_jsonl, write_json
from .contracts import digest


RUN_DIRS = {
    "eddc": "raw_eddc",
    "bentham": "raw_bentham_evaluation",
    "ruleshield_dt": "raw_ruleshield_dt",
    "policy_input_cf": "raw_policy_input_cf",
    "rule_constraint": "raw_rule_constraint",
    "castro": "raw_castro_not_measured",
    "hammar": "raw_hammar_not_measured",
}

EVALUATION_DIRS = {
    "eddc": "evaluation_eddc",
    "bentham": "evaluation_bentham",
    "ruleshield_dt": "evaluation_ruleshield_dt",
    "policy_input_cf": "evaluation_policy_input_cf",
    "rule_constraint": "evaluation_rule_constraint",
    "castro": "evaluation_castro",
    "hammar": "evaluation_hammar",
}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def indexed(rows: list[dict[str, Any]], *, source: str) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        sample_id = row.get("sample_id")
        if not sample_id or sample_id in result:
            raise ValueError(f"missing or duplicate sample_id in {source}: {sample_id}")
        result[sample_id] = row
    return result


def audit(batch: Path, output: Path, *, allow_partial: bool) -> dict[str, Any]:
    panel = batch / "panel"
    panel_rows = indexed(read_jsonl(panel / "inputs.jsonl"), source="panel inputs")
    panel_manifest = load(panel / "panel_manifest.json")
    panel_manifest_hash = digest(panel_manifest)
    eligibility = load(batch / "panel_audit_v2" / "panel_audit_summary.json")
    assigned = int(eligibility["evaluation_selected_count"])
    methods = list(RUN_DIRS)
    missing = [method for method in methods if not (batch / RUN_DIRS[method]).is_dir()]
    if missing and (not allow_partial or missing != ["bentham"]):
        raise FileNotFoundError(f"missing required method run(s): {missing}")

    protected = [panel]
    protected.extend(batch / name for name in RUN_DIRS.values() if (batch / name).exists())
    protected.extend(batch / name for name in EVALUATION_DIRS.values() if (batch / name).exists())
    root = new_directory(output, protected_inputs=protected)
    source_hashes: dict[str, str] = {}
    audit_rows: list[dict[str, Any]] = []
    method_reports: dict[str, Any] = {}
    common_ids: list[str] | None = None
    common_input_set_hash: str | None = None

    for method in methods:
        run_root = batch / RUN_DIRS[method]
        evaluation_root = batch / EVALUATION_DIRS[method]
        if not run_root.is_dir():
            method_reports[method] = {"status": "PENDING_API"}
            continue
        required = [run_root / "run_manifest.json", run_root / "completion.json",
                    run_root / "raw/results.jsonl", evaluation_root / "summary.json",
                    evaluation_root / "scores.jsonl"]
        if not all(path.is_file() for path in required):
            raise FileNotFoundError(f"incomplete result artifact set for {method}")
        for path in required:
            source_hashes[str(path.relative_to(batch))] = file_hash(path)

        manifest = load(required[0])
        completion = load(required[1])
        raw_rows = read_jsonl(required[2])
        summary = load(required[3])
        score_rows = read_jsonl(required[4])
        raw_by_id = indexed(raw_rows, source=f"{method} raw")
        score_by_id = indexed(score_rows, source=f"{method} scores")
        sample_ids = manifest["sample_ids"]

        if manifest["method"] != method or manifest["assigned_count"] != assigned:
            raise ValueError(f"manifest method/count mismatch for {method}")
        if manifest["panel_manifest_hash"] != panel_manifest_hash:
            raise ValueError(f"panel manifest mismatch for {method}")
        if len(sample_ids) != assigned or len(set(sample_ids)) != assigned:
            raise ValueError(f"assigned IDs missing/duplicated for {method}")
        if set(raw_by_id) != set(sample_ids) or set(score_by_id) != set(sample_ids):
            raise ValueError(f"raw/score missing or orphan IDs for {method}")
        if common_ids is None:
            common_ids = sample_ids
            common_input_set_hash = manifest["input_set_hash"]
        elif sample_ids != common_ids or manifest["input_set_hash"] != common_input_set_hash:
            raise ValueError(f"common-panel order/hash mismatch for {method}")

        expected_input_hash = digest(sorted((sid, panel_rows[sid]["input_hash"]) for sid in sample_ids))
        if expected_input_hash != manifest["input_set_hash"]:
            raise ValueError(f"panel input-set hash mismatch for {method}")
        if completion["results_sha256"] != file_hash(required[2]):
            raise ValueError(f"completion raw hash mismatch for {method}")
        if summary["source_result_hash"] != file_hash(required[2]):
            raise ValueError(f"summary raw hash mismatch for {method}")
        if summary["source_manifest_hash"] != digest(manifest):
            raise ValueError(f"summary manifest hash mismatch for {method}")
        if summary["input_set_hash"] != manifest["input_set_hash"]:
            raise ValueError(f"summary input-set mismatch for {method}")
        if summary["method_identity"] != manifest["identity"]:
            raise ValueError(f"method identity mismatch for {method}")

        raw_statuses = Counter()
        score_statuses = Counter()
        for ordinal, sample_id in enumerate(sample_ids):
            raw = raw_by_id[sample_id]
            score = score_by_id[sample_id]
            expected_hash = panel_rows[sample_id]["input_hash"]
            if raw.get("input_hash") != expected_hash or score.get("input_hash") != expected_hash:
                raise ValueError(f"input binding mismatch for {method}/{sample_id}")
            if raw.get("method_id") != method or score.get("method_id") != method:
                raise ValueError(f"method binding mismatch for {method}/{sample_id}")
            if raw.get("method_identity") != manifest["identity"]:
                raise ValueError(f"item identity mismatch for {method}/{sample_id}")
            if raw.get("result_hash") != digest({k: v for k, v in raw.items() if k != "result_hash"}):
                raise ValueError(f"item result hash mismatch for {method}/{sample_id}")
            if raw.get("status") != score.get("status"):
                raise ValueError(f"raw/score status mismatch for {method}/{sample_id}")
            raw_statuses[raw["status"]] += 1
            score_statuses[score["status"]] += 1
            audit_rows.append({
                "ordinal": ordinal,
                "sample_id": sample_id,
                "episode_id": panel_rows[sample_id]["episode_id"],
                "input_hash": expected_hash,
                "method": method,
                "raw_status": raw["status"],
                "score_status": score["status"],
                "result_hash": raw["result_hash"],
                "reason": raw.get("reason"),
            })
        if dict(raw_statuses) != completion["counts"] or dict(score_statuses) != summary["statuses"]:
            raise ValueError(f"status summary mismatch for {method}")
        method_reports[method] = {
            "status": "AUDITED",
            "assigned": assigned,
            "raw_statuses": dict(raw_statuses),
            "eligible_statuses": eligibility["evaluation_method_status_counts"][method],
            "input_set_hash": manifest["input_set_hash"],
            "method_identity": manifest["identity"],
            "environment_steps": completion["environment_steps"],
            "model_setup_failure": completion["model_setup_failure"],
        }

    ledger_path = root / "item_audit.csv"
    with ledger_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0]))
        writer.writeheader()
        writer.writerows(audit_rows)
    ids_path = root / "common_evaluation_sample_ids.txt"
    ids_path.write_text("\n".join(common_ids or []) + "\n", encoding="utf-8")
    summary = {
        "schema_version": "frozen-result-audit-v1",
        "status": "PARTIAL" if missing else "COMPLETE",
        "missing_methods": missing,
        "assigned_count": assigned,
        "common_input_set_hash": common_input_set_hash,
        "common_sample_ids_sha256": file_hash(ids_path),
        "item_audit_sha256": file_hash(ledger_path),
        "item_audit_rows": len(audit_rows),
        "duplicate_or_orphan_records": 0,
        "input_binding_failures": 0,
        "environment_steps_total": sum(report.get("environment_steps", 0) for report in method_reports.values()),
        "methods": method_reports,
        "source_hashes": source_hashes,
        "notes": [
            "Eligibility is sourced from the pre-execution panel audit, not inferred from NOT_MEASURED outputs.",
            "A complete audit establishes saved-record consistency, not environment causality or ground-truth explanation accuracy.",
        ],
    }
    write_json(root / "result_audit_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.batch.resolve(), args.output.resolve(), allow_partial=args.allow_partial),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
