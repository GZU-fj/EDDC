#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Output writers and validators for CounterfactualRL-CAGE4."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


METHOD = "CounterfactualRL-CAGE4"
OUTPUT_JSONL = "cf_explanations.jsonl"
OUTPUT_SUMMARY = "cf_summary.json"
OUTPUT_TABLE = "cf_table.md"
FLOAT_TOLERANCE = 1e-6
RELATIVE_DROP_THRESHOLD = 0.2


@dataclass
class CFSummary:
    input_dir: str
    output_dir: str
    started_at: str
    completed_at: Optional[str] = None
    elapsed_seconds: Optional[float] = None
    device: str = "cpu"
    episode_filter: Optional[int] = None
    input_records_scanned: int = 0
    episode_filter_skipped: int = 0
    total_records: int = 0
    explained_records: int = 0
    skipped_records: int = 0
    blocked_skipped: int = 0
    limit_skipped: int = 0
    error_skipped: int = 0
    missing_input_skipped: int = 0
    mean_num_units: float = 0.0
    mean_abs_score_top1: float = 0.0
    mean_probability_drop: float = 0.0
    success_rate: float = 0.0
    absolute_drop_success_rate: float = 0.0
    argmax_change_rate: float = 0.0
    argmax_change_success_rate: float = 0.0
    relative_drop_20pct_rate: float = 0.0
    action_type_counts: Dict[str, int] = field(default_factory=dict)
    explained_action_type_counts: Dict[str, int] = field(default_factory=dict)
    any_errors: List[Dict[str, Any]] = field(default_factory=list)
    validation: Dict[str, Any] = field(default_factory=dict)


def add_error(summary: CFSummary, record_id: Any, message: str, line_no: Optional[int] = None) -> None:
    if len(summary.any_errors) >= 50:
        return
    summary.any_errors.append(
        {
            "record_id": record_id,
            "line_no": line_no,
            "message": message,
        }
    )


def validate_outputs(output_jsonl: Path, trajectory_path: Path) -> Dict[str, Any]:
    record_ids = load_trajectory_record_ids(trajectory_path)
    total = 0
    nonempty_units = 0
    errors: List[str] = []
    required = ("record_id", "method", "action_id", "explanation_units", "cf_meta")
    cf_required = (
        "success",
        "original_action_prob",
        "counterfactual_action_prob",
        "probability_drop",
        "relative_probability_drop",
        "original_argmax",
        "counterfactual_argmax",
        "argmax_changed",
        "absolute_drop_success",
        "argmax_change_success",
        "relative_drop_20pct_success",
        "counterfactual_argmax_differs_from_executed_action",
        "num_changed_features",
        "changed_feature_indices",
        "target_drop",
    )

    with output_jsonl.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            total += 1
            obj = json.loads(text)
            for key in required:
                if key not in obj:
                    errors.append(f"{output_jsonl.name}:{line_no} missing {key}")

            record_id = obj.get("record_id")
            if record_id not in record_ids:
                errors.append(f"{output_jsonl.name}:{line_no} unknown record_id {record_id}")
            if obj.get("method") != METHOD:
                errors.append(f"{output_jsonl.name}:{line_no} method is not {METHOD}")

            units = obj.get("explanation_units")
            if not isinstance(units, list):
                errors.append(f"{output_jsonl.name}:{line_no} explanation_units is not a list")
            else:
                if units:
                    nonempty_units += 1
                scores = [abs(float(unit.get("score", 0.0))) for unit in units if isinstance(unit, dict)]
                if any(scores[i] + 1e-12 < scores[i + 1] for i in range(len(scores) - 1)):
                    errors.append(
                        f"{output_jsonl.name}:{line_no} explanation_units are not abs-score sorted"
                    )

            cf_meta = obj.get("cf_meta")
            if not isinstance(cf_meta, dict):
                errors.append(f"{output_jsonl.name}:{line_no} cf_meta is not an object")
            else:
                for key in cf_required:
                    if key not in cf_meta:
                        errors.append(f"{output_jsonl.name}:{line_no} cf_meta missing {key}")
                errors.extend(validate_cf_consistency(output_jsonl.name, line_no, obj, cf_meta))

    if total <= 0:
        errors.append("no explanation rows were written")
    if nonempty_units <= 0:
        errors.append("no explanation row has non-empty explanation_units")

    return {
        "output_rows": total,
        "nonempty_explanation_rows": nonempty_units,
        "passed": not errors,
        "errors": errors[:20],
    }


def validate_cf_consistency(
    output_name: str,
    line_no: int,
    obj: Dict[str, Any],
    cf_meta: Dict[str, Any],
) -> List[str]:
    errors: List[str] = []
    try:
        original_prob = float(cf_meta["original_action_prob"])
        counterfactual_prob = float(cf_meta["counterfactual_action_prob"])
        probability_drop = float(cf_meta["probability_drop"])
        relative_drop = float(cf_meta["relative_probability_drop"])
        target_drop = float(cf_meta["target_drop"])
        original_argmax = int(cf_meta["original_argmax"])
        counterfactual_argmax = int(cf_meta["counterfactual_argmax"])
        action_id = int(obj["action_id"])
    except Exception as exc:
        return [f"{output_name}:{line_no} cf_meta consistency fields are not numeric: {exc}"]

    expected_drop = original_prob - counterfactual_prob
    if not math.isclose(
        probability_drop,
        expected_drop,
        rel_tol=FLOAT_TOLERANCE,
        abs_tol=FLOAT_TOLERANCE,
    ):
        errors.append(
            f"{output_name}:{line_no} probability_drop is inconsistent with action probabilities"
        )

    expected_relative = probability_drop / max(original_prob, 1e-12)
    if not math.isclose(
        relative_drop,
        expected_relative,
        rel_tol=FLOAT_TOLERANCE,
        abs_tol=FLOAT_TOLERANCE,
    ):
        errors.append(
            f"{output_name}:{line_no} relative_probability_drop is inconsistent"
        )

    expected_absolute = probability_drop >= target_drop
    expected_argmax = counterfactual_argmax != original_argmax
    expected_relative_success = relative_drop >= RELATIVE_DROP_THRESHOLD
    expected_success = expected_absolute or expected_argmax
    expected_differs_from_action = counterfactual_argmax != action_id

    if cf_meta.get("absolute_drop_success") != expected_absolute:
        errors.append(f"{output_name}:{line_no} absolute_drop_success is inconsistent")
    if cf_meta.get("argmax_change_success") != expected_argmax:
        errors.append(f"{output_name}:{line_no} argmax_change_success is inconsistent")
    if cf_meta.get("argmax_changed") != expected_argmax:
        errors.append(f"{output_name}:{line_no} argmax_changed is inconsistent")
    if cf_meta.get("relative_drop_20pct_success") != expected_relative_success:
        errors.append(f"{output_name}:{line_no} relative_drop_20pct_success is inconsistent")
    if cf_meta.get("success") != expected_success:
        errors.append(f"{output_name}:{line_no} success is inconsistent")
    if cf_meta.get("counterfactual_argmax_differs_from_executed_action") != expected_differs_from_action:
        errors.append(
            f"{output_name}:{line_no} counterfactual_argmax_differs_from_executed_action is inconsistent"
        )

    changed = cf_meta.get("changed_feature_indices")
    if not isinstance(changed, list):
        errors.append(f"{output_name}:{line_no} changed_feature_indices is not a list")
    elif int(cf_meta.get("num_changed_features", -1)) != len(changed):
        errors.append(f"{output_name}:{line_no} num_changed_features is inconsistent")

    return errors


def write_summary(path: Path, summary: CFSummary) -> None:
    payload = asdict(summary)
    payload["action_type_counts"] = dict(sorted(summary.action_type_counts.items()))
    payload["explained_action_type_counts"] = dict(
        sorted(summary.explained_action_type_counts.items())
    )
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_table(path: Path, summary: CFSummary, args: Any) -> None:
    lines = [
        "# CounterfactualRL-CAGE4 Summary",
        "",
        "| Field | Value |",
        "| --- | ---: |",
        f"| device | {summary.device} |",
        f"| episode_filter | {summary.episode_filter if summary.episode_filter is not None else 'null'} |",
        f"| total_records | {summary.total_records} |",
        f"| explained_records | {summary.explained_records} |",
        f"| blocked_skipped | {summary.blocked_skipped} |",
        f"| error_skipped | {summary.error_skipped} |",
        f"| success_rate | {summary.success_rate:.6f} |",
        f"| absolute_drop_success_rate | {summary.absolute_drop_success_rate:.6f} |",
        f"| argmax_change_rate | {summary.argmax_change_rate:.6f} |",
        f"| argmax_change_success_rate | {summary.argmax_change_success_rate:.6f} |",
        f"| relative_drop_20pct_rate | {summary.relative_drop_20pct_rate:.6f} |",
        f"| mean_probability_drop | {summary.mean_probability_drop:.6f} |",
        f"| mean_num_units | {summary.mean_num_units:.4f} |",
        f"| mean_abs_score_top1 | {summary.mean_abs_score_top1:.6f} |",
        f"| top_k | {args.top_k} |",
        f"| max_changes | {args.max_changes} |",
        f"| target_drop | {args.target_drop} |",
        f"| candidate_pool | {args.candidate_pool} |",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_trajectory_record_ids(path: Path) -> set:
    ids = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            obj = json.loads(text)
            ids.add(obj.get("record_id"))
    return ids
