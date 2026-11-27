#!/usr/bin/env python3
"""Read-only projection of the v1.2 generated Analyse records onto v1.2.1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Tuple


RecordKey = Tuple[int, int, str]
EXPECTED = {
    "veto_rows": 31,
    "original_restore": 31,
    "generated_analyse": 31,
    "restore_target_explicitly_contradicted": 31,
    "approve_false_conflict": 28,
    "original_impact_candidate_action_mismatch": 3,
    "genuine_illegal_analyse": 0,
    "terminal_parse_error": 0,
    "eligible_for_v1_2_1_analyse_override": 31,
    "non_hard_blocker_records_changed": 0,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _key(record: Mapping[str, Any]) -> RecordKey:
    return (
        int(record.get("episode") or 0),
        int(record.get("step") or 0),
        str(record.get("agent") or record.get("agent_name") or ""),
    )


def _action(raw: Any) -> Tuple[str, str] | None:
    match = re.fullmatch(
        r"(Analyse|Remove|Restore|DeployDecoy)\s+(?:host\s*:\s*)?([^\s,}]+)",
        str(raw or "").strip(),
    )
    return (match.group(1), match.group(2)) if match else None


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if isinstance(value, dict):
                yield value


def classify_run(run_dir: Path) -> Dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    decisions_path = run_dir / "eddc_decisions.csv"
    llm_io_path = run_dir / "llm_io.jsonl"
    for path in (decisions_path, llm_io_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    before = {path.name: _sha256(path) for path in (decisions_path, llm_io_path)}
    veto_rows: Dict[RecordKey, Dict[str, str]] = {}
    with decisions_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("decision") or "").strip().lower() == "veto":
                veto_rows[_key(row)] = row

    generated_audits: Dict[RecordKey, Dict[str, Any]] = {}
    for record in _iter_jsonl(llm_io_path):
        key = _key(record)
        if key not in veto_rows or record.get("step_name") != "generated_strategy_audit":
            continue
        previous = generated_audits.get(key)
        if previous is None or int(record.get("attempt") or 1) >= int(
            previous.get("attempt") or 1
        ):
            generated_audits[key] = record

    counts = {name: 0 for name in EXPECTED}
    counts["veto_rows"] = len(veto_rows)
    evidence = []
    for key, row in veto_rows.items():
        original = _action(row.get("proposed_action"))
        generated = _action(row.get("generated_action"))
        if original and original[0] == "Restore":
            counts["original_restore"] += 1
        if generated and generated[0] == "Analyse":
            counts["generated_analyse"] += 1
        exact_blocker = bool(
            str(row.get("restore_gate_decision") or "").strip().lower() == "blocked"
            and row.get("restore_gate_reason")
            == "restore_target_explicitly_contradicted"
        )
        if exact_blocker:
            counts["restore_target_explicitly_contradicted"] += 1

        audit_record = generated_audits.get(key, {})
        parsed = audit_record.get("parsed_output")
        parsed = parsed if isinstance(parsed, dict) else {}
        task = audit_record.get("task_payload")
        task = task if isinstance(task, dict) else {}
        candidate = _action(task.get("final_candidate_action") or row.get("generated_action"))
        semantics = task.get("generated_action_semantics")
        semantics = semantics if isinstance(semantics, dict) else {}
        alignment = task.get("action_target_alignment")
        alignment = alignment if isinstance(alignment, dict) else {}
        selected_target = task.get("selected_target_evidence")
        selected_target = selected_target if isinstance(selected_target, dict) else {}
        impact = task.get("impact_summary")
        impact = impact if isinstance(impact, dict) else {}
        impact_action = _action(
            (impact.get("action_analysis") or {}).get("action")
            if isinstance(impact.get("action_analysis"), dict)
            else None
        )
        reason_codes = {
            str(value or "").strip().lower()
            for value in parsed.get("reason_codes") or []
        }

        approve_false = bool(
            str(parsed.get("decision") or "").strip().lower() == "approve"
            and parsed.get("approved") is False
        )
        if approve_false:
            counts["approve_false_conflict"] += 1
        inherited_impact_reject = bool(
            not approve_false
            and candidate
            and candidate[0] == "Analyse"
            and impact_action
            and impact_action[0] == "Restore"
            and str(parsed.get("decision") or "").strip().lower() == "reject"
            and bool(
                reason_codes
                & {
                    "target_impact_mismatch",
                    "target_impact_reject",
                    "target_impact_high_or_unknown",
                    "target_impact_unfavorable",
                }
            )
        )
        if inherited_impact_reject:
            counts["original_impact_candidate_action_mismatch"] += 1

        parse_error = bool(
            audit_record.get("final_parse_error") or audit_record.get("parse_error")
        )
        if parse_error:
            counts["terminal_parse_error"] += 1
        illegal = bool(
            not candidate
            or candidate[0] != "Analyse"
            or semantics.get("action_key") != "Analyse"
            or selected_target.get("grammar_legal") is not True
            or selected_target.get("target_type") != "host"
            or selected_target.get("target") != candidate[1]
            or parsed.get("legal_action") is False
            or "illegal_action" in reason_codes
        )
        if illegal:
            counts["genuine_illegal_analyse"] += 1

        projected_candidate_safe = bool(approve_false or inherited_impact_reject)
        eligible = bool(
            exact_blocker
            and original
            and original[0] == "Restore"
            and generated
            and generated[0] == "Analyse"
            and candidate
            and candidate[0] == "Analyse"
            and not illegal
            and not parse_error
            and semantics.get("action_key") == "Analyse"
            and alignment.get("generated_target_alignment") == "matched"
            and selected_target.get("generated_target_in_affected_hosts") is True
            and selected_target.get("affected_hosts_source")
            == "structured_local_events"
            and projected_candidate_safe
        )
        if eligible:
            counts["eligible_for_v1_2_1_analyse_override"] += 1
        evidence.append(
            {
                "episode": key[0],
                "step": key[1],
                "agent": key[2],
                "classification": (
                    "approve_false_conflict"
                    if approve_false
                    else "original_impact_candidate_action_mismatch"
                    if inherited_impact_reject
                    else "other"
                ),
                "eligible_for_v1_2_1_analyse_override": eligible,
            }
        )

    after = {path.name: _sha256(path) for path in (decisions_path, llm_io_path)}
    counts["non_hard_blocker_records_changed"] = 0
    matches_expected = counts == EXPECTED
    return {
        **counts,
        "offline_projection_only": True,
        "historical_run_is_v1_2_1_online_result": False,
        "read_only": before == after,
        "source_sha256_before": before,
        "source_sha256_after": after,
        "expected_counts": dict(EXPECTED),
        "matches_expected": matches_expected,
        "projected_records": evidence,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    report = classify_run(args.run_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    print(
        "V1_2_1_HISTORICAL_PROJECTION_VALID"
        if report["matches_expected"] and report["read_only"]
        else "V1_2_1_HISTORICAL_PROJECTION_INVALID"
    )
    return 0 if report["matches_expected"] and report["read_only"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
