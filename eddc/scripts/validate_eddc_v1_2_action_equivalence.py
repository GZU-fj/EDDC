#!/usr/bin/env python3
"""Offline validator for legacy v1 versus EDDC v1.2 online run artifacts.

The validator only reads saved files.  It does not import CybORG, construct an
EDDC pipeline, or contact a model backend.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


REPORT_SCHEMA = "eddc-v1.2-action-equivalence-validation-v1"
VALID = "ACTION_EQUIVALENT_VALID"
PARTIAL = "ACTION_EQUIVALENT_PARTIAL"
INVALID = "ACTION_EQUIVALENT_INVALID"
MAX_EXAMPLES = 50
EXPECTED_LEGACY_CONFIG_HASH = (
    "e0aaab8f7d4a4d54b3675295c64cade4d509f0abd72ffecef55567ccab7a0057"
)
EXPECTED_V1_2_CONFIG_HASH = (
    "47b00ec76a6764f155c59c7fbd0a3fb4dcd8c66a5a4c02d14ba1b63f8fc4fb83"
)
EXPECTED_ACTION_SEMANTICS_HASH = (
    "eb7c67a873435c221a092e5bb9db1359b2f5049d352186d56caaea71902a56f1"
)
EXPECTED_PROMPT_HASHES = {
    "audit": "0fddb0111a779062b287338a57f5bf441fbd24a798e4d824a820753fe692dd60",
    "audit_generated": "582868f47e155a468549f6f1d35aef8649f74628895965a285c249ca333f10ee",
    "audit_original": "56706d622b875d054af395a9e349cf1accfb69643ad228625a4855fe2141e444",
    "impact": "155e3d6ffa388923e7d2c43c1a9d4809af84095dbcfb329f7c2b7a06e48791bc",
    "kill_chain": "db641ee1d93108a209b954ac8fb2242ae30894ac0a1ac35306b657348503b4e1",
    "strategy_generation": "e8f0b9b63b28bbc54c1a59085976454a538010d36025f1c0f369fb3e44e65fb7",
}
REQUIRED_FILES = {
    "manifest": "run_manifest.json",
    "trace": "action_execution_trace.jsonl",
    "decisions": "eddc_decisions.csv",
    "episodes": "episodes.jsonl",
    "summary": "summary.json",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at line {line_no}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"line {line_no} is not a JSON object")
            records.append(record)
    return records


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _integer(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    try:
        return int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} is not an integer: {value!r}") from exc


def _key(record: Mapping[str, Any]) -> Tuple[int, int, str]:
    agent = str(record.get("agent") or "").strip()
    if not agent:
        raise ValueError("agent is missing")
    return (
        _integer(record.get("episode"), "episode"),
        _integer(record.get("step"), "step"),
        agent,
    )


def _episode_key(record: Mapping[str, Any]) -> int:
    return _integer(record.get("episode"), "episode")


def _key_json(key: Any) -> Any:
    return list(key) if isinstance(key, tuple) else key


def _select_records(
    records: Iterable[Dict[str, Any]], episode_limit: Optional[int]
) -> List[Dict[str, Any]]:
    if episode_limit is None:
        return list(records)
    selected: List[Dict[str, Any]] = []
    for record in records:
        try:
            episode = _integer(record.get("episode"), "episode")
        except ValueError:
            selected.append(record)
            continue
        if 0 <= episode < episode_limit:
            selected.append(record)
    return selected


def _index(
    records: Sequence[Dict[str, Any]],
    key_fn: Any,
) -> Tuple[Dict[Any, Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    index: Dict[Any, Dict[str, Any]] = {}
    duplicates: List[Dict[str, Any]] = []
    invalid_keys: List[Dict[str, Any]] = []
    counts: Counter[Any] = Counter()
    for row_no, record in enumerate(records, start=1):
        try:
            record_key = key_fn(record)
        except ValueError as exc:
            if len(invalid_keys) < MAX_EXAMPLES:
                invalid_keys.append({"row": row_no, "error": str(exc)})
            continue
        counts[record_key] += 1
        index.setdefault(record_key, record)
    for record_key, count in sorted(counts.items(), key=lambda item: str(item[0])):
        if count > 1 and len(duplicates) < MAX_EXAMPLES:
            duplicates.append({"key": _key_json(record_key), "count": count})
    return index, duplicates, invalid_keys


def _csv_bool(value: Any) -> Optional[bool]:
    text = str(value or "").strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _canonical_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text and text.lstrip("-").isdigit():
        try:
            return int(text)
        except ValueError:
            pass
    return " ".join(text.split())


def _canonical_action(value: Any) -> str:
    parts = str(value or "").strip().split(maxsplit=1)
    if not parts:
        return ""
    action_type = parts[0].strip("[]").lower()
    if len(parts) == 1:
        return action_type
    target = " ".join(parts[1].strip().split())
    for prefix in ("host:", "subnet:"):
        if target.lower().startswith(prefix):
            target = target[len(prefix):]
            break
    return f"{action_type} {target}"


def _action_type(value: Any) -> str:
    text = str(value or "").strip().strip("[]")
    return text.split(maxsplit=1)[0].lower() if text else ""


def _actions_equivalent(left: Any, right: Any) -> bool:
    return _canonical_action(left) == _canonical_action(right)


def _is_legacy_preserve_record(record: Mapping[str, Any]) -> bool:
    if str(record.get("decision") or "").strip().lower() != "veto":
        return False
    if str(record.get("application_reason") or "").strip() != (
        "eddc_rejection_original_preserved"
    ):
        return False
    if _csv_bool(record.get("action_changed")) is not False:
        return False
    proposed = record.get("proposed_action")
    final = record.get("final_action")
    return _actions_equivalent(proposed, final) or (
        bool(_action_type(proposed))
        and _action_type(proposed) == _action_type(final)
    )


def _decimal(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() else None


def _example(
    key: Any,
    field: str,
    legacy_value: Any,
    v1_2_value: Any,
) -> Dict[str, Any]:
    return {
        "key": _key_json(key),
        "field": field,
        "legacy": legacy_value,
        "v1_2": v1_2_value,
    }


def _compare_field(
    legacy: Mapping[Any, Mapping[str, Any]],
    repaired: Mapping[Any, Mapping[str, Any]],
    field: str,
    normalizer: Any,
) -> Dict[str, Any]:
    mismatches: List[Dict[str, Any]] = []
    missing_values: List[Dict[str, Any]] = []
    compared = 0
    for record_key in sorted(set(legacy) & set(repaired), key=str):
        left = legacy[record_key].get(field)
        right = repaired[record_key].get(field)
        if left is None and right is None:
            compared += 1
            continue
        if left is None or right is None:
            if len(missing_values) < MAX_EXAMPLES:
                missing_values.append(_example(record_key, field, left, right))
            continue
        compared += 1
        if normalizer(left) != normalizer(right) and len(mismatches) < MAX_EXAMPLES:
            mismatches.append(_example(record_key, field, left, right))
    mismatch_count = sum(
        1
        for record_key in set(legacy) & set(repaired)
        if legacy[record_key].get(field) is not None
        and repaired[record_key].get(field) is not None
        and normalizer(legacy[record_key].get(field))
        != normalizer(repaired[record_key].get(field))
    )
    missing_count = sum(
        1
        for record_key in set(legacy) & set(repaired)
        if (legacy[record_key].get(field) is None)
        != (repaired[record_key].get(field) is None)
    )
    return {
        "compared": compared,
        "mismatch_count": mismatch_count,
        "missing_value_count": missing_count,
        "mismatch_examples": mismatches,
        "missing_value_examples": missing_values,
    }


class Validation:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.critical: List[str] = []
        self.incomplete: List[str] = []
        self.warnings: List[str] = []
        self.inputs: Dict[str, Any] = {}
        self.loaded: Dict[str, Dict[str, Any]] = {"legacy": {}, "v1_2": {}}

    def _critical(self, message: str) -> None:
        if message not in self.critical:
            self.critical.append(message)

    def _incomplete(self, message: str) -> None:
        if message not in self.incomplete:
            self.incomplete.append(message)

    def load(self) -> None:
        loaders = {
            "manifest": _read_json,
            "trace": _read_jsonl,
            "decisions": _read_csv,
            "episodes": _read_jsonl,
            "summary": _read_json,
        }
        for side, root in (
            ("legacy", self.args.legacy_run.resolve()),
            ("v1_2", self.args.v1_2_run.resolve()),
        ):
            self.inputs[side] = {"run_directory": str(root), "files": {}}
            if not root.is_dir():
                self._incomplete(f"{side} run directory is missing: {root}")
                continue
            for artifact, filename in REQUIRED_FILES.items():
                path = root / filename
                metadata = {"path": str(path), "exists": path.is_file()}
                self.inputs[side]["files"][artifact] = metadata
                if not path.is_file():
                    self._incomplete(f"{side} required file is missing: {filename}")
                    continue
                metadata["size_bytes"] = path.stat().st_size
                metadata["sha256"] = _sha256(path)
                try:
                    value = loaders[artifact](path)
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    self._incomplete(f"{side} {filename} could not be parsed: {exc}")
                    continue
                if artifact in {"trace", "decisions", "episodes"}:
                    value = _select_records(value, self.args.episodes)
                self.loaded[side][artifact] = value

    def validate_manifests(self) -> Dict[str, Any]:
        if not all("manifest" in self.loaded[side] for side in ("legacy", "v1_2")):
            return {"status": "unavailable"}
        legacy = self.loaded["legacy"]["manifest"]
        repaired = self.loaded["v1_2"]["manifest"]
        if not isinstance(legacy, dict) or not isinstance(repaired, dict):
            self._incomplete("both run manifests must be JSON objects")
            return {"status": "unavailable"}

        differences: List[Dict[str, Any]] = []
        expected_versions = {
            "legacy": "eddc-canonical-v1",
            "v1_2": "eddc-canonical-v1.2",
        }
        for side, manifest in (("legacy", legacy), ("v1_2", repaired)):
            actual = manifest.get("eddc_pipeline_version")
            expected = expected_versions[side]
            if actual != expected:
                self._critical(
                    f"{side} manifest pipeline version is {actual!r}, expected {expected!r}"
                )
            if manifest.get("run_status") != "completed":
                self._incomplete(f"{side} run manifest is not completed")

        config_name = Path(str(repaired.get("config_path") or "")).name
        if config_name != "deepseek_api_v1_2.yml":
            self._critical(
                "v1_2 manifest does not identify deepseek_api_v1_2.yml"
            )
        expected_config_hashes = {
            "legacy": EXPECTED_LEGACY_CONFIG_HASH,
            "v1_2": EXPECTED_V1_2_CONFIG_HASH,
        }
        for side, manifest in (("legacy", legacy), ("v1_2", repaired)):
            if manifest.get("config_hash") != expected_config_hashes[side]:
                self._critical(f"{side} run manifest config hash is not frozen")
            if manifest.get("action_semantics_hash") != EXPECTED_ACTION_SEMANTICS_HASH:
                self._critical(f"{side} run manifest action-semantics hash is not frozen")
            if manifest.get("prompt_hashes") != EXPECTED_PROMPT_HASHES:
                self._critical(f"{side} run manifest prompt hashes are not frozen")

        identity_fields = (
            "seed",
            "steps",
            "target_agent",
            "enforcement_mode",
            "audit_selection",
            "llm_audit_actions",
            "action_semantics_hash",
            "effective_backend_type",
            "effective_model",
        )
        for field in identity_fields:
            left = legacy.get(field)
            right = repaired.get(field)
            if field not in legacy or field not in repaired:
                self._incomplete(f"manifest identity field is missing: {field}")
            elif left != right:
                differences.append({"field": field, "legacy": left, "v1_2": right})

        if legacy.get("prompt_hashes") is None or repaired.get("prompt_hashes") is None:
            self._incomplete("prompt_hashes is missing from a run manifest")
        elif legacy.get("prompt_hashes") != repaired.get("prompt_hashes"):
            differences.append(
                {
                    "field": "prompt_hashes",
                    "legacy": legacy.get("prompt_hashes"),
                    "v1_2": repaired.get("prompt_hashes"),
                }
            )

        if self.args.episodes is None:
            if legacy.get("episodes") != repaired.get("episodes"):
                differences.append(
                    {
                        "field": "episodes",
                        "legacy": legacy.get("episodes"),
                        "v1_2": repaired.get("episodes"),
                    }
                )
        else:
            for side, manifest in (("legacy", legacy), ("v1_2", repaired)):
                completed = manifest.get("completed_episodes")
                try:
                    sufficient = int(completed) >= self.args.episodes
                except (TypeError, ValueError):
                    sufficient = False
                if not sufficient:
                    self._incomplete(
                        f"{side} manifest has fewer than {self.args.episodes} completed episodes"
                    )

        if differences:
            self._critical("run manifest identities differ outside the versioned config")
        return {
            "status": "verified" if not differences else "failed",
            "legacy_pipeline_version": legacy.get("eddc_pipeline_version"),
            "v1_2_pipeline_version": repaired.get("eddc_pipeline_version"),
            "legacy_config_hash": legacy.get("config_hash"),
            "v1_2_config_hash": repaired.get("config_hash"),
            "prompt_hashes_equal": legacy.get("prompt_hashes") == repaired.get("prompt_hashes"),
            "identity_differences": differences,
        }

    def _alignment(
        self,
        artifact: str,
        key_fn: Any,
    ) -> Tuple[Dict[str, Any], Optional[Dict[Any, Dict[str, Any]]], Optional[Dict[Any, Dict[str, Any]]]]:
        if not all(artifact in self.loaded[side] for side in ("legacy", "v1_2")):
            return {"status": "unavailable"}, None, None
        left_rows = self.loaded["legacy"][artifact]
        right_rows = self.loaded["v1_2"][artifact]
        left, left_dupes, left_bad = _index(left_rows, key_fn)
        right, right_dupes, right_bad = _index(right_rows, key_fn)
        missing_in_v1_2 = sorted(set(left) - set(right), key=str)
        missing_in_legacy = sorted(set(right) - set(left), key=str)
        if left_dupes or right_dupes or left_bad or right_bad:
            self._critical(f"{artifact} contains duplicate or invalid alignment keys")
        if missing_in_v1_2 or missing_in_legacy:
            self._critical(f"{artifact} records are missing across runs")
        report = {
            "status": "verified" if not (
                left_dupes or right_dupes or left_bad or right_bad
                or missing_in_v1_2 or missing_in_legacy
            ) else "failed",
            "legacy_record_count": len(left_rows),
            "v1_2_record_count": len(right_rows),
            "aligned_unique_records": len(set(left) & set(right)),
            "missing_in_v1_2_count": len(missing_in_v1_2),
            "missing_in_v1_2_examples": [_key_json(k) for k in missing_in_v1_2[:MAX_EXAMPLES]],
            "missing_in_legacy_count": len(missing_in_legacy),
            "missing_in_legacy_examples": [_key_json(k) for k in missing_in_legacy[:MAX_EXAMPLES]],
            "legacy_duplicate_examples": left_dupes,
            "v1_2_duplicate_examples": right_dupes,
            "legacy_invalid_key_examples": left_bad,
            "v1_2_invalid_key_examples": right_bad,
        }
        return report, left, right

    def validate_actions(
        self,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[Any, Dict[str, Any]]], Optional[Dict[Any, Dict[str, Any]]]]:
        alignment, legacy, repaired = self._alignment("trace", _key)
        if legacy is None or repaired is None:
            return {"status": "unavailable", "equivalent": None}, alignment, legacy, repaired
        checks = {
            "ppo_proposed_action": _compare_field(
                legacy, repaired, "proposed_action", _canonical_scalar
            ),
            "ppo_proposed_action_id": _compare_field(
                legacy, repaired, "proposed_action_id", _canonical_scalar
            ),
            "ppo_proposed_action_text": _compare_field(
                legacy, repaired, "proposed_action_text", _canonical_action
            ),
            "submitted_action": _compare_field(
                legacy, repaired, "submitted_action", _canonical_scalar
            ),
            "executed_action": _compare_field(
                legacy, repaired, "executed_action", _canonical_action
            ),
        }
        mismatch_count = sum(check["mismatch_count"] for check in checks.values())
        missing_values = sum(check["missing_value_count"] for check in checks.values())
        if mismatch_count:
            self._critical("PPO proposed, submitted, or executed actions differ")
        if missing_values:
            self._incomplete("required action fields are missing from aligned trace records")
        equivalent = alignment.get("status") == "verified" and mismatch_count == 0 and missing_values == 0
        return {
            "status": "verified" if equivalent else "failed",
            "equivalent": equivalent,
            "checks": checks,
        }, alignment, legacy, repaired

    def validate_decisions(
        self,
        traces: Mapping[str, Optional[Dict[Any, Dict[str, Any]]]],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        alignment, legacy, repaired = self._alignment("decisions", _key)
        if legacy is None or repaired is None:
            return {"status": "unavailable", "valid": None}, alignment

        cross_source: Dict[str, Any] = {}
        for side, decisions, trace in (
            ("legacy", legacy, traces.get("legacy")),
            ("v1_2", repaired, traces.get("v1_2")),
        ):
            if trace is None:
                cross_source[side] = {"status": "unavailable"}
                continue
            missing_trace = sorted(set(decisions) - set(trace), key=str)
            mismatches: List[Dict[str, Any]] = []
            mismatch_count = 0
            for record_key in sorted(set(decisions) & set(trace), key=str):
                decision = str(decisions[record_key].get("decision") or "").strip().lower()
                trace_decision = str(trace[record_key].get("recommended_decision") or "").strip().lower()
                final_action = decisions[record_key].get("final_action")
                trace_action = trace[record_key].get("recommended_action")
                if decision != trace_decision or not _actions_equivalent(final_action, trace_action):
                    mismatch_count += 1
                    if len(mismatches) < MAX_EXAMPLES:
                        mismatches.append(
                            {
                                "key": _key_json(record_key),
                                "decision_csv": decision,
                                "decision_trace": trace_decision,
                                "final_action_csv": final_action,
                                "recommended_action_trace": trace_action,
                            }
                        )
            if missing_trace or mismatch_count:
                self._critical(f"{side} EDDC decisions are misaligned with its action trace")
            cross_source[side] = {
                "status": "verified" if not missing_trace and not mismatch_count else "failed",
                "decision_without_trace_count": len(missing_trace),
                "decision_without_trace_examples": [_key_json(k) for k in missing_trace[:MAX_EXAMPLES]],
                "decision_trace_mismatch_count": mismatch_count,
                "decision_trace_mismatch_examples": mismatches,
            }

        legacy_preserve_keys = {
            record_key
            for record_key, record in legacy.items()
            if _is_legacy_preserve_record(record)
        }
        legacy_true_veto_keys = {
            record_key
            for record_key, record in legacy.items()
            if str(record.get("decision") or "").strip().lower() == "veto"
            and record_key not in legacy_preserve_keys
        }
        reclassification_failures: List[Dict[str, Any]] = []
        for record_key in sorted(legacy_preserve_keys, key=str):
            target = repaired.get(record_key)
            if target is None:
                continue
            decision = str(target.get("decision") or "").strip().lower()
            reason = str(target.get("application_reason") or "").strip()
            unchanged = _csv_bool(target.get("action_changed")) is False
            if decision != "approve" or reason != "eddc_rejection_original_preserved" or not unchanged:
                if len(reclassification_failures) < MAX_EXAMPLES:
                    reclassification_failures.append(
                        {
                            "key": _key_json(record_key),
                            "decision": decision,
                            "application_reason": reason,
                            "action_changed": target.get("action_changed"),
                        }
                    )
        reclassified_count = sum(
            1
            for record_key in legacy_preserve_keys
            if record_key in repaired
            and str(repaired[record_key].get("decision") or "").strip().lower() == "approve"
            and str(repaired[record_key].get("application_reason") or "").strip()
            == "eddc_rejection_original_preserved"
            and _csv_bool(repaired[record_key].get("action_changed")) is False
        )
        retained_true_veto_count = sum(
            1
            for record_key in legacy_true_veto_keys
            if record_key in repaired
            and str(repaired[record_key].get("decision") or "").strip().lower()
            == "veto"
            and _action_type(repaired[record_key].get("final_action")) == "monitor"
        )
        true_veto_reclassification_failures = [
            {
                "key": _key_json(record_key),
                "decision": repaired.get(record_key, {}).get("decision"),
                "final_action": repaired.get(record_key, {}).get("final_action"),
            }
            for record_key in sorted(legacy_true_veto_keys, key=str)
            if record_key in repaired
            and not (
                str(repaired[record_key].get("decision") or "").strip().lower()
                == "veto"
                and _action_type(repaired[record_key].get("final_action"))
                == "monitor"
            )
        ]

        repaired_preserve = {
            record_key: record
            for record_key, record in repaired.items()
            if str(record.get("application_reason") or "").strip()
            == "eddc_rejection_original_preserved"
        }
        preserve_not_approve = [
            {
                "key": _key_json(record_key),
                "decision": record.get("decision"),
            }
            for record_key, record in sorted(repaired_preserve.items(), key=lambda item: str(item[0]))
            if str(record.get("decision") or "").strip().lower() != "approve"
        ]

        veto_failures: List[Dict[str, Any]] = []
        veto_count = 0
        repaired_trace = traces.get("v1_2") or {}
        for record_key, record in sorted(repaired.items(), key=lambda item: str(item[0])):
            if str(record.get("decision") or "").strip().lower() != "veto":
                continue
            veto_count += 1
            trace = repaired_trace.get(record_key, {})
            executed_monitor = _action_type(trace.get("executed_action")) == "monitor"
            wrapper_monitor = _action_type(trace.get("wrapper_combined_action")) == "monitor"
            submitted_matches_applied = (
                trace.get("submitted_action") is not None
                and trace.get("applied_action") is not None
                and _canonical_scalar(trace.get("submitted_action"))
                == _canonical_scalar(trace.get("applied_action"))
            )
            valid = (
                _action_type(record.get("final_action")) == "monitor"
                and str(trace.get("recommended_decision") or "").strip().lower() == "veto"
                and _action_type(trace.get("recommended_action")) == "monitor"
                and wrapper_monitor
                and executed_monitor
                and submitted_matches_applied
            )
            if not valid and len(veto_failures) < MAX_EXAMPLES:
                veto_failures.append(
                    {
                        "key": _key_json(record_key),
                        "decision_final_action": record.get("final_action"),
                        "trace_recommended_action": trace.get("recommended_action"),
                        "trace_wrapper_combined_action": trace.get("wrapper_combined_action"),
                        "trace_submitted_action": trace.get("submitted_action"),
                        "trace_applied_action": trace.get("applied_action"),
                        "trace_executed_action": trace.get("executed_action"),
                    }
                )
        veto_failure_count = sum(
            1
            for record_key, record in repaired.items()
            if str(record.get("decision") or "").strip().lower() == "veto"
            and not (
                _action_type(record.get("final_action")) == "monitor"
                and record_key in repaired_trace
                and str(repaired_trace[record_key].get("recommended_decision") or "").strip().lower() == "veto"
                and _action_type(repaired_trace[record_key].get("recommended_action")) == "monitor"
                and _action_type(repaired_trace[record_key].get("wrapper_combined_action")) == "monitor"
                and _action_type(repaired_trace[record_key].get("executed_action")) == "monitor"
                and repaired_trace[record_key].get("submitted_action") is not None
                and repaired_trace[record_key].get("applied_action") is not None
                and _canonical_scalar(repaired_trace[record_key].get("submitted_action"))
                == _canonical_scalar(repaired_trace[record_key].get("applied_action"))
            )
        )

        expected = self.args.expected_reclassified_count
        if expected is not None and len(legacy_preserve_keys) != expected:
            self._critical(
                f"legacy preserve-original class count is {len(legacy_preserve_keys)}, expected {expected}"
            )
        if reclassification_failures or reclassified_count != len(legacy_preserve_keys):
            self._critical("legacy preserve-original records were not all reclassified to approve")
        if retained_true_veto_count != len(legacy_true_veto_keys):
            self._critical("legacy true Monitor veto records were not retained as v1.2 veto")
        if preserve_not_approve:
            self._critical("v1.2 preserve-original records are not all approve")
        if veto_failure_count:
            self._critical("v1.2 veto records did not all execute Monitor")

        valid = (
            alignment.get("status") == "verified"
            and not reclassification_failures
            and reclassified_count == len(legacy_preserve_keys)
            and retained_true_veto_count == len(legacy_true_veto_keys)
            and not preserve_not_approve
            and veto_failure_count == 0
            and (expected is None or len(legacy_preserve_keys) == expected)
            and all(item.get("status") == "verified" for item in cross_source.values())
        )
        return {
            "status": "verified" if valid else "failed",
            "valid": valid,
            "legacy_preserve_original_class_count": len(legacy_preserve_keys),
            "reclassified_to_approve_count": reclassified_count,
            "expected_reclassified_count": expected,
            "reclassification_failure_count": max(
                len(reclassification_failures),
                len(legacy_preserve_keys) - reclassified_count,
            ),
            "reclassification_failure_examples": reclassification_failures,
            "legacy_true_monitor_veto_count": len(legacy_true_veto_keys),
            "retained_true_monitor_veto_count": retained_true_veto_count,
            "true_monitor_veto_reclassification_failure_count": (
                len(legacy_true_veto_keys) - retained_true_veto_count
            ),
            "true_monitor_veto_reclassification_failure_examples": (
                true_veto_reclassification_failures[:MAX_EXAMPLES]
            ),
            "v1_2_preserve_original_count": len(repaired_preserve),
            "v1_2_preserve_original_not_approve_count": len(preserve_not_approve),
            "v1_2_preserve_original_not_approve_examples": preserve_not_approve[:MAX_EXAMPLES],
            "v1_2_veto_count": veto_count,
            "v1_2_veto_not_executed_as_monitor_count": veto_failure_count,
            "v1_2_veto_failure_examples": veto_failures,
            "decision_trace_alignment": cross_source,
        }, alignment

    def validate_rewards(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        alignment, legacy, repaired = self._alignment("episodes", _episode_key)
        if legacy is None or repaired is None:
            return {"status": "unavailable", "equivalent": None}, alignment
        mismatches: List[Dict[str, Any]] = []
        missing: List[Dict[str, Any]] = []
        episode_identity_mismatches: List[Dict[str, Any]] = []
        for episode in sorted(set(legacy) & set(repaired)):
            left = _decimal(legacy[episode].get("total_reward"))
            right = _decimal(repaired[episode].get("total_reward"))
            if left is None or right is None:
                missing.append({"episode": episode, "legacy": str(left), "v1_2": str(right)})
            elif left != right:
                mismatches.append(
                    {"episode": episode, "legacy": str(left), "v1_2": str(right)}
                )
            for field in ("episode_seed", "steps"):
                legacy_value = legacy[episode].get(field)
                repaired_value = repaired[episode].get(field)
                if _canonical_scalar(legacy_value) != _canonical_scalar(repaired_value):
                    episode_identity_mismatches.append(
                        _example(episode, field, legacy_value, repaired_value)
                    )
        if mismatches:
            self._critical("per-episode rewards differ")
        if missing:
            self._incomplete("per-episode total_reward is missing or non-numeric")
        if episode_identity_mismatches:
            self._critical("episode seed or step counts differ")

        summary_checks: Dict[str, Any] = {}
        for side, episodes in (("legacy", legacy), ("v1_2", repaired)):
            summary = self.loaded[side].get("summary")
            if not isinstance(summary, dict):
                summary_checks[side] = {"status": "unavailable"}
                continue
            per_episode = summary.get("reward", {}).get("per_episode") if isinstance(summary.get("reward"), dict) else None
            if not isinstance(per_episode, list):
                self._incomplete(f"{side} summary reward.per_episode is missing")
                summary_checks[side] = {"status": "unavailable"}
                continue
            if self.args.episodes is not None:
                per_episode = per_episode[: self.args.episodes]
            summary_values = [_decimal(value) for value in per_episode]
            episode_values = [
                _decimal(episodes[key].get("total_reward")) for key in sorted(episodes)
            ]
            matches = summary_values == episode_values and all(
                value is not None for value in summary_values + episode_values
            )
            if not matches:
                self._critical(f"{side} summary rewards do not reconcile with episodes.jsonl")
            summary_checks[side] = {
                "status": "verified" if matches else "failed",
                "summary_rewards": [str(value) for value in summary_values],
                "episode_rewards": [str(value) for value in episode_values],
            }

        equivalent = (
            alignment.get("status") == "verified"
            and not mismatches
            and not missing
            and not episode_identity_mismatches
            and all(check.get("status") == "verified" for check in summary_checks.values())
        )
        return {
            "status": "verified" if equivalent else "failed",
            "equivalent": equivalent,
            "compared_episode_count": len(set(legacy) & set(repaired)),
            "mismatch_count": len(mismatches),
            "mismatch_examples": mismatches[:MAX_EXAMPLES],
            "missing_reward_count": len(missing),
            "missing_reward_examples": missing[:MAX_EXAMPLES],
            "episode_identity_mismatch_count": len(episode_identity_mismatches),
            "episode_identity_mismatch_examples": episode_identity_mismatches[:MAX_EXAMPLES],
            "summary_reconciliation": summary_checks,
        }, alignment

    def run(self) -> Dict[str, Any]:
        self.load()
        manifest = self.validate_manifests()
        actions, trace_alignment, legacy_trace, repaired_trace = self.validate_actions()
        semantics, decision_alignment = self.validate_decisions(
            {"legacy": legacy_trace, "v1_2": repaired_trace}
        )
        rewards, episode_alignment = self.validate_rewards()

        if self.critical:
            status = INVALID
        elif self.incomplete:
            status = PARTIAL
        else:
            status = VALID
        return {
            "schema_version": REPORT_SCHEMA,
            "status": status,
            "read_only": True,
            "online_execution_performed": False,
            "episode_limit": self.args.episodes,
            "action_equivalence": actions,
            "reward_equivalence": rewards,
            "semantic_reclassification": semantics,
            "record_integrity": {
                "action_trace": trace_alignment,
                "eddc_decisions": decision_alignment,
                "episodes": episode_alignment,
            },
            "manifest_compatibility": manifest,
            "critical_issues": self.critical,
            "incomplete_checks": self.incomplete,
            "warnings": self.warnings,
            "inputs": self.inputs,
        }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-run", required=True, type=Path)
    parser.add_argument("--v1-2-run", required=True, type=Path)
    parser.add_argument(
        "--episodes",
        type=int,
        help="Compare only episodes 0 through N-1 (use 1 for smoke, 3 for full regression).",
    )
    parser.add_argument(
        "--expected-reclassified-count",
        type=int,
        help="Require this many legacy preserve-original records (574 for the frozen 3-episode baseline).",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.episodes is not None and args.episodes <= 0:
        parser.error("--episodes must be a positive integer")
    if (
        args.expected_reclassified_count is not None
        and args.expected_reclassified_count < 0
    ):
        parser.error("--expected-reclassified-count must be non-negative")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = Validation(args).run()
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8", newline="\n")
    print(payload, end="")
    return {VALID: 0, INVALID: 1, PARTIAL: 2}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
